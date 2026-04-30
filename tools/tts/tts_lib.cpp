#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "tts_lib.h"

#include "common.h"
#include "sampling.h"
#include "log.h"
#include "llama.h"

#define JSON_ASSERT GGML_ASSERT
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

enum outetts_version {
    OUTETTS_V0_2,
    OUTETTS_V0_3,
};

//
// DSP / audio synthesis helpers
//

void fill_hann_window(int length, bool periodic, float * output) {
    int offset = -1;
    if (periodic) {
        offset = 0;
    }
    for (int i = 0; i < length; i++) {
        output[i] = 0.5 * (1.0 - cosf((2.0 * M_PI * i) / (length + offset)));
    }
}

// very poor-man fft
void twiddle(float * real, float * imag, int k, int N) {
    float angle = 2 * M_PI * k / N;
    *real = cos(angle);
    *imag = sin(angle);
}

void irfft(int n, const float * inp_cplx, float * out_real) {
    int N = n / 2 + 1;

    std::vector<float> real_input(N);
    std::vector<float> imag_input(N);
    for (int i = 0; i < N; ++i) {
        real_input[i] = inp_cplx[2 * i];
        imag_input[i] = inp_cplx[2 * i + 1];
    }

    std::vector<float> real_output(n);
    std::vector<float> imag_output(n);

    for (int k = 0; k < n; ++k) {
        real_output[k] = 0.0f;
        imag_output[k] = 0.0f;
        for (int m = 0; m < N; ++m) {
            float twiddle_real;
            float twiddle_imag;

            twiddle(&twiddle_real, &twiddle_imag, k * m, n);

            real_output[k] += real_input[m] * twiddle_real - imag_input[m] * twiddle_imag;
            imag_output[k] += real_input[m] * twiddle_imag + imag_input[m] * twiddle_real;
        }
    }

    for (int i = 0; i < n; ++i) {
        out_real[i] = real_output[i] / N;
    }
}

void fold(const std::vector<float> & data, int64_t n_out, int64_t n_win, int64_t n_hop, int64_t n_pad, std::vector<float> & output) {
    int64_t output_height = n_out;
    int64_t kernel_w = n_win;
    int64_t stride_w = n_hop;
    int64_t width    = n_out;

    output.resize(width, 0.0f);

    int64_t col_idx = 0;
    for (int64_t w_col = 0; w_col < width; ++w_col) {
        int64_t start = w_col * stride_w - n_pad;
        int64_t end   = start + kernel_w;

        for (int64_t w_im = start; w_im < end; ++w_im) {
            if (w_im >= 0 && w_im < output_height && col_idx < (int64_t) data.size()) {
                output[w_im] += data[col_idx];
            }
            col_idx++;
        }
    }

    output.resize(n_out - 2 * n_pad);
}

// TODO: not optimized at all
std::vector<float> embd_to_audio(
        const float * embd,
        const int n_codes,
        const int n_embd,
        const int n_thread) {
    const int n_fft = 1280;
    const int n_hop = 320;
    const int n_win = 1280;
    const int n_pad = (n_win - n_hop)/2;
    const int n_out = (n_codes - 1)*n_hop + n_win;

    std::vector<float> hann(n_fft);

    fill_hann_window(hann.size(), true, hann.data());

    int n_spec = n_embd*n_codes;

    std::vector<float> E (n_spec);
    std::vector<float> S (n_spec);
    std::vector<float> ST(n_spec);

    for (int l = 0; l < n_codes; ++l) {
        for (int k = 0; k < n_embd; ++k) {
            E[k*n_codes + l] = embd[l*n_embd + k];
        }
    }

    for (int k = 0; k < n_embd/2; ++k) {
        for (int l = 0; l < n_codes; ++l) {
            float mag = E[(k           )*n_codes + l];
            float phi = E[(k + n_embd/2)*n_codes + l];

            mag = exp(mag);

            if (mag > 1e2) {
                mag = 1e2;
            }
            S[2*(k*n_codes + l) + 0] = mag*cosf(phi);
            S[2*(k*n_codes + l) + 1] = mag*sinf(phi);
        }
    }

    for (int l = 0; l < n_codes; ++l) {
        for (int k = 0; k < n_embd/2; ++k) {
            ST[l*n_embd + 2*k + 0] = S[2*(k*n_codes + l) + 0];
            ST[l*n_embd + 2*k + 1] = S[2*(k*n_codes + l) + 1];
        }
    }

    std::vector<float> res  (n_codes*n_fft);
    std::vector<float> hann2(n_codes*n_fft);

    std::vector<std::thread> workers(n_thread);
    for (int i = 0; i < n_thread; ++i) {
        workers[i] = std::thread([&, i]() {
            for (int l = i; l < n_codes; l += n_thread) {
                irfft(n_fft, ST.data() + l*n_embd, res.data() + l*n_fft);
                for (int j = 0; j < n_fft; ++j) {
                    res  [l*n_fft + j] *= hann[j];
                    hann2[l*n_fft + j]  = hann[j] * hann[j];
                }
            }
        });
    }
    for (int i = 0; i < n_thread; ++i) {
        workers[i].join();
    }

    std::vector<float> audio;
    std::vector<float> env;

    fold(res,   n_out, n_win, n_hop, n_pad, audio);
    fold(hann2, n_out, n_win, n_hop, n_pad, env); // TODO: can be done once

    for (size_t i = 0; i < audio.size(); ++i) {
        audio[i] /= env[i];
    }

    return audio;
}

//
// Text normalization
//

const std::map<int, std::string> ones = {
    {0, "zero"}, {1, "one"}, {2, "two"}, {3, "three"}, {4, "four"},
    {5, "five"}, {6, "six"}, {7, "seven"}, {8, "eight"}, {9, "nine"},
    {10, "ten"}, {11, "eleven"}, {12, "twelve"}, {13, "thirteen"}, {14, "fourteen"},
    {15, "fifteen"}, {16, "sixteen"}, {17, "seventeen"}, {18, "eighteen"}, {19, "nineteen"}
};

const std::map<int, std::string> tens = {
    {2, "twenty"}, {3, "thirty"}, {4, "forty"}, {5, "fifty"},
    {6, "sixty"}, {7, "seventy"}, {8, "eighty"}, {9, "ninety"}
};

// Convert a number less than 1000 to words
std::string convert_less_than_thousand(int num) {
    std::string result;

    if (num >= 100) {
        result += ones.at(num / 100) + " hundred ";
        num %= 100;
    }

    if (num >= 20) {
        result += tens.at(num / 10);
        if (num % 10 > 0) {
            result += "-" + ones.at(num % 10);
        }
    } else if (num > 0) {
        result += ones.at(num);
    }

    return result;
}

std::string number_to_words(const std::string & number_str) {
    try {
        size_t decimal_pos = number_str.find('.');
        std::string integer_part = number_str.substr(0, decimal_pos);

        int int_number = std::stoi(integer_part);
        std::string result;

        if (int_number == 0) {
            result = "zero";
        } else {
            if (int_number >= 1000000000) {
                int billions = int_number / 1000000000;
                result += convert_less_than_thousand(billions) + " billion ";
                int_number %= 1000000000;
            }

            if (int_number >= 1000000) {
                int millions = int_number / 1000000;
                result += convert_less_than_thousand(millions) + " million ";
                int_number %= 1000000;
            }

            if (int_number >= 1000) {
                int thousands = int_number / 1000;
                result += convert_less_than_thousand(thousands) + " thousand ";
                int_number %= 1000;
            }

            if (int_number > 0) {
                result += convert_less_than_thousand(int_number);
            }
        }

        // Handle decimal part
        if (decimal_pos != std::string::npos) {
            result += " point";
            std::string decimal_part = number_str.substr(decimal_pos + 1);
            for (char digit : decimal_part) {
                result += " " + ones.at(digit - '0');
            }
        }

        return result;
    } catch (const std::exception& e) {
        // Skip if fails
        return " ";
    }
}

std::string replace_numbers_with_words(const std::string & input_text) {
    std::regex number_pattern(R"(\d+(\.\d+)?)");
    std::string result;
    auto it = std::sregex_iterator(input_text.begin(), input_text.end(), number_pattern);
    auto end = std::sregex_iterator();

    size_t last_pos = 0;
    for (std::sregex_iterator i = it; i != end; ++i) {
        const std::smatch& match = *i;
        result.append(input_text, last_pos, match.position() - last_pos);
        result.append(number_to_words(match.str()));
        last_pos = match.position() + match.length();
    }
    result.append(input_text, last_pos);

    return result;
}

// Based on: https://github.com/edwko/OuteTTS/blob/a613e79c489d8256dd657ea9168d78de75895d82/outetts/version/v1/prompt_processor.py#L39
std::string process_text(const std::string & text, const outetts_version tts_version = OUTETTS_V0_2) {

    // For now I skipped text romanization as I am unsure how to handle
    // uroman and MeCab implementations in C++
    // maybe something like https://github.com/anyascii/anyascii/ could work.
    // currently only English would be supported in this function

    std::string processed_text = replace_numbers_with_words(text);

    std::transform(processed_text.begin(), processed_text.end(),
                  processed_text.begin(), ::tolower);

    std::regex special_chars(R"([-_/,\.\\])");
    processed_text = std::regex_replace(processed_text, special_chars, " ");

    std::regex non_alpha(R"([^a-z\s])");
    processed_text = std::regex_replace(processed_text, non_alpha, "");

    std::regex multiple_spaces(R"(\s+)");
    processed_text = std::regex_replace(processed_text, multiple_spaces, " ");

    processed_text = std::regex_replace(processed_text, std::regex(R"(^\s+|\s+$)"), "");

    std::string separator = (tts_version == OUTETTS_V0_3) ? "<|space|>" : "<|text_sep|>";
    processed_text = std::regex_replace(processed_text, std::regex(R"(\s)"), separator);

    return processed_text;
}

//
// Prompt building
//

void prompt_add(llama_tokens & prompt, llama_token token) {
    prompt.push_back(token);
}

void prompt_add(llama_tokens & prompt, const llama_tokens & tokens) {
    prompt.insert(prompt.end(), tokens.begin(), tokens.end());
}

void prompt_add(llama_tokens & prompt, const llama_vocab * vocab, const std::string & txt, bool add_special, bool parse_special) {
    auto tmp = common_tokenize(vocab, txt, add_special, parse_special);
    prompt_add(prompt, tmp);
}

void prompt_init(llama_tokens & prompt, const llama_vocab * vocab) {
    prompt.clear();

    prompt_add(prompt, vocab, "<|im_start|>\n", true, true);
}

std::vector<llama_token> prepare_guide_tokens(const llama_vocab * vocab, const std::string & str, const outetts_version tts_version = OUTETTS_V0_2) {
    const std::string& delimiter = (tts_version == OUTETTS_V0_3 ? "<|space|>" : "<|text_sep|>");

    std::vector<llama_token> result;
    size_t start = 0;
    size_t end = str.find(delimiter);

    //first token is always a newline, as it was not previously added
    result.push_back(common_tokenize(vocab, "\n", false, true)[0]);

    while (end != std::string::npos) {
        std::string current_word = str.substr(start, end - start);
        auto tmp = common_tokenize(vocab, current_word, false, true);
        result.push_back(tmp[0]);
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    // Add the last part
    std::string current_word = str.substr(start);
    auto tmp = common_tokenize(vocab, current_word, false, true);
    if (tmp.size() > 0) {
        result.push_back(tmp[0]);
    }
    return result;
}

//
// Speaker JSON / version helpers
//

json speaker_from_file(const std::string & speaker_file) {
    std::ifstream file(speaker_file);
    if (!file) {
        LOG_ERR("%s: Failed to open file '%s' for reading\n", __func__, speaker_file.c_str());
        return json();
    }

    json speaker = json::parse(file);
    return speaker;
}

outetts_version get_tts_version(llama_model *model, json speaker = json::object()) {
    if (speaker.contains("version")) {
        std::string version = speaker["version"].get<std::string>();
        if (version == "0.2") {
            return OUTETTS_V0_2;
        } else if (version == "0.3") {
            return OUTETTS_V0_3;
        } else {
            LOG_ERR("%s: Unsupported speaker version '%s'\n", __func__, version.c_str());
        }
    }

    // Also could get version from model itself
    const char *chat_template = llama_model_chat_template(model, nullptr);
    if (chat_template && std::string(chat_template) == "outetts-0.3") {
        return OUTETTS_V0_3;
    }

    // Use 0.2 as the default version
    return OUTETTS_V0_2;
}

std::string audio_text_from_speaker(json speaker, const outetts_version tts_version = OUTETTS_V0_2) {
    std::string audio_text = "<|text_start|>";

    if (tts_version == OUTETTS_V0_2 || tts_version == OUTETTS_V0_3) {
        std::string separator = (tts_version == OUTETTS_V0_3) ? "<|space|>" : "<|text_sep|>";
        for (const auto &word : speaker["words"]) {
            audio_text += word["word"].get<std::string>() + separator;
        }
    }

    return audio_text;
}

std::string audio_data_from_speaker(json speaker, const outetts_version tts_version = OUTETTS_V0_2) {
    std::string audio_data = "<|audio_start|>\n";

    if (tts_version == OUTETTS_V0_2 || tts_version == OUTETTS_V0_3) {
        std::string code_start = (tts_version == OUTETTS_V0_3) ? "" : "<|code_start|>";
        std::string code_end = (tts_version == OUTETTS_V0_3) ? "<|space|>" : "<|code_end|>";
        for (const auto &word : speaker["words"]) {
            std::string word_text = word["word"].get<std::string>();
            double duration = word["duration"].get<double>();
            std::vector<int> codes = word["codes"].get<std::vector<int>>();

            // Create the audio output entry
            std::ostringstream word_entry;
            word_entry << word_text << "<|t_" << std::fixed << std::setprecision(2)
                       << duration << "|>" + code_start;
            for (const auto &Code : codes) {
                word_entry << "<|" << Code << "|>";
            }
            word_entry << code_end << "\n";
            audio_data += word_entry.str();
        }
    }

    return audio_data;
}

// Default speaker fallback (en_male_1 from OuteTTS)
const char * DEFAULT_AUDIO_TEXT_V02 = "<|text_start|>the<|text_sep|>overall<|text_sep|>package<|text_sep|>from<|text_sep|>just<|text_sep|>two<|text_sep|>people<|text_sep|>is<|text_sep|>pretty<|text_sep|>remarkable<|text_sep|>sure<|text_sep|>i<|text_sep|>have<|text_sep|>some<|text_sep|>critiques<|text_sep|>about<|text_sep|>some<|text_sep|>of<|text_sep|>the<|text_sep|>gameplay<|text_sep|>aspects<|text_sep|>but<|text_sep|>its<|text_sep|>still<|text_sep|>really<|text_sep|>enjoyable<|text_sep|>and<|text_sep|>it<|text_sep|>looks<|text_sep|>lovely<|text_sep|>";

const char * DEFAULT_AUDIO_DATA_V02 = R"(<|audio_start|>
the<|t_0.08|><|code_start|><|257|><|740|><|636|><|913|><|788|><|1703|><|code_end|>
overall<|t_0.36|><|code_start|><|127|><|201|><|191|><|774|><|700|><|532|><|1056|><|557|><|798|><|298|><|1741|><|747|><|1662|><|1617|><|1702|><|1527|><|368|><|1588|><|1049|><|1008|><|1625|><|747|><|1576|><|728|><|1019|><|1696|><|1765|><|code_end|>
package<|t_0.56|><|code_start|><|935|><|584|><|1319|><|627|><|1016|><|1491|><|1344|><|1117|><|1526|><|1040|><|239|><|1435|><|951|><|498|><|723|><|1180|><|535|><|789|><|1649|><|1637|><|78|><|465|><|1668|><|901|><|595|><|1675|><|117|><|1009|><|1667|><|320|><|840|><|79|><|507|><|1762|><|1508|><|1228|><|1768|><|802|><|1450|><|1457|><|232|><|639|><|code_end|>
from<|t_0.19|><|code_start|><|604|><|782|><|1682|><|872|><|1532|><|1600|><|1036|><|1761|><|647|><|1554|><|1371|><|653|><|1595|><|950|><|code_end|>
just<|t_0.25|><|code_start|><|1782|><|1670|><|317|><|786|><|1748|><|631|><|599|><|1155|><|1364|><|1524|><|36|><|1591|><|889|><|1535|><|541|><|440|><|1532|><|50|><|870|><|code_end|>
two<|t_0.24|><|code_start|><|1681|><|1510|><|673|><|799|><|805|><|1342|><|330|><|519|><|62|><|640|><|1138|><|565|><|1552|><|1497|><|1552|><|572|><|1715|><|1732|><|code_end|>
people<|t_0.39|><|code_start|><|593|><|274|><|136|><|740|><|691|><|633|><|1484|><|1061|><|1138|><|1485|><|344|><|428|><|397|><|1562|><|645|><|917|><|1035|><|1449|><|1669|><|487|><|442|><|1484|><|1329|><|1832|><|1704|><|600|><|761|><|653|><|269|><|code_end|>
is<|t_0.16|><|code_start|><|566|><|583|><|1755|><|646|><|1337|><|709|><|802|><|1008|><|485|><|1583|><|652|><|10|><|code_end|>
pretty<|t_0.32|><|code_start|><|1818|><|1747|><|692|><|733|><|1010|><|534|><|406|><|1697|><|1053|><|1521|><|1355|><|1274|><|816|><|1398|><|211|><|1218|><|817|><|1472|><|1703|><|686|><|13|><|822|><|445|><|1068|><|code_end|>
remarkable<|t_0.68|><|code_start|><|230|><|1048|><|1705|><|355|><|706|><|1149|><|1535|><|1787|><|1356|><|1396|><|835|><|1583|><|486|><|1249|><|286|><|937|><|1076|><|1150|><|614|><|42|><|1058|><|705|><|681|><|798|><|934|><|490|><|514|><|1399|><|572|><|1446|><|1703|><|1346|><|1040|><|1426|><|1304|><|664|><|171|><|1530|><|625|><|64|><|1708|><|1830|><|1030|><|443|><|1509|><|1063|><|1605|><|1785|><|721|><|1440|><|923|><|code_end|>
sure<|t_0.36|><|code_start|><|792|><|1780|><|923|><|1640|><|265|><|261|><|1525|><|567|><|1491|><|1250|><|1730|><|362|><|919|><|1766|><|543|><|1|><|333|><|113|><|970|><|252|><|1606|><|133|><|302|><|1810|><|1046|><|1190|><|1675|><|code_end|>
i<|t_0.08|><|code_start|><|123|><|439|><|1074|><|705|><|1799|><|637|><|code_end|>
have<|t_0.16|><|code_start|><|1509|><|599|><|518|><|1170|><|552|><|1029|><|1267|><|864|><|419|><|143|><|1061|><|0|><|code_end|>
some<|t_0.16|><|code_start|><|619|><|400|><|1270|><|62|><|1370|><|1832|><|917|><|1661|><|167|><|269|><|1366|><|1508|><|code_end|>
critiques<|t_0.60|><|code_start|><|559|><|584|><|1163|><|1129|><|1313|><|1728|><|721|><|1146|><|1093|><|577|><|928|><|27|><|630|><|1080|><|1346|><|1337|><|320|><|1382|><|1175|><|1682|><|1556|><|990|><|1683|><|860|><|1721|><|110|><|786|><|376|><|1085|><|756|><|1523|><|234|><|1334|><|1506|><|1578|><|659|><|612|><|1108|><|1466|><|1647|><|308|><|1470|><|746|><|556|><|1061|><|code_end|>
about<|t_0.29|><|code_start|><|26|><|1649|><|545|><|1367|><|1263|><|1728|><|450|><|859|><|1434|><|497|><|1220|><|1285|><|179|><|755|><|1154|><|779|><|179|><|1229|><|1213|><|922|><|1774|><|1408|><|code_end|>
some<|t_0.23|><|code_start|><|986|><|28|><|1649|><|778|><|858|><|1519|><|1|><|18|><|26|><|1042|><|1174|><|1309|><|1499|><|1712|><|1692|><|1516|><|1574|><|code_end|>
of<|t_0.07|><|code_start|><|197|><|716|><|1039|><|1662|><|64|><|code_end|>
the<|t_0.08|><|code_start|><|1811|><|1568|><|569|><|886|><|1025|><|1374|><|code_end|>
gameplay<|t_0.48|><|code_start|><|1269|><|1092|><|933|><|1362|><|1762|><|1700|><|1675|><|215|><|781|><|1086|><|461|><|838|><|1022|><|759|><|649|><|1416|><|1004|><|551|><|909|><|787|><|343|><|830|><|1391|><|1040|><|1622|><|1779|><|1360|><|1231|><|1187|><|1317|><|76|><|997|><|989|><|978|><|737|><|189|><|code_end|>
aspects<|t_0.56|><|code_start|><|1423|><|797|><|1316|><|1222|><|147|><|719|><|1347|><|386|><|1390|><|1558|><|154|><|440|><|634|><|592|><|1097|><|1718|><|712|><|763|><|1118|><|1721|><|1311|><|868|><|580|><|362|><|1435|><|868|><|247|><|221|><|886|><|1145|><|1274|><|1284|><|457|><|1043|><|1459|><|1818|><|62|><|599|><|1035|><|62|><|1649|><|778|><|code_end|>
but<|t_0.20|><|code_start|><|780|><|1825|><|1681|><|1007|><|861|><|710|><|702|><|939|><|1669|><|1491|><|613|><|1739|><|823|><|1469|><|648|><|code_end|>
its<|t_0.09|><|code_start|><|92|><|688|><|1623|><|962|><|1670|><|527|><|599|><|code_end|>
still<|t_0.27|><|code_start|><|636|><|10|><|1217|><|344|><|713|><|957|><|823|><|154|><|1649|><|1286|><|508|><|214|><|1760|><|1250|><|456|><|1352|><|1368|><|921|><|615|><|5|><|code_end|>
really<|t_0.36|><|code_start|><|55|><|420|><|1008|><|1659|><|27|><|644|><|1266|><|617|><|761|><|1712|><|109|><|1465|><|1587|><|503|><|1541|><|619|><|197|><|1019|><|817|><|269|><|377|><|362|><|1381|><|507|><|1488|><|4|><|1695|><|code_end|>
enjoyable<|t_0.49|><|code_start|><|678|><|501|><|864|><|319|><|288|><|1472|><|1341|><|686|><|562|><|1463|><|619|><|1563|><|471|><|911|><|730|><|1811|><|1006|><|520|><|861|><|1274|><|125|><|1431|><|638|><|621|><|153|><|876|><|1770|><|437|><|987|><|1653|><|1109|><|898|><|1285|><|80|><|593|><|1709|><|843|><|code_end|>
and<|t_0.15|><|code_start|><|1285|><|987|><|303|><|1037|><|730|><|1164|><|502|><|120|><|1737|><|1655|><|1318|><|code_end|>
it<|t_0.09|><|code_start|><|848|><|1366|><|395|><|1601|><|1513|><|593|><|1302|><|code_end|>
looks<|t_0.27|><|code_start|><|1281|><|1266|><|1755|><|572|><|248|><|1751|><|1257|><|695|><|1380|><|457|><|659|><|585|><|1315|><|1105|><|1776|><|736|><|24|><|736|><|654|><|1027|><|code_end|>
lovely<|t_0.56|><|code_start|><|634|><|596|><|1766|><|1556|><|1306|><|1285|><|1481|><|1721|><|1123|><|438|><|1246|><|1251|><|795|><|659|><|1381|><|1658|><|217|><|1772|><|562|><|952|><|107|><|1129|><|1112|><|467|><|550|><|1079|><|840|><|1615|><|1469|><|1380|><|168|><|917|><|836|><|1827|><|437|><|583|><|67|><|595|><|1087|><|1646|><|1493|><|1677|><|code_end|>)";

} // namespace

//
// Public C API
//

struct tts_context {
    // CTS owns its model+ctx via common_init_result. TTC ctx is owned, model is borrowed.
    std::unique_ptr<common_init_result> llama_init_cts;

    llama_model   * model_ttc = nullptr;   // borrowed - caller-owned
    llama_context * ctx_ttc   = nullptr;   // owned - created from model_ttc
    llama_model   * model_cts = nullptr;   // borrowed (owned by llama_init_cts)
    llama_context * ctx_cts   = nullptr;   // borrowed (owned by llama_init_cts)
    const llama_vocab * vocab_ttc = nullptr;

    std::vector<common_sampler *> smpl;
    int n_parallel = 1;
    int n_predict  = 4096;
    int n_threads  = 1;

    outetts_version tts_version = OUTETTS_V0_2;
    std::string audio_text;
    std::string audio_data;

    // Last-synthesis state (for tts_get_last_embeddings)
    std::vector<float> last_embeddings;
    int32_t last_n_embd  = 0;
    int32_t last_n_codes = 0;

    common_params params_snapshot;
    bool use_guide_tokens = false;
};

extern "C" tts_params tts_params_default(void) {
    tts_params p;
    std::memset(&p, 0, sizeof(p));
    p.n_ctx       = 8192;
    p.n_batch     = 8192;
    p.n_predict   = 4096;
    p.n_parallel  = 1;
    p.n_threads   = (int32_t) std::thread::hardware_concurrency();
    if (p.n_threads <= 0) p.n_threads = 4;
    p.n_gpu_layers = 0;
    p.temperature  = 0.80f;
    p.top_k        = 4;
    p.top_p        = 0.95f;
    p.seed         = LLAMA_DEFAULT_SEED;
    p.use_guide_tokens = 0;
    return p;
}

extern "C" tts_context * tts_init(struct llama_model * model_ttc,
                                  const char         * cts_model_path,
                                  const char         * speaker_profile_path,
                                  const tts_params   * params_in) {
    if (model_ttc == nullptr || cts_model_path == nullptr) {
        LOG_ERR("%s: model_ttc and cts_model_path are required\n", __func__);
        return nullptr;
    }

    tts_params tp = params_in ? *params_in : tts_params_default();

    auto ctx = std::unique_ptr<tts_context>(new tts_context());
    ctx->model_ttc      = model_ttc;
    ctx->vocab_ttc      = llama_model_get_vocab(model_ttc);
    ctx->n_parallel     = std::max(1, tp.n_parallel);
    ctx->n_predict      = tp.n_predict;
    ctx->n_threads      = std::max(1, tp.n_threads);
    ctx->use_guide_tokens = tp.use_guide_tokens != 0;

    // Build a minimal common_params for CTS load + sampler setup.
    common_params & cp = ctx->params_snapshot;
    cp.n_ctx     = tp.n_ctx;
    cp.n_batch   = tp.n_batch;
    cp.n_ubatch  = tp.n_batch;
    cp.n_predict = tp.n_predict;
    cp.n_parallel = ctx->n_parallel;
    cp.n_gpu_layers = tp.n_gpu_layers;
    cp.cpuparams.n_threads = ctx->n_threads;
    cp.embedding = true;
    cp.model.path = cts_model_path;

    // Sampling defaults — match original tts.cpp `params.sampling.top_k = 4; samplers = {TOP_K}`.
    cp.sampling.top_k = tp.top_k > 0 ? tp.top_k : 4;
    cp.sampling.top_p = tp.top_p;
    cp.sampling.temp  = tp.temperature;
    cp.sampling.seed  = tp.seed;
    cp.sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K };

    // 1) Create TTC ctx from caller's model_ttc.
    {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx        = (uint32_t) cp.n_ctx;
        cparams.n_batch      = (uint32_t) cp.n_batch;
        cparams.n_ubatch     = (uint32_t) cp.n_ubatch;
        cparams.n_seq_max    = (uint32_t) std::max(1, ctx->n_parallel);
        cparams.n_threads       = ctx->n_threads;
        cparams.n_threads_batch = ctx->n_threads;
        ctx->ctx_ttc = llama_init_from_model(model_ttc, cparams);
        if (ctx->ctx_ttc == nullptr) {
            LOG_ERR("%s: failed to create llama_context for TTC\n", __func__);
            return nullptr;
        }
    }

    // 2) CTS load
    ctx->llama_init_cts = common_init_from_params(cp);
    if (!ctx->llama_init_cts) {
        LOG_ERR("%s: common_init_from_params failed for CTS model '%s'\n", __func__, cts_model_path);
        llama_free(ctx->ctx_ttc);
        ctx->ctx_ttc = nullptr;
        return nullptr;
    }
    ctx->model_cts = ctx->llama_init_cts->model();
    ctx->ctx_cts   = ctx->llama_init_cts->context();
    if (ctx->model_cts == nullptr || ctx->ctx_cts == nullptr) {
        LOG_ERR("%s: CTS model/context null after load\n", __func__);
        llama_free(ctx->ctx_ttc);
        ctx->ctx_ttc = nullptr;
        return nullptr;
    }

    // 3) Create samplers (n_parallel of them).
    ctx->smpl.resize(ctx->n_parallel, nullptr);
    for (int i = 0; i < ctx->n_parallel; ++i) {
        common_params_sampling sp = cp.sampling;
        sp.no_perf = (i != 0);
        sp.seed    = cp.sampling.seed + 1 + i;
        ctx->smpl[i] = common_sampler_init(model_ttc, sp);
        if (!ctx->smpl[i]) {
            LOG_ERR("%s: failed to create sampler %d\n", __func__, i);
            for (auto * s : ctx->smpl) {
                if (s) common_sampler_free(s);
            }
            ctx->smpl.clear();
            llama_free(ctx->ctx_ttc);
            ctx->ctx_ttc = nullptr;
            ctx->llama_init_cts.reset();
            return nullptr;
        }
    }

    // 4) Resolve TTS version and speaker prompts.
    json speaker_json;
    if (speaker_profile_path != nullptr && std::strlen(speaker_profile_path) > 0) {
        speaker_json = speaker_from_file(speaker_profile_path);
        if (speaker_json.empty()) {
            LOG_ERR("%s: failed to load speaker file '%s'\n", __func__, speaker_profile_path);
            for (auto * s : ctx->smpl) {
                if (s) common_sampler_free(s);
            }
            ctx->smpl.clear();
            llama_free(ctx->ctx_ttc);
            ctx->ctx_ttc = nullptr;
            ctx->llama_init_cts.reset();
            return nullptr;
        }
        ctx->tts_version = get_tts_version(model_ttc, speaker_json);
        ctx->audio_text  = audio_text_from_speaker(speaker_json, ctx->tts_version);
        ctx->audio_data  = audio_data_from_speaker(speaker_json, ctx->tts_version);
    } else {
        ctx->tts_version = get_tts_version(model_ttc);
        ctx->audio_text  = DEFAULT_AUDIO_TEXT_V02;
        ctx->audio_data  = DEFAULT_AUDIO_DATA_V02;
        if (ctx->tts_version == OUTETTS_V0_3) {
            ctx->audio_text = std::regex_replace(ctx->audio_text, std::regex(R"(<\|text_sep\|>)"), "<|space|>");
            ctx->audio_data = std::regex_replace(ctx->audio_data, std::regex(R"(<\|code_start\|>)"), "");
            ctx->audio_data = std::regex_replace(ctx->audio_data, std::regex(R"(<\|code_end\|>)"), "<|space|>");
        }
    }

    return ctx.release();
}

extern "C" int tts_synthesize(tts_context * ctx,
                              const char  * text,
                              size_t        text_len,
                              float      ** out_samples,
                              size_t      * out_n_samples,
                              int32_t     * out_sample_rate) {
    if (out_samples) *out_samples = nullptr;
    if (out_n_samples) *out_n_samples = 0;
    if (out_sample_rate) *out_sample_rate = 0;

    if (!ctx || !ctx->ctx_ttc || !ctx->ctx_cts || !text || !out_samples || !out_n_samples) {
        return 1;
    }

    const std::string prompt(text, text_len);
    const llama_vocab * vocab = ctx->vocab_ttc;

    std::vector<llama_token> codes;
    std::vector<llama_token> guide_tokens;

    // 1) Build prompt
    std::vector<llama_token> prompt_inp;
    prompt_init(prompt_inp, vocab);
    prompt_add(prompt_inp, vocab, ctx->audio_text, false, true);
    {
        std::string prompt_clean = process_text(prompt, ctx->tts_version);
        if (ctx->use_guide_tokens) {
            guide_tokens = prepare_guide_tokens(vocab, prompt_clean, ctx->tts_version);
        }
        prompt_add(prompt_inp, vocab, prompt_clean, false, true);
    }
    prompt_add(prompt_inp, vocab, "<|text_end|>\n", false, true);
    prompt_add(prompt_inp, vocab, ctx->audio_data, false, true);

    // 2) TTC autoregressive decode loop
    llama_batch batch = llama_batch_init(std::max(prompt_inp.size(), (size_t) ctx->n_parallel), 0, ctx->n_parallel);

    std::vector<llama_seq_id> seq_ids(ctx->n_parallel, 0);
    for (int32_t i = 0; i < ctx->n_parallel; ++i) {
        seq_ids[i] = i;
    }

    for (size_t i = 0; i < prompt_inp.size(); ++i) {
        common_batch_add(batch, prompt_inp[i], i, seq_ids, false);
    }
    GGML_ASSERT(batch.n_tokens == (int) prompt_inp.size());
    batch.logits[batch.n_tokens - 1] = true;

    if (llama_decode(ctx->ctx_ttc, batch) != 0) {
        LOG_ERR("%s: llama_decode() failed\n", __func__);
        llama_batch_free(batch);
        return 1;
    }

    llama_synchronize(ctx->ctx_ttc);

    std::vector<int32_t> i_batch(ctx->n_parallel, batch.n_tokens - 1);

    int n_past   = batch.n_tokens;
    int n_decode = 0;

    bool next_token_uses_guide_token = true;

    while (n_decode <= ctx->n_predict) {
        common_batch_clear(batch);

        for (int32_t i = 0; i < ctx->n_parallel; ++i) {
            if (i_batch[i] < 0) {
                continue;
            }

            llama_token new_token_id = common_sampler_sample(ctx->smpl[i], ctx->ctx_ttc, i_batch[i]);

            if (!guide_tokens.empty() && next_token_uses_guide_token && !llama_vocab_is_control(vocab, new_token_id) && !llama_vocab_is_eog(vocab, new_token_id)) {
                llama_token guide_token = guide_tokens[0];
                guide_tokens.erase(guide_tokens.begin());
                new_token_id = guide_token;
            }

            next_token_uses_guide_token = (new_token_id == 198);

            common_sampler_accept(ctx->smpl[i], new_token_id, true);

            codes.push_back(new_token_id);

            if (llama_vocab_is_eog(vocab, new_token_id) || n_decode == ctx->n_predict) {
                i_batch[i] = -1;
                continue;
            }

            i_batch[i] = batch.n_tokens;

            common_batch_add(batch, new_token_id, n_past, { i }, true);
        }

        if (batch.n_tokens == 0) {
            break;
        }

        n_decode += 1;
        n_past += 1;

        if (llama_decode(ctx->ctx_ttc, batch)) {
            LOG_ERR("%s : failed to eval\n", __func__);
            llama_batch_free(batch);
            return 1;
        }
    }

    llama_batch_free(batch);

    // 3) Filter codes: keep only audio range, then offset
    codes.erase(std::remove_if(codes.begin(), codes.end(),
                               [](llama_token t) { return t < 151672 || t > 155772; }),
                codes.end());
    for (auto & token : codes) {
        token -= 151672;
    }

    if (codes.empty()) {
        LOG_ERR("%s: no audio codes generated\n", __func__);
        return 1;
    }

    // 4) Vocoder
    const int n_codes = (int) codes.size();
    llama_batch cts_batch = llama_batch_init(n_codes, 0, 1);

    for (size_t i = 0; i < codes.size(); ++i) {
        common_batch_add(cts_batch, codes[i], i, { 0 }, true);
    }
    GGML_ASSERT(cts_batch.n_tokens == n_codes);

    if (llama_encode(ctx->ctx_cts, cts_batch) != 0) {
        LOG_ERR("%s: llama_encode() failed\n", __func__);
        llama_batch_free(cts_batch);
        return 1;
    }

    llama_synchronize(ctx->ctx_cts);

    const int n_embd = llama_model_n_embd(ctx->model_cts);
    const float * embd = llama_get_embeddings(ctx->ctx_cts);
    if (embd == nullptr) {
        LOG_ERR("%s: llama_get_embeddings returned NULL\n", __func__);
        llama_batch_free(cts_batch);
        return 1;
    }

    // 5) Cache embeddings (the buffer is owned by ctx_cts and may be invalidated later)
    ctx->last_embeddings.assign(embd, embd + (size_t) n_embd * (size_t) n_codes);
    ctx->last_n_embd  = n_embd;
    ctx->last_n_codes = n_codes;

    // 6) Spectral synthesis
    std::vector<float> audio = embd_to_audio(ctx->last_embeddings.data(), n_codes, n_embd, ctx->n_threads);

    // Free CTS batch (the original code leaked this)
    llama_batch_free(cts_batch);

    // 7) Zero out first 0.25 seconds
    const int zero_n = std::min<int>((int) audio.size(), TTS_SAMPLE_RATE / 4);
    for (int i = 0; i < zero_n; ++i) {
        audio[i] = 0.0f;
    }

    // 8) Allocate output buffer
    if (audio.empty()) {
        LOG_ERR("%s: empty audio output\n", __func__);
        return 1;
    }

    float * buf = (float *) std::malloc(audio.size() * sizeof(float));
    if (!buf) {
        LOG_ERR("%s: malloc failed\n", __func__);
        return 1;
    }
    std::memcpy(buf, audio.data(), audio.size() * sizeof(float));

    *out_samples     = buf;
    *out_n_samples   = audio.size();
    *out_sample_rate = TTS_SAMPLE_RATE;

    return 0;
}

extern "C" struct llama_context * tts_get_llama_context(tts_context * ctx) {
    return ctx ? ctx->ctx_ttc : nullptr;
}

extern "C" const float * tts_get_last_embeddings(tts_context * ctx,
                                                 int32_t     * out_n_embd,
                                                 int32_t     * out_n_codes) {
    if (!ctx || ctx->last_embeddings.empty()) {
        if (out_n_embd)  *out_n_embd  = 0;
        if (out_n_codes) *out_n_codes = 0;
        return nullptr;
    }
    if (out_n_embd)  *out_n_embd  = ctx->last_n_embd;
    if (out_n_codes) *out_n_codes = ctx->last_n_codes;
    return ctx->last_embeddings.data();
}

extern "C" void tts_free_samples(float * samples) {
    std::free(samples);
}

extern "C" void tts_free(tts_context * ctx) {
    if (!ctx) return;

    for (auto * s : ctx->smpl) {
        if (s) common_sampler_free(s);
    }
    ctx->smpl.clear();

    if (ctx->ctx_ttc) {
        llama_free(ctx->ctx_ttc);
        ctx->ctx_ttc = nullptr;
    }

    // CTS model+context lifetime is owned by common_init_result.
    ctx->llama_init_cts.reset();

    delete ctx;
}
