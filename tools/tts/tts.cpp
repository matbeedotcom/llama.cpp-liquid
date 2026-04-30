#include "tts_lib.h"

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static void print_usage(int, char ** argv) {
    LOG("\nexample usage:\n");
    LOG("\n    %s -m model.gguf -p \"Hello!\"\n", argv[0]);
    LOG("\n");
}

struct wav_header {
    char riff[4] = {'R', 'I', 'F', 'F'};
    uint32_t chunk_size;
    char wave[4] = {'W', 'A', 'V', 'E'};
    char fmt[4] = {'f', 'm', 't', ' '};
    uint32_t fmt_chunk_size = 16;
    uint16_t audio_format = 1; // PCM
    uint16_t num_channels = 1; // Mono
    uint32_t sample_rate;
    uint32_t byte_rate;
    uint16_t block_align;
    uint16_t bits_per_sample = 16;
    char data[4] = {'d', 'a', 't', 'a'};
    uint32_t data_size;
};

static bool save_wav16(const std::string & fname, const std::vector<float> & data, int sample_rate) {
    std::ofstream file(fname, std::ios::binary);
    if (!file) {
        LOG_ERR("%s: Failed to open file '%s' for writing.\n", __func__, fname.c_str());
        return false;
    }

    wav_header header;
    header.sample_rate = sample_rate;
    header.byte_rate = header.sample_rate * header.num_channels * (header.bits_per_sample / 8);
    header.block_align = header.num_channels * (header.bits_per_sample / 8);
    header.data_size = data.size() * (header.bits_per_sample / 8);
    header.chunk_size = 36 + header.data_size;

    file.write(reinterpret_cast<const char*>(&header), sizeof(header));

    for (const auto & sample : data) {
        int16_t pcm_sample = static_cast<int16_t>(std::clamp(sample * 32767.0, -32768.0, 32767.0));
        file.write(reinterpret_cast<const char*>(&pcm_sample), sizeof(pcm_sample));
    }

    return file.good();
}

int main(int argc, char ** argv) {
    common_params params;

    params.out_file = "output.wav";
    params.prompt = "";

    params.n_predict = 4096;
    params.n_batch   = 8192;
    params.n_ctx     = 8192;

    params.sampling.top_k = 4;
    params.sampling.samplers = { COMMON_SAMPLER_TYPE_TOP_K, };

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_TTS, print_usage)) {
        return 1;
    }

    common_init();

    llama_backend_init();
    llama_numa_init(params.numa);

    // Load TTC model (text-to-codes). The library will create its own llama_context
    // from this model; here we only need the model handle.
    auto llama_init_ttc = common_init_from_params(params);
    if (!llama_init_ttc || llama_init_ttc->model() == nullptr) {
        LOG_ERR("%s: failed to load TTC model\n", __func__);
        return ENOENT;
    }

    // Free the TTC context that common_init_from_params created — the library will
    // construct its own. The model is kept alive by llama_init_ttc.
    llama_init_ttc->free_context();

    llama_model * model_ttc = llama_init_ttc->model();

    // Build tts_params from CLI params.
    tts_params tp = tts_params_default();
    tp.n_ctx        = params.n_ctx;
    tp.n_batch      = params.n_batch;
    tp.n_predict    = params.n_predict;
    tp.n_parallel   = params.n_parallel;
    tp.n_threads    = params.cpuparams.n_threads;
    tp.n_gpu_layers = params.n_gpu_layers;
    tp.temperature  = params.sampling.temp;
    tp.top_k        = params.sampling.top_k;
    tp.top_p        = params.sampling.top_p;
    tp.seed         = params.sampling.seed;
    tp.use_guide_tokens = params.vocoder.use_guide_tokens ? 1 : 0;

    const char * speaker_path = params.vocoder.speaker_file.empty()
        ? nullptr
        : params.vocoder.speaker_file.c_str();

    tts_context * ctx = tts_init(model_ttc,
                                 params.vocoder.model.path.c_str(),
                                 speaker_path,
                                 &tp);
    if (!ctx) {
        LOG_ERR("%s: tts_init failed\n", __func__);
        return ENOENT;
    }

    float * samples = nullptr;
    size_t  n_samples = 0;
    int32_t sample_rate = 0;

    int rc = tts_synthesize(ctx, params.prompt.c_str(), params.prompt.size(),
                            &samples, &n_samples, &sample_rate);
    if (rc != 0) {
        LOG_ERR("%s: tts_synthesize failed (rc=%d)\n", __func__, rc);
        tts_free(ctx);
        llama_backend_free();
        return rc;
    }

    std::vector<float> audio(samples, samples + n_samples);

    int retval = 0;
    if (save_wav16(params.out_file, audio, sample_rate)) {
        LOG_INF("%s: audio written to file '%s'\n", __func__, params.out_file.c_str());
    } else {
        retval = ENOENT;
    }

    tts_free_samples(samples);
    tts_free(ctx);
    llama_backend_free();

    return retval;
}
