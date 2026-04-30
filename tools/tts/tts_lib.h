#ifndef TTS_LIB_H
#define TTS_LIB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model;
struct llama_context;

#define TTS_SAMPLE_RATE 24000

typedef struct tts_context tts_context;

typedef struct tts_params {
    int32_t  n_ctx;
    int32_t  n_batch;
    int32_t  n_predict;
    int32_t  n_parallel;
    int32_t  n_threads;
    int32_t  n_gpu_layers;
    float    temperature;
    int32_t  top_k;
    float    top_p;
    uint32_t seed;
    int32_t  use_guide_tokens;
    uint8_t  _reserved[52];
} tts_params;

tts_params tts_params_default(void);

tts_context * tts_init(struct llama_model * model_ttc,
                       const char         * cts_model_path,
                       const char         * speaker_profile_path,
                       const tts_params   * params);

int tts_synthesize(tts_context * ctx,
                   const char  * text,
                   size_t        text_len,
                   float      ** out_samples,
                   size_t      * out_n_samples,
                   int32_t     * out_sample_rate);

struct llama_context * tts_get_llama_context(tts_context * ctx);

const float * tts_get_last_embeddings(tts_context * ctx,
                                      int32_t     * out_n_embd,
                                      int32_t     * out_n_codes);

void tts_free_samples(float * samples);
void tts_free        (tts_context * ctx);

#ifdef __cplusplus
}
#endif

#endif /* TTS_LIB_H */
