#ifndef IEXL3_H
#define IEXL3_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct IEXL3 IEXL3;

enum { IEXL3_MAX_BLOCK = 4 };
enum {
    IEXL3_BYPASS_FILE_CACHE = 1u,
    IEXL3_SERIAL_PREFILL = 2u,
    IEXL3_PIPELINE = 4u,
    IEXL3_LOOKAHEAD = 8u,

    IEXL3_FILE_WEIGHTS = 16u,
    IEXL3_PAGE_IO = 32u,
    IEXL3_STREAM_PREFILL = 64u,
    IEXL3_AUTO_HEAD = 128u,
    IEXL3_VERIFY_PAIR = 256u,
    IEXL3_MTP = 1024u,
    IEXL3_AUTO_MTP = 2048u,
    IEXL3_PAIR_ONLY = 4096u,

    IEXL3_KV8 = 16384u,
    IEXL3_KV4 = 32768u
};
typedef struct {
    uint32_t context;
    uint32_t cache_mib;
    uint32_t batch;
    uint32_t resident_bits;

    uint32_t flags;
    uint32_t read_parts;
    uint32_t forecast_depth;
} IEXL3Options;

typedef struct {
    uint64_t bytes_read, cache_hits, cache_misses, cache_slots, cache_bytes;
    uint64_t weights_bytes, working_bytes, footprint_bytes;
    uint64_t mapped_bytes, prepared_bytes;
    uint32_t reused_weights;
    uint64_t proposals, verified_pairs, accepted_pairs, draft_bytes;

    uint64_t verified_triples, accepted_triples, verified_quads, accepted_quads;
    uint32_t prediction_width;
    double draft_seconds;
    uint64_t predicted_reads, useful_predictions;
    uint32_t position, expert_half_bits, resident_bits, batch, head_half_bits;
    double load_seconds, eval_seconds, gpu_seconds, read_wait_seconds;
    uint64_t tensor_dispatches;
    uint64_t prompt_bytes, prompt_rewinds;
    uint64_t cache_reductions;
    uint64_t kv_bytes;
    uint32_t prompt_window;
    uint64_t staging_bytes;

    uint64_t filtered_proposals, filtered_first;

    uint64_t opening_experts;
    uint64_t prompt_metal_bytes, prompt_room_bytes;
} IEXL3Stats;

typedef struct {
    uint64_t panel_dispatches, folded_expert_tiles;
    uint64_t residency_requests, compact_drafts;
    uint64_t bound_kv_bytes, cache_budget_bytes, returned_caches;
} IEXL3ExecutionStats;

typedef struct { char text[512]; } IEXL3Error;
typedef int (*IEXL3Progress)(void *context, int completed, int total);

typedef struct {
    IEXL3Options options;
    uint64_t weights_estimate, reserve_estimate, cache_estimate;
    uint32_t prediction_width;
    uint64_t kv_bytes;
} IEXL3Plan;

IEXL3Options iexl3_defaults(void);

int iexl3_plan(IEXL3Options options, uint32_t expert_half_bits, uint32_t head_half_bits,
              uint64_t available_bytes, IEXL3Plan *plan, IEXL3Error *error);

IEXL3 *iexl3_open(const char *folder, const char *library, IEXL3Options options,
                IEXL3Progress progress, void *user, IEXL3Error *error);
void iexl3_close(IEXL3 *handle);
int iexl3_reset(IEXL3 *handle, IEXL3Error *error);

int iexl3_stage_prefix(IEXL3 *handle, IEXL3Progress progress, void *context, IEXL3Error *error);

int iexl3_save_prompt(IEXL3 *handle, IEXL3Error *error);
int iexl3_rewind_prompt(IEXL3 *handle, IEXL3Error *error);
void iexl3_drop_prompt(IEXL3 *handle);
void iexl3_cancel(IEXL3 *handle);
void iexl3_clear_cancel(IEXL3 *handle);

void iexl3_prepare_reply(IEXL3 *handle);
void iexl3_finish_reply(IEXL3 *handle);

int iexl3_request_cache_reduction(IEXL3 *handle);
int iexl3_service_cache(IEXL3 *handle, IEXL3Error *error);
IEXL3Stats iexl3_stats(const IEXL3 *handle);
IEXL3ExecutionStats iexl3_execution_stats(const IEXL3 *handle);

typedef struct {
    uint32_t hidden_size, vocab_size, num_hidden_layers, num_experts, num_experts_per_tok;
} IEXL3ModelInfo;
IEXL3ModelInfo iexl3_model_info(const IEXL3 *handle);

int iexl3_eval(IEXL3 *handle, const uint32_t *tokens, size_t count,
              float *output, size_t output_count, int all_rows, IEXL3Error *error);

typedef int (*IEXL3Logits)(void *context, const float *values, uint32_t rows);
int iexl3_score_prompt(IEXL3 *handle, const uint32_t *tokens, size_t count,
                      IEXL3Logits receive, void *context, IEXL3Error *error);

int iexl3_prefill(IEXL3 *handle, const uint32_t *tokens, size_t count,
                 IEXL3Progress progress, void *context, IEXL3Error *error);

enum { IEXL3_VISION_BF16 = 0, IEXL3_VISION_FP16 = 1 };
typedef struct {
    const uint16_t *data;
    size_t elements;
    uint32_t offset, grid_t, grid_h, grid_w, format;
} IEXL3VisionSpan;
int iexl3_prefill_vision(IEXL3 *handle, const uint32_t *tokens, size_t count,
                        const IEXL3VisionSpan *spans, size_t span_count,
                        IEXL3Progress progress, void *context, IEXL3Error *error);
int iexl3_encode_image(IEXL3 *handle, const float *rgb, uint32_t width, uint32_t height,
                      uint16_t *output, size_t output_elements,
                      IEXL3Progress progress, void *context, IEXL3Error *error);
int iexl3_encode_image_file(const char *folder, const char *library,
                           const float *rgb, uint32_t width, uint32_t height,
                           uint16_t *output, size_t output_elements,
                           IEXL3Progress progress, void *context, IEXL3Error *error);

typedef struct {
    void *user;
    int (*mask)(void *user, uint64_t *bits, uint32_t vocab);
    void (*accept)(void *user, uint32_t token);
} IEXL3Constraint;
int iexl3_set_presence_penalty(IEXL3 *handle, float penalty, const uint32_t *seen, size_t count, IEXL3Error *error);
int iexl3_sample_constrained(IEXL3 *h,float temperature,float top_p,uint32_t top_k,
                            uint64_t *rng,uint32_t *token,const IEXL3Constraint *constraint,IEXL3Error *error);
int iexl3_advance_constrained(IEXL3 *h,uint32_t token,uint32_t limit,float temperature,float top_p,uint32_t top_k,
                             uint64_t *rng,uint32_t *out,uint32_t *count,const IEXL3Constraint *constraint,IEXL3Error *error);
int iexl3_sample(IEXL3 *handle, float temperature, float top_p, uint32_t top_k,
                uint64_t *rng, uint32_t *token, IEXL3Error *error);

int iexl3_advance(IEXL3 *h,uint32_t token,uint32_t limit,float temperature,float top_p,uint32_t top_k,
                 uint64_t *rng,uint32_t *out,uint32_t *count,IEXL3Error *error);

typedef void (*IEXL3Target)(void *context,const float *logits,uint32_t vocabulary,uint32_t token,uint64_t rng);
int iexl3_advance_scored(IEXL3 *h,uint32_t token,uint32_t limit,float temperature,float top_p,uint32_t top_k,
                        uint64_t *rng,uint32_t *out,uint32_t *count,IEXL3Target receive,void *context,IEXL3Error *error);

const char *iexl3_error_text(const IEXL3Error *error);
uint64_t iexl3_available_memory(void);
int iexl3_start_cache_trace(IEXL3 *handle, IEXL3Error *error);
int iexl3_replay_cache(IEXL3 *handle, uint32_t cache_mib, uint64_t *misses, IEXL3Error *error);

int iexl3_pack_ng4(const uint8_t *input, size_t count, uint8_t *output, size_t capacity);

typedef struct {
    uint32_t panel_bits, prompt_attention, vision_attention, draft_shortlist, folded_experts, recurrent_updates;
} IEXL3KernelChecks;
int iexl3_check_kernels(const char *library, IEXL3KernelChecks *checks, IEXL3Error *error);
int iexl3_self_test(const char *library, IEXL3Error *error);

#ifdef __cplusplus
}
#endif
#endif
