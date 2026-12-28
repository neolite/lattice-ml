#ifndef LATTICE_H
#define LATTICE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LatticeHandle LatticeHandle;

typedef void (*LatticeTokenCallback)(const char* utf8_piece, void* ctx);

// Initialize Lattice engine from a local model directory (contains tokenizer.json, vq4d/, packed/, extras.safetensors).
// lora_dir may be NULL or empty string if no LoRA adapter is used.
// Returns NULL on error.
LatticeHandle* lattice_init(const char* model_dir, const char* lora_dir, uint32_t max_ctx, int kv_k4v2);

// Free engine and all Metal GPU buffers.
void lattice_free(LatticeHandle* handle);

// Reset KV cache & conversation state.
void lattice_reset(LatticeHandle* handle);

// Generate a streaming response for `prompt`, calling `cb(piece, ctx)` for each decoded UTF-8 token piece.
// Returns number of generated tokens (>= 0) or negative error code.
// If out_tok_s != NULL, writes decode speed in tokens/second.
// If out_wired_mb != NULL, writes wired GPU memory in MiB.
int32_t lattice_generate_stream(
    LatticeHandle* handle,
    const char* prompt,
    uint32_t max_tokens,
    int effort,
    LatticeTokenCallback cb,
    void* ctx,
    double* out_tok_s,
    double* out_wired_mb
);

// Query current wired GPU memory in MiB.
double lattice_wired_mb(LatticeHandle* handle);

#ifdef __cplusplus
}
#endif

#endif // LATTICE_H
