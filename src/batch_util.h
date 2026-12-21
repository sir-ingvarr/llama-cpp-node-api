#pragma once

// Helpers over llama.cpp's extended batch API (llama_batch_ext +
// llama_process), which replaced llama_batch / llama_decode.
//
// Unlike llama_batch_get_one(), the extended batch never tracks positions:
// every token gets an explicit position, so callers continuing an existing
// KV sequence must start at llama_memory_seq_pos_max(mem, 0) + 1.
// A batch is bound to the context it was created for and holds at most
// llama_n_batch(ctx) tokens; create it after the context is final and drop
// it before the context can be freed.

#include "llama.h"

#include <memory>
#include <string>

using BatchExtPtr = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

inline BatchExtPtr make_batch_ext(llama_context * ctx) {
    return BatchExtPtr{ llama_batch_ext_init(ctx), &llama_batch_ext_free };
}

// Clear `batch` and fill it with `tokens` on sequence 0 at consecutive
// positions starting at `pos_0`. Only the last token outputs logits /
// embeddings. Returns false (with `err` set) if the batch is too small or a
// token is rejected.
inline bool batch_ext_set_tokens(
    llama_batch_ext *   batch,
    const llama_token * tokens,
    int32_t             n_tokens,
    llama_pos           pos_0,
    std::string &       err)
{
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            err = idx == -1
                ? "input of " + std::to_string(n_tokens) +
                  " tokens exceeds the batch size"
                : "invalid token " + std::to_string(tokens[i]) +
                  " at index " + std::to_string(i);
            return false;
        }
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
    return true;
}
