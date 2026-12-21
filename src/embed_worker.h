#pragma once

#include <napi.h>
#include <string>
#include <vector>

class LlamaModel;
struct AddonState;

// EmbedWorker runs llama_process in embedding mode on a libuv worker thread
// and copies out the pooled (or last-token) embedding for the input string.
// Acquires `LlamaModel::ctx_mutex_`, so it serialises with concurrent
// embed() and generate() calls on the same model.
class EmbedWorker : public Napi::AsyncWorker {
public:
    EmbedWorker(Napi::Function & done_cb,
                LlamaModel *     owner,
                std::string      text);

    void Execute() override;
    void OnOK() override;
    void OnError(const Napi::Error & error) override;

private:
    Napi::FunctionReference  done_cb_;
    LlamaModel *             owner_;
    std::string              text_;
    AddonState *             state_     = nullptr;
    std::vector<float>       embedding_;
};
