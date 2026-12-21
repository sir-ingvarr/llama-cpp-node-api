#pragma once

#include <napi.h>
#include <atomic>
#include <memory>
#include <string>

#include "llama.h"

struct AddonState;

// QuantizeWorker runs llama_model_quantize on a libuv worker thread.
// Wraps the full input→output file conversion; there is no streaming
// progress (llama.cpp prints its own progress to stderr).
//
// Cancellation: `cancel` is shared with the JS-facing cancel function that
// `quantize()` returns. llama.cpp polls params.abort_callback once per tensor
// of its write loop (the output file is already open and truncated by then)
// and throws "interrupted"; env shutdown aborts the same way so teardown
// doesn't wait for a multi-GB conversion. Errors:
//   "quantize interrupted" — stopped mid-write; the output file is partial
//   "quantize aborted"     — cancelled before llama.cpp touched the output
class QuantizeWorker : public Napi::AsyncWorker {
public:
    QuantizeWorker(
        Napi::Function &                   done_cb,
        std::string                        input_path,
        std::string                        output_path,
        llama_model_quantize_params        params,
        std::shared_ptr<std::atomic<bool>> cancel
    );

    void Execute() override;
    void OnOK() override;
    void OnError(const Napi::Error & error) override;

private:
    static bool AbortCallback(void * data);

    Napi::FunctionReference     done_cb_;
    std::string                 input_path_;
    std::string                 output_path_;
    llama_model_quantize_params params_;
    AddonState *                state_ = nullptr;
    std::shared_ptr<std::atomic<bool>> cancel_;
    bool                        interrupted_ = false;  // worker thread only
};

// Registers the `quantize(input, output, opts, done)` function on `exports`.
void RegisterQuantize(Napi::Env env, Napi::Object exports);
