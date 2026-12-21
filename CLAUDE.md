# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

`llama-cpp-node-api` is a Node.js native addon (N-API, node-addon-api 8.x)
that wraps [llama.cpp](https://github.com/ggml-org/llama.cpp) for in-process
inference. It is built with `cmake-js` and targets Electron 35; the N-API ABI
also works under plain Node ≥ 18. llama.cpp is the `vendor/llama.cpp`
submodule (see `docs/README.md` for the pinned build).

## Commands

```bash
npm run build                 # incremental (Metal on macOS); output: build/Release/llama_node.node
npm run rebuild               # clean
npm run build:cpu | build:cuda | build:debug
LLAMA_NODE_BACKEND_DL=1 LLAMA_NODE_VULKAN=1 npm run rebuild   # linux/win prebuild layout
LLAMA_ROOT=/path/to/llama.cpp npm run build:root              # pre-built sibling tree

git clone --recurse-submodules …   # the submodule is required for vendor builds
npm test                      # unit + functional (test/run.js prompts for a model path via /dev/tty)
npm run test:unit             # no model needed; CI gate on every prebuild platform
LLAMA_NODE_MODEL_PATH=/path/model.gguf npm run test:functional
node smoke.js | smoke_concurrent.js | smoke_chat_jinja.js | smoke_features.js  /path/model.gguf
npm run sync:versions         # propagate package.json version to npm/*/package.json
npm run hooks:install         # core.hooksPath=.githooks — pre-commit runs npm test
```

- Pass build switches as **environment variables**. cmake-js `--CD` / `-D`
  flags don't reach CMake configure reliably.
- `js/index.js` prefers the `@llama-cpp-node-api/<platform>` prebuild over
  `build/`. While you work on native code, `rm -rf node_modules/@llama-cpp-node-api`.
  Do **not** reverse the loader priority (the user rejected that: a stale local build
  would shadow a working prebuild).
- Without a TTY and without `LLAMA_NODE_MODEL_PATH`, functional tests **skip
  silently**. Never report a change as verified on unit tests alone; use a
  small instruct model (e.g. Qwen2.5-1.5B Q6_K). Optional `LLAMA_NODE_LORA_PATH`.
- `smoke_chat_jinja.js` needs a tool-trained model (Llama 3.1+, Qwen 2.5+)
  for the tools path.
- A functional test that loads its **own** instance of `MODEL` must wrap its
  body in `exclusive()` (`test/functional.test.js`), which unloads the shared
  instance first. Two copies of a 12B model exceed the Metal working set on
  a 36 GB Mac, and that fails at random with
  `kIOGPUCommandBufferCallbackErrorOutOfMemory` / `llama_process failed, ret=-3`.
- Tests that depend on template features (tools, JSON schema, thinking)
  must skip when the template doesn't provide them (e.g. Gemma 3 has no
  tool calling), not fail.

## Conventions

- **Changelog.** Every user-visible change (options, behaviour, fixes,
  deprecations, submodule bumps) gets an entry in `CHANGELOG.md` (Keep a
  Changelog) under `## [Unreleased]` in the same change. When
  `package.json` is bumped, move those entries to `## [X.Y.Z] - Unreleased`
  and set the date at release. The release workflow extracts the
  `## [X.Y.Z]` section (`scripts/extract-changelog.js`). If it's missing,
  the workflow silently falls back to the previous version's notes, which is
  how 0.16.0 shipped without its own heading. Use absolute URLs in entries,
  because the section becomes the GitHub release notes. The sibling repo
  `node-stable-diffusion-cpp` follows the same convention.
- **Versioned docs.** `docs/vX.Y/guide.md` holds one guide per API version;
  `docs/README.md` holds the index and policy. A release that changes the
  public API (functions, options, return fields, error contracts, observable
  behaviour) gets a **new** guide directory: copy the previous guide and
  update it. Releases without API changes update the current guide in place.
  Older guides are frozen. `README.md` is not versioned: it always describes
  the latest release and links to the current guide.
- **Upgrade notes.** `UPGRADING.md` is written for consumers' coding
  agents and ships in the npm package. Every release that needs consumer
  action, or changes observable behaviour, gets a `## <prev>.x → X.Y.Z`
  section at the top. Keep its fixed shape: *Action required* items, each
  with a severity marker (🔴/🟡/🟢) and **Find** (an `rg` pattern) /
  **Affected if** / **Fix**; then *Behaviour changes*, *Optional
  adoption*, *Known issues* and *Verify*. Write the search patterns so they
  actually match the affected consumer code. Releases with nothing to act
  on still get a one-line section ("no action required") so the chain has no
  gaps.
- **Public API surface.** A user-visible API change touches `js/index.js`,
  `js/index.d.ts`, README, the current guide, the changelog and
  `UPGRADING.md` together.
- **Version bumps.** Edit `package.json`, run `npm run sync:versions`, and
  update the two root version fields in `package-lock.json`. Don't use
  `npm version`: it commits and tags.

## Upstream bump checklist

1. `git -C vendor/llama.cpp fetch --tags && git -C vendor/llama.cpp checkout bNNNNN`.
2. Diff the headers we compile against: `include/llama.h`, `common/chat.h`,
   `common/common.h`, `common/peg-parser.h`, `common/reasoning-budget.h`,
   `common/json.h`. Look for `DEPRECATED(` additions too; the build should
   have no `-Wdeprecated-declarations` from `src/`.
3. Diff `include/llama.h` comments, not only signatures. Silent semantic
   changes have bitten us before (e.g. pooled-embedding contexts stopped
   producing logits).
4. Check for new ftypes (map in `quantize_worker.cpp` + `QuantizeFtype`),
   new cache types and sampler limits, and `LLAMA_SESSION_VERSION` (state-file
   compatibility).
5. Rebuild, run unit + functional (on at least two template families, e.g. a
   ChatML model plus a Gemma/thinking model) + all four smokes, then build the
   backend-DL layout once (`-O build-dl` keeps `build/` intact) and
   `require()` + load a model through it.
6. To compare behaviour or speed, install the previous release into a
   scratch dir (`npm i llama-cpp-node-api@<prev>`) and run the same script
   against both builds.
7. Changelog, `UPGRADING.md` section, plus the docs rule above.

## Architecture

```
js/index.js            JS wrapper: async-generator bridge, AbortSignal wiring, chat(),
                       LlamaModel.load(), LlamaModelPool, quantize(), memoized inspect()
js/index.d.ts          TypeScript declarations (source of truth for the documented API)
src/addon.cpp          N-API entry: backend init (+ backend-DL path), AddonState, env cleanup hook
src/addon_state.h      per-env in-flight worker counter + shutting_down flag, WorkerGuard RAII
src/llama_model.*      LlamaModel ObjectWrap: model/ctx/vocab, request map, option parsing
src/batch_util.h       llama_batch_ext helpers (explicit positions, RAII)
src/generate_worker.*  AsyncProgressQueueWorker: sampler chain + decode loop (+ logprobs)
src/embed_worker.*     embedding decode → Float32Array
src/load_worker.*      async model + LoRA load → External<LoadHandle>
src/state_worker.*     llama_state_save_file / _load_file
src/quantize_worker.*  llama_model_quantize (cancellable)
src/inspect_worker.*   gguf header/KV/tensor descriptors, no weights
src/chat_templates.cpp libcommon Jinja render (applyChatTemplateJinja) + parseChatResponse
```

The addon links `llama` and `llama-common`. `LLAMA_BUILD_COMMON` is forced
ON for the Jinja engine, `common_json`, the PEG parser and the chat-format
registry. libcommon has no nlohmann; use the `common_json` wrapper
(`parse`, `at`, `get<T>`, no iterators). In vendor mode `GGML_NATIVE` is
forced OFF because cmake-js may cross-compile (x86_64 host → arm64).

### Threading & lifecycle invariants (CRITICAL)

- **The JS main thread never acquires `ctx_mutex_`.** Context
  creation and reset happen on the worker in
  `LlamaModel::PrepareContextLocked`. Blocking on the mutex from JS stalls the
  event loop (timers, I/O, AbortSignal) while another generation decodes.
  JS-side reads such as `memoryUsage()` may only `try_lock`.
- Generate, embed and state workers serialize on `ctx_mutex_` in FIFO order.
  `LoadWorker` and `QuantizeWorker` don't touch it.
- **Abort is lock-free.** `abort_callback_data` is set once, to the
  `LlamaModel*`. The callback reads `active_request_->cancel`, which is written
  only by the worker holding the mutex, on the thread that runs
  `llama_process`. `abort()` flips every request; `abortRequest(id)` (from
  `opts.signal`) flips one. The callback also honours
  `AddonState::shutting_down`.
- **Env teardown.** Every worker's `Execute()` starts with a `WorkerGuard`.
  The cleanup hook sets `shutting_down`, waits up to 5 s for the counter to
  drain, then calls `llama_backend_free`. Quantize polls the same flag through
  its abort callback.
- **Exit with live models.** `process.exit()` on the main thread skips env
  cleanup hooks and finalizers and goes straight to `exit()`, where Metal's
  static destructors assert that no buffers are left (SIGABRT). `js/index.js`
  therefore keeps weak references to live native instances and disposes them
  in a `process.on('exit')` listener. Don't move this to a C `atexit`
  handler: statics created lazily after registration are already destroyed
  when it runs, and freeing a model there crashes. The cleanup hook also
  frees the env's undisposed models (`LlamaModel::ReleaseAllForShutdown`,
  `try_lock` only) before `llama_backend_free`.
- `dispose()` flips all cancels, takes `ctx_mutex_` to wait for the active
  worker, then frees everything. Queued workers fast-reject. JS `#disposed`
  guards make use-after-dispose throw `LlamaModel: instance has been disposed`.
- `NAPI_DISABLE_CPP_EXCEPTIONS`: wrap libcommon/STL calls that can throw in
  `try/catch` on worker threads. On the JS thread, check
  `env.IsExceptionPending()` after calling back into JS (`OnProgress` does);
  a pending exception silently neutralizes later N-API calls.

### Decode loop (`generate_worker.cpp`)

- Uses **`llama_batch_ext` + `llama_process`**. `llama_batch` /
  `llama_decode` are deprecated upstream; keep them out. Positions are
  explicit: a follow-up `generate()` (or one after `loadState`) starts at
  `llama_memory_seq_pos_max(mem, 0) + 1`. The batch is bound to its context,
  so create it after `PrepareContextLocked`. Capacity is `n_batch` (= `n_ctx`).
  The last sampled token is never fed back (same as the old auto-position API).
- `llama_process` returning `2` means aborted: close cleanly. Any other
  non-zero value is an error.
- **Sampler chain order** (mirrors upstream `common_sampler`): reasoning
  budget → logit bias → grammar → penalties → DRY → top-n-σ → top-k → typical →
  top-p → min-p → XTC → temp/temp_ext → dist or adaptive-p. With mirostat:
  … → grammar → temp → mirostat. Logit bias sits before grammar so a bias
  can't revive a grammar-masked token. All options travel in
  `GenerateParams` (`generate_worker.h`); don't grow the worker ctor.
- **Grammar**: lazy when trigger patterns or tokens are present
  (`llama_sampler_init_grammar_lazy_patterns`), eager otherwise. A null
  sampler (parse failure) → `failed to parse grammar`; never push it into the chain.
  For an **eager** grammar, `grammarPrefill` (the template's
  `generationPrompt`) is accepted into the grammar before sampling, because
  chat-template grammars begin with the assistant header. `chat()` sets it.
  This mirrors `common_sampler_init`. The shared `prefill_tokens()` helper also
  feeds the reasoning-budget sampler (it skips a tokenizer-injected leading
  space). Treat a grammar `runtime_error` during sampling as a clean end.
- **Reasoning budget** (`common_reasoning_budget_init`) goes first in the
  chain when `reasoningBudget >= 0` and both tags are set. It is incompatible
  with an eager grammar.
- **Request map**: each `generate()` registers `id → shared_ptr<RequestState>`
  under `req_mutex_`. The worker holds its own `shared_ptr`, and
  `wrapped_done` removes the entry on completion.
- **Pooled embeddings**: on an `embeddings: true` context with pooling ≠
  NONE, llama.cpp skips the LM head (no logits). The worker turns embeddings
  off for the generation (RAII guard, under the mutex) and back on
  afterwards, as llama-server does.
- **Stop sequences** use a lookahead buffer (`trailing_stop_prefix`).
  Output is emitted on UTF-8 boundaries (`complete_utf8_boundary`) as
  `Napi::String`.
- **Logprobs** come from raw logits (`llama_get_logits_ith(ctx, -1)`) before
  any sampler: logsumexp once per token, top-K by `partial_sort`. In a
  multi-token flush chunk, the logprob is the most recent token's.

### Other components

- **Options** follow an instance-field + sentinel pattern (`-1` = llama.cpp
  default) for `cacheTypeK/V`, `nThreads*` and `flashAttention` (always
  assigned; AUTO is a real enum value). JS `normalizeModelOpts()` maps string
  names to enum ints. The KV types use the same allowlist as `llama-cli`.
  Model-load progress dots are silenced with a no-op `progress_callback`.
  `useMmap`/`useMlock`/`loadMode` resolve to `llama_load_mode` via
  `ResolveLoadMode()` (`load_worker.h`).
- **LoadWorker** owns a `LoadHandle` wrapped in `External`, whose finalizer
  frees an unclaimed model. Loading has two phases:
  `addon.loadModel(path, opts, done)` returns the handle, then
  `new LlamaModel(path, opts, handle)` takes ownership (and nulls
  `handle->model`). `LlamaModel.load()` bundles both; the sync ctor path
  stays for CLIs and tests.
  LoRA adapters load with the model and are applied per context in
  `EnsureContext`; llama.cpp frees them with the model.
- **EmbedWorker** uses `PrepareContextLocked(n_ctx, reset=true)`. Pooling
  NONE reads `llama_get_embeddings_ith(last)`; otherwise it reads
  `llama_get_embeddings_seq(0)`.
- **State**: save needs a live context; load creates one
  (`reset=false`). The token list follows llama.cpp's session-token convention.
- **QuantizeWorker**: `quantize()` (native) returns a cancel function that
  flips a shared atomic. llama.cpp polls it through `params.abort_callback`
  once per tensor of its write loop, after the output is already truncated.
  A callback that fired yields `quantize interrupted`; a cancel noticed before
  the call yields `quantize aborted`. JS deletes `outputPath` **only** on
  `interrupted`, so a pre-existing file survives an early abort.
- **InspectWorker**: `gguf_init_from_file(no_alloc)` with a `unique_ptr` free.
  Snapshot into plain C++ on the worker; 64-bit values become BigInt; arrays
  are capped at 16M (`INSPECT_MAX_ARRAY_LEN`); scalar arrays are read with
  `memcpy` (no aliasing UB). JS memoizes by realpath + mtime + size (LRU 8,
  `LLAMA_NODE_INSPECT_CACHE_MAX`).
- **chat_templates.cpp**: the `common_chat_templates*` is created lazily per
  model. `params.prompt` is a part list; we return `.str()` (upstream's
  default: special tokens in user content are parsed). `inputs.reasoning_format` is
  set to AUTO; with the default (NONE) the parser leaves the thinking block
  in `content` and `reasoningContent` stays empty. Parsing is
  **token-aware**: `parseChatResponse` re-tokenizes the text and the
  generation prompt (`common_chat_input_tokenize`), as `common_chat_session`
  does. With text-only input, special-token tool calls (Gemma 4, Qwen 3.5)
  silently parse as content. Many tool grammars are eager and token-based
  (`root ::= trigger`, `<[id]>`), so `grammarLazy` is often false. Alias templates fall
  back to `llama_chat_apply_template` (tools/schema throw there). Parsers
  cross into JS as handles (`llama-node-parser:<id>`) in a per-model FIFO
  `ParserCache` (16, JS thread only); unknown handles throw. Format names
  resolve through upstream's registry.
- **JS `#disposed` guard**: `#assertLive()` opens every public method, and
  `dispose()` is idempotent for both classes.
- **JS generator** (`createChannel`): producer errors reject `next()`. The
  generator's `finally` calls `abortRequest` if the channel is still open
  (covers consumer `break`). Precedence: abort > channel error > consumer
  error. `signal.reason` is rethrown as-is. `abort()` / `dispose()` end
  streams *without* an error; only `signal` throws.

### Backend-DL mode (`LLAMA_NODE_BACKEND_DL`, vendor mode only)

`BUILD_SHARED_LIBS` + `GGML_BACKEND_DL` (+ `GGML_CPU_ALL_VARIANTS` off-Apple).
CMake enumerates the vendor shared/MODULE targets, strips
`VERSION`/`SOVERSION` (npm can't ship symlinks, and the backend scan matches
only plain names), sets an `$ORIGIN`/`@loader_path` rpath, and copies
everything next to the addon. `addon.cpp` resolves its own directory
(`dladdr` / `GetModuleFileNameW`) and calls `ggml_backend_load_all_from_path()`.
The default search (exe dir + cwd) never finds `node_modules`. The best CPU
variant wins; a missing Vulkan driver falls back to CPU. The linux-x64,
linux-arm64 and win32-x64 prebuilds use this layout (`prebuild.yml`); macOS
stays static with Metal.

### Embedded mode

When the addon is `add_subdirectory`'d into a parent project that defines
`llama`, neither `LLAMA_ROOT` nor the submodule is used.

## Scope decisions (don't re-litigate without a request)

- **Serial queue, not continuous batching.** Concurrent `generate()` calls
  serialize on `ctx_mutex_`. The user validated this; multi-sequence
  batching would be a large rewrite.
- **GGUF → GGUF quantize only.** HF/safetensors conversion needs
  `convert_hf_to_gguf.py` (Python, ~1.5 GB of deps) and stays out.
- **Not exposed yet:** speculative decoding (MTP/DFlash live in libcommon
  and the server, not as a stable C API), mtmd (vision/audio), the
  experimental MoE expert cache (`moe_cache_size` / `moe_cache_cpu_share`),
  and quantize to a target bpw (needs imatrix input).

## Compatibility notes

- node-addon-api 8.x: use `env.AddCleanupHook()`
  (`Napi::AddEnvironmentCleanupHook` was removed).
- Apple Silicon + `LLAMA_ROOT`: the sibling tree must be built for arm64
  (`-DCMAKE_OSX_ARCHITECTURES=arm64 -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF`),
  not under Rosetta.
- The unit tests include a hand-crafted minimal GGUF fixture for `inspect()`;
  keep it in sync if upstream changes the GGUF header layout.
