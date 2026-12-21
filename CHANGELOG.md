# Changelog

All notable changes to `llama-cpp-node-api` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Changelog entries start at the llama.cpp v0.6.0 upgrade (2026-10-09); earlier
history lives in the git log.

## [Unreleased]

## [0.17.0] - 2026-12-21

API reference for this release:
[docs/v0.17/guide.md](https://github.com/sir-ingvarr/llama-cpp-node-api/blob/main/docs/v0.17/guide.md).
Code changes needed when upgrading from 0.16:
[UPGRADING.md](https://github.com/sir-ingvarr/llama-cpp-node-api/blob/main/UPGRADING.md#016x--0170).

### Changed

- llama.cpp submodule updated from b11541 (`f2918ca`) to b13559 (`6a72ead`).
  That is about 2,000 upstream commits and spans upstream's v1.0, v1.1 and v1.2
  releases. Upstream fixes you get with this update:
  - an integer overflow in the grammar parser (#32551);
  - a recursion-depth limit for grammars, against stack overflow (#29755);
  - a crash in the JSON-schema grammar builder on invalid
    `minItems`/`maxItems` (#29497);
  - an int32 overflow in detokenized length (#33802);
  - validation of `pooling_type` read from GGUF metadata (#35171).

  New model architectures and quant formats load without wrapper changes.
  Session-state files written by 0.16.0 still load (the session format
  version is unchanged). This is not guaranteed across releases; see
  `saveState()`.
- Native decoding now uses llama.cpp's extended batch API
  (`llama_batch_ext` + `llama_process`) in place of `llama_batch` /
  `llama_decode`, which upstream deprecated. Multi-turn context
  accumulation, `loadState()` continuation and embeddings produce the same
  output as 0.16.0 (verified token for token and vector for vector). The
  only visible difference is in internal decode-failure messages:
  `llama_decode failed, ret=N` is now `llama_process failed, ret=N`, and
  `llama_decode failed in embedding mode` is now
  `llama_process failed in embedding mode`.
- `chat()` / `parseChatResponse()` hand the parser token IDs as well as
  text. Upstream parsers became token-aware (#29307), so without this,
  tool calls written with special tokens (e.g. Gemma 4's `<|tool_call>`,
  Qwen 3.5) came back as plain `content` with an empty `toolCalls`. The
  generated text is re-tokenized, as llama-server does. Tool-call grammars
  for many templates are now eager and token-based rather than lazy with
  trigger patterns, so `applyChatTemplateJinja()` may return
  `grammarLazy: false` and no `grammarTriggerPatterns` where 0.16 returned
  lazy triggers. Forward the fields as before (plus `grammarPrefill`) and
  it works.

### Added

- **`quantize(…, { signal })`.** An `AbortSignal` now cancels a running
  conversion. llama.cpp stops at the next tensor; if it had already started
  writing, the truncated output file is deleted before the Promise rejects
  with `signal.reason` (or an `AbortError`). A pre-existing file at
  `outputPath` is never touched when the abort lands before writing starts. An env teardown (Electron reload, worker exit) also
  interrupts a running quantize, so shutdown no longer has to wait for a
  multi-GB conversion to finish.
- **`PTQ1_0` quantization ftype** (1.75 bpw ternarization, new upstream).
- **`generate({ grammarPrefill })`.** This is text already at the end of the
  prompt that an eager grammar must consume before sampling starts. See the fix
  below. `chat()` sets it automatically.

### Fixed

- **`chat({ jsonSchema })` and eager tool-call grammars no longer repeat the
  assistant header.** Chat-template grammars from `applyChatTemplateJinja()`
  begin with the template's generation prompt (e.g.
  `<|im_start|>assistant\n` on Qwen/ChatML), which is already in the prompt.
  Upstream advances such grammars past it, and the wrapper did not, so the
  model was forced to emit the header a second time. That polluted `raw`
  output and could break JSON parsing. `chat()` now forwards
  `generationPrompt` as `grammarPrefill`. If you forward `rendered.grammar`
  to `generate()` yourself, pass `grammarPrefill: rendered.generationPrompt`.
- **`reasoningContent` is filled in, and the thinking block no longer stays
  in `content`.** The wrapper never asked llama.cpp to extract reasoning, so
  `chat()` / `parseChatResponse()` always returned `reasoningContent: ''` and
  left `<think>…</think>` (or Gemma's `<|channel>thought…<channel|>`) inside
  `content`, including an empty block with `enableThinking: false`. `content`
  is now the answer only and `reasoningContent` the thinking text without
  tags. This changes what `content` holds on thinking models: code that
  stripped the block itself should read the two fields instead. `raw` is
  unchanged.
- **`process.exit()` with an undisposed model no longer aborts on macOS.**
  `process.exit()` skips N-API cleanup, so Metal's static destructors found
  the model's buffers still allocated and aborted the process (SIGABRT, exit
  status 134 instead of the requested code), also in the middle of a
  generation. The package now disposes live models from a
  `process.on('exit')` listener. On env teardown (Electron reload, worker
  exit) undisposed models are also freed before the backend, not after it.
- **An invalid grammar no longer crashes the process.** A GBNF string that
  fails to parse (e.g. `root ::= [` or an undefined rule) used to abort
  Node. It now rejects with `failed to parse grammar` and the model stays
  usable.
- **`generate()` on a model loaded with `embeddings: true` and a pooling
  type other than `'none'` keeps working.** This llama.cpp skips the LM head
  for pooled-embedding contexts (upstream #30445), which would have turned
  every such `generate()` into a native assertion failure. The wrapper now
  turns embeddings off for the duration of a generation, as llama-server
  does. `embed()` results are unchanged.

### Notes

- `drySequenceBreakers`: llama.cpp now uses at most 64 distinct breakers
  and ignores the rest with a warning (init cost is O(breakers × vocab)).
- Verified on macOS ARM64 (Metal): the unit suite, the functional suite
  with Qwen2.5-1.5B-Instruct Q6_K, Qwen3.5-9B Q4_K_M and Gemma-4-12B, and
  all four smoke scripts. Throughput matches 0.16.0 (prefill ~2,550 tok/s, generation
  ~148 vs ~145 tok/s). The backend-DL layout builds and loads a model on
  macOS; Linux, Windows and Vulkan get their first test in the prebuild CI
  matrix.

## [0.16.0] - 2026-10-11

### Changed

- llama.cpp submodule updated to b11541 (`f2918ca`). Highlights inherited
  from upstream: Metal flash-attention kernels for more head-size pairs,
  few-row MMA matrix-vector kernels for most quant types, MoE expert
  caching (`moe_cache_size`, not yet exposed here), and the chat-parser
  refactor below.
- **Breaking:** saved session states from earlier releases no longer load.
  `saveState()` files are bound to the llama.cpp version that wrote them
  (as documented since 0.15.0), so this submodule bump invalidates existing
  snapshots — `loadState()` rejects them and the conversation must be
  re-processed (or re-saved) once. No code change is needed.
- **Breaking (edge case):** `applyChatTemplateJinja().parser` is now a
  compact handle string (`llama-node-parser:<id>`) instead of a serialized
  parser blob — upstream
  removed `common_peg_arena::save()/load()`. The contract is unchanged
  (treat it as an opaque string and round-trip it into
  `parseChatResponse`), but a handle is only valid on the model instance
  that produced it, while that instance is alive, for the 16 most recent
  `applyChatTemplateJinja` calls on it. Persisting the handle across
  processes or model reloads — which previously happened to work — no
  longer does; re-render the template to get a fresh one.

### Added

- **Vulkan GPU support in the Linux and Windows prebuilds.** The
  `linux-x64`, `linux-arm64` (new) and `win32-x64` platform packages are now
  built with `GGML_BACKEND_DL`: ggml backends ship as runtime-loadable
  libraries next to the addon instead of one statically linked CPU backend.
  At runtime the best CPU variant for the machine is picked by score
  (SSE4.2 → AVX-512/AMX on x86-64, armv8/armv9 on ARM — previously the
  prebuilds were capped at a fixed baseline), and the Vulkan backend
  (NVIDIA / AMD / Intel through the system Vulkan loader) is used when a
  loader + driver are present, falling back to CPU silently otherwise.
  Nothing to configure; `GGML_BACKEND_PATH` is honoured for out-of-tree
  backends. macOS prebuilds are unchanged (static, embedded Metal).
- **`linux-arm64` prebuilt platform package** — Graviton/Ampere servers and
  Docker on Apple Silicon no longer need a source build.
- **`LLAMA_NODE_BACKEND_DL=1` / `LLAMA_NODE_VULKAN=1`** environment
  variables for source builds (same mechanism as `LLAMA_ROOT`): enable the
  backend-DL layout and the ggml Vulkan backend respectively. Vulkan needs
  the Vulkan SDK (glslc + headers) at build time only.
- **`model.memoryUsage()`** — synchronous, non-blocking memory report:
  `{ modelBytes, nParams, stateBytes }`. `modelBytes` is the loaded weight
  footprint (`llama_model_size`), `stateBytes` the live context state size
  (`llama_state_get_size`: KV cache + RNG + logits). `stateBytes` is `null`
  before the first generation or while a decode holds the context — the JS
  thread only ever `try_lock`s `ctx_mutex_`, never blocks on it.

## [0.15.0] - 2026-10-09

### Added

- **LoRA adapters.** Pass `loras: ['adapter.gguf']` (or `{ path, scale }`
  objects) when loading a model to blend one or more LoRA adapters into
  generation. Works with both `new LlamaModel()` and the async
  `LlamaModel.load()`.
- **More sampling strategies** in `generate()`, all opt-in — existing calls
  behave exactly as before:
  - typical-p: `typicalP`
  - XTC: `xtcProbability`, `xtcThreshold`
  - top-n-sigma: `topNSigma`
  - DRY repetition penalty: `dryMultiplier`, `dryBase`, `dryAllowedLength`,
    `dryPenaltyLastN`, `drySequenceBreakers`
  - Mirostat v1/v2: `mirostat`, `mirostatTau`, `mirostatEta`
  - dynamic temperature: `dynatempRange`, `dynatempExponent`
  - adaptive-p: `adaptivePTarget`, `adaptivePDecay`
- **Reasoning budget for thinking models.** `chat({ reasoningBudget: 200 })`
  caps how many tokens the model may spend inside its thinking block and
  closes the block cleanly when the budget runs out (optionally injecting
  `reasoningBudgetMessage` first). The thinking tags are detected from the
  model's chat template automatically; `generate()` accepts the raw tag
  options for template-free setups, and `applyChatTemplateJinja` now reports
  the detected `thinkingStartTag` / `thinkingEndTags`.
- **Conversation snapshots.** `model.saveState(path, { tokens })` and
  `model.loadState(path)` save and restore the context state (KV cache), so
  a long conversation can resume later without re-processing the whole
  prompt. State files only load with the same model, context settings, and
  llama.cpp version that wrote them.
- **`loadMode` option** — finer control over how weights are loaded:
  `'auto' | 'none' | 'mmap' | 'mlock' | 'mmap+mlock' | 'directio'`. The
  existing `useMmap` / `useMlock` booleans keep working.
- `llamaVersion()` — the bundled llama.cpp version string, for diagnostics.
- `getModelInfo().suppressTokens` — tokens the model's metadata asks to
  suppress (empty for most text models; useful as `logitBias` bans).
- **Test suite.** `npm test` runs unit tests (no model required) and
  functional tests against a real model — set `LLAMA_NODE_MODEL_PATH` or
  answer the prompt. `npm run hooks:install` adds a pre-commit hook that
  runs the suite; unit tests also run on every platform in the release
  pipeline before anything is published. A `smoke_features.js` demo script
  covers the new features end to end.
- README now carries live Build / Tests status badges and links to this
  changelog, and GitHub release notes are generated from the matching
  changelog section automatically.

### Fixed

- **Stop sequences are no longer missed mid-token.** When a single sampled
  token contained a stop string in the middle (for example stopping on
  `"\n"` while the model emits a `"\n\n"` token), the stop could leak into
  the output. Output now ends exactly at the first stop occurrence.

## [0.14.0] - 2026-10-09

### Changed

- **Bumped `vendor/llama.cpp` from `74a80dd9` (June 2026) to the `v0.6.0` release
  (`d8123504`, 2026-10-05).** First upstream semver release; session/state
  formats move to `LLAMA_SESSION_VERSION 11` / `LLAMA_STATE_SEQ_VERSION 4`
  (not exposed by this wrapper, so no consumer impact).
- `useMmap` / `useMlock` keep their boolean JS surface but now map onto the new
  `llama_load_mode` enum (upstream replaced the `use_mmap`/`use_mlock` bools in
  `llama_model_params`). When neither option is supplied, the new
  `LLAMA_LOAD_MODE_AUTO` lets llama.cpp auto-detect based on device
  capabilities — previously the default was always mmap-on.
- `chat_templates.cpp` migrated from direct nlohmann usage to libcommon's new
  `common_json` wrapper (upstream no longer exposes nlohmann). No JS-visible
  change.
- Chat format names returned by `applyChatTemplateJinja` /accepted by
  `parseChatResponse` are now resolved by walking upstream's format registry
  instead of a hardcoded list, so new upstream formats (e.g. `peg-minimax-m3`)
  work without wrapper changes.
- `llama_sampler_init_penalties` call updated for the restored `n_vocab`
  parameter (internal; no behaviour change).

### Added

- `Q2_0` quantization ftype in `quantize()` / `quantizeFtypes()` (new in
  llama.cpp v0.6.0).

### Notes

- Verified on macOS ARM64 (Metal): `smoke.js`, `smoke_concurrent.js`
  (concurrency + abort), `smoke_chat_jinja.js` (Jinja templates, tool calls,
  lazy grammar), plus `inspect()`, async `LlamaModel.load()`, `embed()`.
