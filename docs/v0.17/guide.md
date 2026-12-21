# llama-cpp-node-api 0.17 — Guide

> Applies to **0.17.x**. It bundles llama.cpp **b13559** (`6a72ead`).
> Other versions: [`docs/README.md`](../README.md). Changes since 0.16:
> [CHANGELOG](../../CHANGELOG.md).

**New in 0.17:** `generate({ grammarPrefill })` ([§5.3](#53-structured-output-with-applychattemplatejinja-grammars)),
`quantize({ signal })` and the `PTQ1_0` ftype ([§10](#10-quantize--quantizeftypes)).
`generate()` now works on pooled-embedding models ([§6](#6-embeddings)),
an invalid grammar rejects instead of crashing the process
([§4.1](#41-gbnf-grammars)), and tool calls written with special tokens parse
again on the new llama.cpp ([§5.2](#52-applychattemplatejinjamessages-opts-and-parsechatresponsetext-opts)).
`reasoningContent` is now filled in (the thinking block no longer stays in
`content`), and `process.exit()` with a live model no longer aborts on macOS
([§12](#12-lifecycle-threading--errors)).

## Contents

1. [Install & build](#1-install--build)
2. [Loading a model](#2-loading-a-model)
3. [`generate()`](#3-generate)
4. [Grammars & cancellation](#4-grammars--cancellation)
5. [Chat templates, tool calls & `chat()`](#5-chat-templates-tool-calls--chat)
6. [Embeddings](#6-embeddings)
7. [Session state](#7-session-state)
8. [Introspection & tokenization](#8-introspection--tokenization)
9. [`LlamaModelPool`](#9-llamamodelpool)
10. [`quantize` / `quantizeFtypes`](#10-quantize--quantizeftypes)
11. [`inspect()`](#11-inspect)
12. [Lifecycle, threading & errors](#12-lifecycle-threading--errors)
13. [End-to-end examples](#13-end-to-end-examples)

---

## 1. Install & build

```bash
npm install llama-cpp-node-api
```

```js
const { LlamaModel } = require('llama-cpp-node-api');
```

Installing from npm pulls a prebuilt N-API binary for your platform through
`optionalDependencies`, so you need no compiler. The same binary works in
Node ≥ 18 and in Electron (main process only).

| Platform package | GPU |
|---|---|
| `darwin-arm64`, `darwin-x64` | Metal (built in) |
| `linux-x64`, `linux-arm64`, `win32-x64` | Vulkan (NVIDIA / AMD / Intel) through the system Vulkan loader. Without one it falls back to CPU silently. |

On Linux and Windows the ggml backends ship as runtime-loaded libraries next
to the addon. The best CPU variant for the machine is picked at load time.
Keep the platform package directory together; in Electron, `asarUnpack` the
whole `node_modules/@llama-cpp-node-api/**` tree. CUDA is not prebuilt.

### Building from source

The prerequisites are CMake ≥ 3.15 and a C++17 compiler. Clone with submodules:

```bash
git clone --recurse-submodules https://github.com/sir-ingvarr/llama-cpp-node-api.git
npm install
npm run build          # Metal on macOS, CPU elsewhere
npm run build:cpu      # disable Metal
npm run build:cuda     # CUDA
npm run build:debug    # debug symbols
npm run rebuild        # clean rebuild

# The layout the Linux/Windows prebuilds use (runtime-loaded CPU variants + Vulkan;
# the Vulkan SDK is needed at build time only)
LLAMA_NODE_BACKEND_DL=1 LLAMA_NODE_VULKAN=1 npm run rebuild

# Link against an already-built llama.cpp tree instead of the submodule
LLAMA_ROOT=/path/to/llama.cpp npm run build:root
```

Pass build switches as **environment variables**, not as `-D` flags, because
cmake-js does not forward those reliably. The addon is written to
`build/Release/llama_node.node`. A prebuilt package in `node_modules`
takes priority over the local build. Delete
`node_modules/@llama-cpp-node-api` while you work on native code.

---

## 2. Loading a model

```ts
new LlamaModel(modelPath: string, opts?: LlamaModelOptions)          // sync, blocks the event loop
LlamaModel.load(modelPath: string, opts?: LlamaModelOptions): Promise<LlamaModel>  // async
```

Use `LlamaModel.load()` anywhere the event loop matters (servers, Electron).
It loads weights and LoRA adapters on a worker thread. The constructor is
fine for CLIs and scripts. Both throw or reject with
`Failed to load model: <path>` for a missing or invalid file.

| Option | Default | Description |
|---|---|---|
| `nGpuLayers` | `99` | Layers to offload to the GPU. `0` = CPU only. |
| `nCtx` | `2048` | Context size in tokens. `generate()` can override it per call. |
| `embeddings` | `false` | Embedding mode; enables `embed()` ([§6](#6-embeddings)). |
| `poolingType` | model default | `'unspecified' \| 'none' \| 'mean' \| 'cls' \| 'last' \| 'rank'`. |
| `cacheTypeK` / `cacheTypeV` | `'f16'` | KV-cache quantization: `'f32' \| 'f16' \| 'bf16' \| 'q8_0' \| 'q4_0' \| 'q4_1' \| 'iq4_nl' \| 'q5_0' \| 'q5_1'`. `q8_0` halves KV memory. A quantized V cache usually needs `flashAttention: 'on'`. |
| `flashAttention` | `'auto'` | `'auto' \| 'on' \| 'off'`. |
| `nThreads` / `nThreadsBatch` | llama.cpp default | CPU threads for single-token decode and for prompt/batch processing. |
| `loadMode` | `'auto'` | `'auto' \| 'none' \| 'mmap' \| 'mlock' \| 'mmap+mlock' \| 'directio'`. Wins over the two booleans below. |
| `useMmap` / `useMlock` | — | Legacy booleans, mapped onto `loadMode`. If neither is set, llama.cpp chooses (`'auto'`). |
| `loras` | `[]` | LoRA adapters, as `'adapter.gguf'` or `{ path, scale }` (scale defaults to 1.0). They are loaded with the model and applied to every context. |

```js
const model = await LlamaModel.load('/models/qwen2.5-7b-instruct-q4_k_m.gguf', {
    nCtx: 8192,
    cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', flashAttention: 'on',
});
```

The `llama_context` (KV cache) is created lazily by the first
`generate()`, `embed()` or `loadState()`, on the worker thread.
`contextLength` is `0` until then.

---

## 3. `generate()`

```ts
generate(prompt: string, opts?: GenerateOptions): AsyncGenerator<string>
generate(prompt, { logprobs: true } | { topLogprobs: n }): AsyncGenerator<TokenWithLogprobs>
```

The prompt is tokenized as-is: special-token syntax is parsed, and BOS is
added on the first turn of a context. Render chat messages with
[§5](#5-chat-templates-tool-calls--chat) first.

```js
for await (const piece of model.generate(prompt, { nPredict: 256, temperature: 0.7 })) {
    process.stdout.write(piece);
}
```

### 3.1 Options

**Core**

| Option | Default | Description |
|---|---|---|
| `nPredict` | `256` | Max new tokens. `0` or negative = until EOS or the context is full. |
| `temperature` | `0.8` | `0` = greedy. |
| `seed` | random | Fixes the stochastic samplers (dist / XTC / mirostat / adaptive-p). |
| `stop` | `[]` | Stop strings. Output ends right before the first match, even when the match sits mid-token. |
| `resetContext` | `false` | Clear the KV cache first. Otherwise the prompt is appended to the previous context ([§3.3](#33-context-accumulation)). |
| `nCtx` | model `nCtx` | Per-call context size. A different value recreates the context, and the KV cache is lost. |
| `signal` | — | `AbortSignal` for this call ([§4.3](#43-cancellation)). |
| `logprobs` / `topLogprobs` | `false` / `0` | Yield `{ text, logprob, topLogprobs }` objects ([§3.2](#32-logprobs)). |
| `logitBias` | `{}` | `{ [tokenId]: bias }`, added to the raw logits before the grammar runs. |

**Truncation and penalties.** The sampler chain runs in the order shown in [§3.4](#34-sampler-chain-order).

| Option | Default | Description |
|---|---|---|
| `topK` | `40` | `0` disables. |
| `topP` | `0.95` | `1` disables. |
| `minP` | `0` | Typical value: `0.05`. |
| `typicalP` | `1.0` | Locally typical sampling. `1` disables. |
| `topNSigma` | `-1` | Keep logits within n σ of the max. `-1` disables. |
| `xtcProbability` / `xtcThreshold` | `0` / `0.1` | Exclude-top-choices sampler. |
| `repeatPenalty` / `repeatLastN` | `1.0` / `64` | Classic repetition penalty. |
| `dryMultiplier` | `0` | DRY penalty (typical value `0.8`). `0` disables. |
| `dryBase` / `dryAllowedLength` / `dryPenaltyLastN` | `1.75` / `2` / `64` | DRY tuning. |
| `drySequenceBreakers` | `['\n', ':', '"', '*']` | At most **64 distinct** breakers are used. The rest are ignored with a warning, because init cost is breakers × vocab. |
| `dynatempRange` / `dynatempExponent` | `0` / `1.0` | Entropy-scaled temperature. |
| `mirostat` | `0` | `1` or `2` replaces the truncation stack. `mirostatTau` defaults to `5.0` and `mirostatEta` to `0.1`. |
| `adaptivePTarget` / `adaptivePDecay` | `-1` / `0.9` | Adaptive-p sampling, which replaces the final `dist` sampler. |

**Grammar and reasoning:** see [§4](#4-grammars--cancellation) and [§5.4](#54-reasoning-budget).
The options are `grammar`, `grammarFile`, `grammarTriggerPatterns`,
`grammarTriggerTokens`, `grammarPrefill`, `preservedTokens`,
`reasoningBudget`, `reasoningBudgetStartTag`, `reasoningBudgetEndTags`,
`reasoningBudgetMessage` and `reasoningBudgetPrefill`.

### 3.2 Logprobs

```js
for await (const { text, logprob, topLogprobs } of model.generate(prompt,
        { nPredict: 8, temperature: 0, topLogprobs: 5 })) {
    console.log(text, logprob, topLogprobs);   // topLogprobs: [{ token, logprob }]
}
```

Logprobs come from the **raw** model distribution, before grammar,
penalties or truncation. With stop sequences, one yielded chunk can span
several sampled tokens. Its `logprob` is then the most recent token's
value, so avoid `stop` when you need exact token alignment.

### 3.3 Context accumulation

Unless `resetContext: true`, each call continues the same KV sequence. A
follow-up prompt is appended at the next position, so a multi-turn
conversation only pays for its new tokens:

```js
for await (const _ of model.generate(turn1, { resetContext: true })) {}
for await (const t of model.generate(turn2)) process.stdout.write(t); // turn1 still in context
```

The last sampled token of a call is **not** fed back into the context. Start
the next prompt with whatever text should follow. Once the context is
full, the next call rejects with `context size exceeded`; reset, or use a
larger `nCtx`.

### 3.4 Sampler chain order

The chain runs: reasoning budget → logit bias → grammar → repeat penalty →
DRY → top-n-σ → top-k → typical → top-p → min-p → XTC → temperature or
dynatemp → dist or adaptive-p. With `mirostat`, it runs: … → grammar →
temperature → mirostat. The grammar runs before the probability filters
so they can't throw away tokens the grammar requires. Logit bias runs before
the grammar, so a bias can't revive a token the grammar forbids.

---

## 4. Grammars & cancellation

### 4.1 GBNF grammars

```js
const out = model.generate('Is water wet? Answer:', {
    grammar: 'root ::= "yes" | "no"',     // or grammarFile: './answer.gbnf' (read asynchronously)
});
```

A grammar that fails to parse rejects with `failed to parse grammar`, and
the model stays usable. Up to 0.16 this aborted the process. Generation ends
cleanly when the grammar is fully satisfied.

### 4.2 Lazy grammars

If you set `grammarTriggerPatterns` (regexes) or `grammarTriggerTokens` (token
ids), the grammar stays **inactive** until a trigger appears in the output,
then constrains the rest. Tool-call templates use this so the model
can write prose first and only becomes constrained once it emits a call marker.

### 4.3 Cancellation

| Mechanism | Scope | Outcome |
|---|---|---|
| `opts.signal` | one call | The generator throws `signal.reason` if set, otherwise an `AbortError`. |
| `break` / `return` out of `for await` | one call | The native worker is aborted; nothing keeps decoding in the background. |
| `model.abort()` | every running and queued call on the model | The streams end **without** an error and may be truncated. |
| `model.dispose()` | everything | Same as `abort()`, then native memory is freed. |

Aborts are lock-free. They take effect inside the running decode, not at the
next token boundary.

---

## 5. Chat templates, tool calls & `chat()`

### 5.1 `chat(opts)`: one call does it all

```ts
chat(opts: ChatOptions): Promise<ChatResult>
// ChatResult: { content, reasoningContent, toolCalls: [{ name, arguments, id }], format, raw }
```

`chat()` renders the messages with the model's Jinja template, generates, and
parses the result. It forwards the template's grammar, triggers, stops,
`grammarPrefill` and reasoning tags for you. It takes all `generate()` options
except the grammar ones, plus:

| Option | Description |
|---|---|
| `messages` | OpenAI-style messages, including `tool` and assistant `tool_calls` entries. |
| `tools` | `[{ type: 'function', function: { name, description, parameters } }]`. The flat `{ name, … }` form is also accepted. |
| `toolChoice` | `'auto'` (default), `'required'` or `'none'`. |
| `parallelToolCalls` | Allow several calls in one turn. Default `false`. |
| `jsonSchema` | Constrain the answer to a JSON schema (object or JSON string). |
| `enableThinking` | Toggle the reasoning block where the template supports it. Default `true`. |
| `reasoningBudget` / `reasoningBudgetMessage` | See [§5.4](#54-reasoning-budget). |
| `chatTemplateKwargs` | Extra Jinja variables, as JSON strings. |
| `chatTemplateOverride` | Full Jinja source that replaces the embedded template. |

`chat()` buffers the whole output, and `logprobs` is ignored. To stream,
use the primitives in [§5.3](#53-structured-output-with-applychattemplatejinja-grammars).

```js
const res = await model.chat({
    messages: [{ role: 'user', content: 'Give me a color as JSON.' }],
    jsonSchema: { type: 'object', properties: { color: { type: 'string' } }, required: ['color'] },
    temperature: 0,
});
JSON.parse(res.content);   // { color: 'blue' }
```

### 5.2 `applyChatTemplateJinja(messages, opts?)` and `parseChatResponse(text, opts)`

`applyChatTemplateJinja()` takes the same template options as `chat()`
(`tools`, `toolChoice`, `parallelToolCalls`, `jsonSchema`, `enableThinking`,
`chatTemplateKwargs`, `chatTemplateOverride`, plus `addGenerationPrompt`,
default `true`, and a raw `grammar`, used only when there are no tools and no
schema). It returns:

| Field | Meaning |
|---|---|
| `prompt` | The rendered prompt for `generate()`. |
| `format` | Parser family, e.g. `'Content-only'`, `'peg-native'`, `'peg-simple'`, `'peg-gemma4'`, or `'legacy'` (alias-template fallback). |
| `grammarLazy` | Whether `grammar` waits for a trigger. Many tool-call grammars are now **eager and token-based** (`root ::= trigger`, with free text allowed until the tool-call token), so expect `false` and no trigger patterns there. |
| `parser` | Opaque handle for `parseChatResponse()`. It is valid only on the same model instance, for its 16 most recent renders. Don't persist it. |
| `generationPrompt` | The assistant-turn prefix at the end of `prompt`. |
| `grammar`, `grammarLazy`, `grammarTriggerPatterns`, `grammarTriggerTokens`, `preservedTokens` | Output constraints for tools or a JSON schema. |
| `additionalStops` | Stop strings the template needs; merge them into `stop`. |
| `thinkingStartTag`, `thinkingEndTags` | Reasoning-block tags, when the template has them. |

`parseChatResponse(text, { format, parser, generationPrompt, isPartial? })`
returns `{ content, reasoningContent, toolCalls }`. The thinking block
(`<think>…</think>`, Gemma's `<|channel>thought…<channel|>`) goes to
`reasoningContent` without its tags, and `content` holds only the answer
(up to 0.16 the block stayed in `content` and `reasoningContent` was always
empty). Tool-call `arguments` is a JSON **string**. The text is re-tokenized before parsing, because upstream
parsers match special tokens (e.g. `<|tool_call>`) by token ID. With `format: 'legacy'`, the text is returned unchanged as
`content`.

Some GGUFs store a template *alias* (e.g. `mistral-v7-tekken`) instead of
Jinja source. Those fall back to llama.cpp's built-in renderer
(`format: 'legacy'`). Tools and `jsonSchema` throw on that path; supply
`chatTemplateOverride` to use them.

`applyChatTemplate(messages, { addAssistant? })` is the older, Jinja-free
renderer. It handles plain `{ role, content }` messages only.

### 5.3 Structured output with `applyChatTemplateJinja` grammars

When you call `generate()` yourself, for example to stream, forward the
template's constraints. **New in 0.17:** pass `generationPrompt` as
`grammarPrefill`. An eager template grammar starts with the assistant
header (e.g. `<|im_start|>assistant\n`), which is already at the end of the
prompt. Without the prefill, the model is forced to write the header
again, as it was in 0.16.

```js
const r = model.applyChatTemplateJinja(messages, { tools });   // or { jsonSchema }

let raw = '';
for await (const t of model.generate(r.prompt, {
    grammar:                r.grammar,
    grammarTriggerPatterns: r.grammarTriggerPatterns,
    grammarTriggerTokens:   r.grammarTriggerTokens,
    grammarPrefill:         r.generationPrompt,   // ignored for lazy grammars
    stop:                   r.additionalStops,
})) {
    process.stdout.write(t);
    raw += t;
}
const msg = model.parseChatResponse(raw, {
    format: r.format, parser: r.parser, generationPrompt: r.generationPrompt,
});
```

`grammarPrefill` applies only to **eager** grammars. Leave it unset for
grammars you wrote yourself. If the grammar can't consume the prefill,
generation rejects with `grammarPrefill does not match the grammar: …`.

### 5.4 Reasoning budget

`chat({ reasoningBudget: 200 })` limits how many tokens the model may spend
inside its thinking block. When the budget runs out, the block is closed
cleanly, optionally after `reasoningBudgetMessage`. The tags come from the
template. If it has none, the option does nothing. For direct `generate()`
calls, pass `reasoningBudget`, `reasoningBudgetStartTag`,
`reasoningBudgetEndTags` and `reasoningBudgetPrefill` (the
`generationPrompt`). Don't combine a budget with an *eager* grammar; lazy
tool-call grammars are fine.

---

## 6. Embeddings

```js
const enc = await LlamaModel.load('/models/nomic-embed-text-v1.5.Q4_K_M.gguf', {
    embeddings: true, poolingType: 'mean',
});
const vec = await enc.embed('hello world');   // Float32Array(n_embd)
```

- `embed()` rejects unless the model was loaded with `embeddings: true`.
- Each call starts from a fresh KV cache. The input must fit in `nCtx`.
- With `poolingType: 'none'`, the last token's embedding is returned.
- A **generative** model loaded with `embeddings: true` can still call
  `generate()`. With pooling other than `'none'`, llama.cpp skips the LM head,
  so the wrapper turns embeddings off for the length of each `generate()` and
  back on afterwards. Results from `embed()` are unaffected. Expect a small
  graph re-reservation cost when you alternate between the two.
- `embed()` and `generate()` on the same model queue behind each other.

---

## 7. Session state

```ts
saveState(path: string, opts?: { tokens?: number[] }): Promise<void>
loadState(path: string): Promise<number[]>
```

These save and restore the context (KV cache + RNG), so a long
conversation can resume without reprocessing its prompt. `tokens` is stored
with the state and handed back by `loadState()`, by llama.cpp's session-token
convention, which tracks what the KV holds. `saveState` needs a live context:
run a generation first. After `loadState`, `generate()` continues
at the end of the restored sequence.

State files are tied to the model, the context settings and the llama.cpp
version that wrote them. (0.16.0 files happen to load in 0.17.0; don't
count on that across releases.)

---

## 8. Introspection & tokenization

| API | Returns |
|---|---|
| `model.contextLength` | Context size, or `0` before the context exists or after `dispose()`. |
| `model.chatTemplate` | The embedded Jinja template string, or `null`. |
| `model.getModelInfo()` | `{ description, nParams, modelSize, trainContextLength, embeddingSize, nLayer, vocabSize, specialTokens: { bos, eos, eot }, suppressTokens }` |
| `model.memoryUsage()` | `{ modelBytes, nParams, stateBytes }`. Synchronous and never blocks. `stateBytes` is `null` before the first context exists or while a decode holds it. |
| `model.tokenize(text, { addSpecial = true, parseSpecial = false })` | `number[]` |
| `model.detokenize(tokens, { removeSpecial = false, unparseSpecial = false })` | `string` |
| `llamaVersion()` | The bundled llama.cpp version string, e.g. `'1.2.0-dev'`. |

---

## 9. `LlamaModelPool`

```js
const pool = new LlamaModelPool();
pool.register('chat',  '/models/llama-3.1-8b.gguf', { nCtx: 4096 });  // nothing loaded yet
for await (const t of pool.generate('chat', prompt)) process.stdout.write(t);
pool.unload('chat');   // dispose it and remove the registration
pool.dispose();        // dispose everything
```

`load(name)` returns the live `LlamaModel`, constructing it synchronously on
first use. Registering the same name twice throws, and so does an unknown
name. Use `LlamaModel.load()` directly when the load must not block.

---

## 10. `quantize` / `quantizeFtypes`

```ts
quantize(inputPath: string, outputPath: string, opts: QuantizeOptions): Promise<void>
quantizeFtypes(): QuantizeFtype[]
```

Converts GGUF → GGUF on a worker thread. llama.cpp prints its progress to
stderr. Converting from Hugging Face / safetensors is out of scope (use
llama.cpp's `convert_hf_to_gguf.py`).

| Option | Default | Description |
|---|---|---|
| `ftype` | **required** | A name from `quantizeFtypes()` (`'Q4_K_M'`, `'Q8_0'`, `'IQ4_XS'`, `'PTQ1_0'`, …) or the raw enum value. |
| `nthread` | hardware threads | |
| `allowRequantize` | `false` | Required when the input is already quantized. |
| `quantizeOutputTensor` | `true` | Also quantize `output.weight`. |
| `onlyCopy` / `pure` / `keepSplit` / `dryRun` | `false` | Copy tensors as-is / use one type for every tensor / keep the input's shards / compute sizes only. |
| `signal` | — | **New in 0.17.** Cancels the conversion; see below. |

**Cancellation (new in 0.17).** When the signal fires, llama.cpp stops at the
next tensor. If it had already started writing, the truncated output file
is deleted, and only then does the Promise reject with `signal.reason` or an
`AbortError`. With `keepSplit`, shard files are left on disk. An abort that
lands before writing starts (including an already-aborted signal) never
touches a pre-existing file at `outputPath`. If the conversion finishes first, the Promise resolves
normally. Tearing down the environment (Electron reload, worker exit) also
interrupts a running quantize.

```js
const ac = new AbortController();
const job = quantize('in-f16.gguf', 'out-q4.gguf', { ftype: 'Q4_K_M', signal: ac.signal });
cancelButton.onclick = () => ac.abort();
await job;
```

New ftype in 0.17: **`PTQ1_0`** (1.75 bpw ternarization, group 128).

---

## 11. `inspect()`

```ts
inspect(path: string, opts?: { cache?: boolean }): Promise<GgufInspectResult>
clearInspectCache(): void
```

Reads the GGUF header, metadata and tensor descriptors **without loading
weights**: `{ version, alignment, dataOffset, metadata, tensors: [{ name, type, offset, size }] }`.
64-bit integers, offsets and sizes are `bigint`. Tensor `type` is the ggml
type name. Results are memoized per canonical path and invalidated when the file's
mtime or size changes. The LRU keeps 8 entries; override that with
`LLAMA_NODE_INSPECT_CACHE_MAX`, where `0` disables the cache. Arrays
longer than 16M elements are rejected, which guards against malformed files.

---

## 12. Lifecycle, threading & errors

- **Threading.** Every decode, load, embed, state and quantize call runs on
  libuv worker threads. The JS thread never waits on the context lock, so
  timers, I/O and abort signals keep firing during generation. Concurrent
  `generate()` / `embed()` calls on one model queue up and run one at a time.
- **`dispose()`** is idempotent. It aborts everything in flight, waits for the
  active decode, then frees the context and the weights. Any later call throws
  `LlamaModel: instance has been disposed`. Both classes support `using`
  (`Symbol.dispose`).
- **Shutdown.** On env teardown (Electron reload, `worker_threads` exit),
  running decodes and quantizes are interrupted and drained, waiting up to
  5 s, then models that were never disposed are freed, then the backend.
  On `process.exit()` (which skips env teardown) the package disposes every
  live model from a `process.on('exit')` listener, so the process exits with
  the code you asked for even in the middle of a generation. Up to 0.16 that
  aborted on macOS (SIGABRT, status 134).

| Situation | Error |
|---|---|
| Model file missing or invalid | `Failed to load model: <path>` |
| LoRA adapter fails to load | `Failed to load LoRA adapter: <path>` |
| Method called after `dispose()` | `LlamaModel: instance has been disposed` |
| Prompt doesn't fit in the remaining context | `context size exceeded` |
| Grammar doesn't parse | `failed to parse grammar` |
| `grammarPrefill` rejected by the grammar | `grammarPrefill does not match the grammar: …` |
| `mirostat` is not 0, 1 or 2 | `generate: mirostat must be 0, 1 or 2` |
| Native decode failure | `llama_process failed, ret=N` (`llama_decode failed, …` up to 0.16) |
| `generate()` cancelled through `signal` | `signal.reason`, or `AbortError` |
| `embed()` without `embeddings: true` | `embed() requires the model to be loaded with { embeddings: true }` |
| `embed()` input longer than `nCtx` | `input exceeds context size (N > M)` |
| `saveState()` before any generation | `saveState: no context to save — run a generation first` |
| `loadState()` with a bad or incompatible file | `llama_state_load_file failed: <path>…` |
| Tools/schema used with an alias template | `applyChatTemplateJinja: model's embedded template is a legacy alias; …` |
| Stale or foreign `parser` handle | `parseChatResponse: parser handle has expired or belongs to another model instance …` |
| Unknown chat `format` | `Unknown chat format name: <name>` |
| `quantize` with an unknown ftype | `Unknown ftype: <name>` |
| `quantize` failed natively | `llama_model_quantize failed (code N)` |
| `quantize` cancelled through `signal` | `signal.reason`, or `AbortError` (native message: `quantize interrupted` mid-write, `quantize aborted` before it) |
| Pool: unknown or duplicate name | `LlamaModelPool: unknown model '<name>'` / `… is already registered` |

Worker-side errors reject the generator's next `next()` (so wrap
`for await` in try/catch) or the returned Promise.

---

## 13. End-to-end examples

### Tool calling

```js
const weather = {
    type: 'function',
    function: {
        name: 'get_weather',
        description: 'Current weather for a city.',
        parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
    },
};

const messages = [{ role: 'user', content: "What's the weather in Paris?" }];
const first = await model.chat({ messages, tools: [weather], temperature: 0.3 });

if (first.toolCalls.length) {
    messages.push({
        role: 'assistant', content: first.content,
        tool_calls: first.toolCalls.map((c, i) => ({
            id: c.id || `call_${i}`, type: 'function',
            function: { name: c.name, arguments: c.arguments },
        })),
    });
    for (const [i, c] of first.toolCalls.entries()) {
        const result = await runTool(c.name, JSON.parse(c.arguments));
        messages.push({ role: 'tool', tool_call_id: c.id || `call_${i}`, content: JSON.stringify(result) });
    }
    const final = await model.chat({ messages, tools: [weather] });
    console.log(final.content);
} else {
    console.log(first.content);
}
```

The full flow needs a tool-trained model whose template supports tools
(Llama 3.1+, Qwen 2.5/3, Hermes, Mistral Nemo, …).

### Per-request timeout

```js
async function generateWithTimeout(model, prompt, ms) {
    const signal = AbortSignal.timeout(ms);
    let out = '';
    try {
        for await (const t of model.generate(prompt, { nPredict: -1, signal })) out += t;
    } catch (err) {
        if (err.name !== 'TimeoutError' && err.name !== 'AbortError') throw err;
    }
    return out;
}
```

### Streaming over HTTP

```js
http.createServer(async (req, res) => {
    const ac = new AbortController();
    req.on('close', () => ac.abort());           // client went away → stop decoding
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    try {
        const { prompt } = model.applyChatTemplateJinja([{ role: 'user', content: 'Hi!' }]);
        for await (const t of model.generate(prompt, { signal: ac.signal, resetContext: true })) res.write(t);
    } catch (err) {
        if (err.name !== 'AbortError') res.write(`\n[error: ${err.message}]`);
    }
    res.end();
}).listen(3000);
```
