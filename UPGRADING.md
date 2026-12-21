# Upgrading llama-cpp-node-api

Upgrade notes for **code that uses this package**, newest first. The file
is written so a coding agent can work through it mechanically. For the full
history, see [CHANGELOG.md](CHANGELOG.md) next to this file; the typed API
surface with per-option documentation is `js/index.d.ts` in this package.

## How to use this file (agents: read first)

1. Find the installed version (`npm ls llama-cpp-node-api`) and the target
   version. Apply **every** section between them, oldest first.
2. Within a section:
   - **Action required**: each item has a search pattern (*Find*), a test
     for whether the hit is affected (*Affected if*) and a fix (*Fix*). Run
     the search over the consumer's source and apply the fix to every
     affected hit. If the search finds nothing, the item doesn't apply.
   - **Behaviour changes** need no code change unless the stated condition
     holds. Check that condition.
   - **Optional adoption** lists new capabilities. Don't adopt them unless
     the task asks for it.
   - **Verify** says how to confirm the upgrade worked.
3. Searches use ripgrep syntax: `rg -n '<pattern>' <src dirs>`. Leave out
   `node_modules`.

Item severity:
- 🔴 **breaks** — wrong results or errors if you don't act.
- 🟡 **check** — affects only some usages.
- 🟢 **safe** — informational.

---

## 0.16.x → 0.17.0

**llama.cpp:** b11541 → b13559 · **Public API removed:** none · **New options:** `generate({ grammarPrefill })`,
`quantize({ signal })`, ftype `'PTQ1_0'`

**Summary:** code that calls `applyChatTemplateJinja()` and then
`generate()` itself (usually for streaming) must pass `grammarPrefill`. Code
that reads the model's thinking out of `content` must switch to
`reasoningContent`. Code that branches on lazy-grammar fields or matches
native error text needs a look. Everything else needs no changes.

### Action required

#### 🔴 1. Forward `grammarPrefill` when you feed template grammars to `generate()` yourself

- **Find:** `rg -n 'applyChatTemplateJinja' ` and, in the same functions,
  `rg -n 'grammar\s*:'`
- **Affected if:** the result of `applyChatTemplateJinja()` (call it `r`) is
  rendered and `r.grammar` is passed to `generate()` (not `chat()`).
- **Fix:** add `grammarPrefill: r.generationPrompt` to those `generate()`
  options, next to `grammar: r.grammar`:
  ```js
  model.generate(r.prompt, {
      grammar: r.grammar,
      grammarTriggerPatterns: r.grammarTriggerPatterns,
      grammarTriggerTokens: r.grammarTriggerTokens,
      grammarPrefill: r.generationPrompt,      // new in 0.17
      stop: r.additionalStops,
  });
  ```
- **Why:** template grammars begin with the assistant header (e.g.
  `<|im_start|>assistant\n`), which is already at the end of the prompt.
  Without the prefill the model has to write it again, so the output starts
  with a duplicated header and JSON output can fail to parse. (0.16 had the
  same bug; 0.17 adds the fix.) Don't add `grammarPrefill` for grammars you
  wrote yourself: generation rejects if the grammar can't consume it.

#### 🔴 2. Read thinking from `reasoningContent`, not from `content`

- **Find:** `rg -n '</?think>|<\|channel>|<channel\|>|reasoningContent'`
- **Affected if:** code extracts or strips the thinking block from
  `chat().content` / `parseChatResponse().content` itself (a regex or
  `split` on `<think>`, `</think>`, `<|channel>thought`, `<channel|>`), or
  treats an empty `reasoningContent` as "the model did not think".
- **Fix:** delete the extraction and use the fields directly: `content` is
  now the answer only, and `reasoningContent` is the thinking text without
  tags. A regex that finds no tags in `content` is harmless, but code that
  *requires* the tags (e.g. `content.split('</think>')[1]`) now gets
  `undefined`.
- **Why:** up to 0.16 the wrapper never asked llama.cpp to extract reasoning,
  so `reasoningContent` was always `''` and the block stayed in `content`,
  including an empty `<think>\n\n</think>` (or Gemma's
  `<|channel>thought\n<channel|>`) with `enableThinking: false`. `raw` is
  unchanged: it still holds everything the model generated.

#### 🟡 3. Don't rely on tool-call grammars being lazy

- **Find:** `rg -n 'grammarLazy|grammarTriggerPatterns|grammarTriggerTokens'`
- **Affected if:** code *branches* on these fields. Examples:
  `if (r.grammarLazy)`, "tools are active only when trigger patterns
  exist", or asserting that `grammarTriggerPatterns.length > 0`.
- **Fix:** remove the assumption. With many templates (Gemma 4, Qwen 3.5,
  …) the tool-call grammar is now **eager and token-based**
  (`grammarLazy: false`, no trigger patterns), and free text is still allowed
  before the tool-call token. Passing the fields through unchanged (see
  item 1) is correct for both shapes.

#### 🟡 4. Update matching on native decode-error text

- **Find:** `rg -n 'llama_decode failed'`
- **Affected if:** code compares error messages against that string.
- **Fix:** the messages are now `llama_process failed, ret=N` and
  `llama_process failed in embedding mode`. Match `/llama_(decode|process) failed/`
  to support both versions.

#### 🟡 5. Remove workarounds for tool calls that came back empty

- **Find:** `rg -n 'toolCalls\.length\s*===?\s*0|<\|tool_call>|<tool_call>'`
- **Affected if:** the app parses `raw` / `content` itself, with a regex, to
  recover tool calls that `chat()` / `parseChatResponse()` missed.
- **Fix:** delete the fallback. `parseChatResponse()` now passes token IDs to
  the parser, so tool calls written with special tokens parse correctly again
  (this was needed for the new llama.cpp's token-aware parsers).

### Behaviour changes (no code change unless noted)

- 🟢 **An invalid GBNF grammar rejects** with `failed to parse grammar`
  instead of crashing the process. If you validated grammars in a child
  process or a sandbox purely to survive that crash, you can drop it.
- 🟢 **`generate()` on a model loaded with `embeddings: true` + a pooling
  type** keeps working. The wrapper switches embeddings off for each
  generation; `embed()` output is unchanged. Alternating between `embed()`
  and `generate()` on the same instance costs a small re-setup each switch.
  If you do that in a tight loop, use two instances.
- 🟢 **`process.exit()` with a model that was never disposed** now exits
  with the requested code. On macOS it used to abort (SIGABRT, exit status
  134), also in the middle of a generation. The package registers one
  `process.on('exit')` listener that disposes live models. If you added a
  dispose-before-exit workaround for this, you can keep or drop it.
- 🟢 **`drySequenceBreakers`**: at most 64 distinct entries are used, and the
  rest are ignored with a log warning.
- 🟢 **Saved state files** (`saveState`) from 0.16.0 still load in 0.17.0
  (session format unchanged). This isn't guaranteed between releases.
- 🟢 **New model architectures and quant types** from llama.cpp load
  without code changes. `llamaVersion()` now returns `'1.2.0-dev'`.

### Optional adoption

- `quantize(input, output, { ftype, signal })`: cancel a running
  conversion with an `AbortSignal`. A partial output file is deleted; a file
  that already existed is kept if the abort lands before writing starts.
- `quantize(…, { ftype: 'PTQ1_0' })`: 1.75 bpw ternary quantization.

### Verify

- Run the app's chat, tool-call and JSON-schema paths once. The `raw` output
  must not start with the assistant header, `toolCalls` must be filled in for
  tool-trained models, and on a thinking model `content` must hold no
  thinking tags while `reasoningContent` holds the thinking text.
- `require('llama-cpp-node-api').llamaVersion()` → `'1.2.0-dev'`.

---

## 0.15.x → 0.16.0

**llama.cpp:** v0.6.0 → b11541

### Action required

#### 🔴 1. Re-create saved session states

- **Find:** `rg -n 'loadState\('`
- **Affected if:** the app loads state files written by 0.15 or earlier.
- **Fix:** those files no longer load: `loadState()` rejects. Catch the
  rejection, reprocess the conversation once, then `saveState()` again.

#### 🟡 2. Don't persist `parser` handles

- **Find:** `rg -n '\.parser\b'`
- **Affected if:** `applyChatTemplateJinja().parser` is stored across
  process restarts or model reloads, or used on a different model instance.
- **Fix:** keep it in memory next to the model instance that produced it and
  re-render to get a fresh one. Only the 16 most recent handles per instance
  stay valid.

### Optional adoption

- `model.memoryUsage()` → `{ modelBytes, nParams, stateBytes }`.
- The Linux/Windows prebuilds pick up Vulkan GPUs automatically. In Electron,
  `asarUnpack` the whole `node_modules/@llama-cpp-node-api/**` directory.
