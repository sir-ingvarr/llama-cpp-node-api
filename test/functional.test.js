// Functional tests — run against a real GGUF model.
//
//   LLAMA_NODE_MODEL_PATH=/path/to/model.gguf npm test
//
// The whole suite self-skips when LLAMA_NODE_MODEL_PATH is not set, so unit
// tests stay green in environments without a model. Any chat-capable
// instruct model works; a small one (e.g. Qwen2.5-1.5B Q6_K) keeps runs fast.
//
// Optional:
//   LLAMA_NODE_LORA_PATH — a LoRA adapter matching the model; enables the
//                          positive LoRA test (the error path runs always).
'use strict';

const { describe, it, before, after } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawnSync } = require('child_process');

const { LlamaModel, LlamaModelPool, inspect, quantize } = require('../js');

const MODEL = process.env.LLAMA_NODE_MODEL_PATH;
const LORA  = process.env.LLAMA_NODE_LORA_PATH;

const describeModel = MODEL ? describe : describe.skip;

if (!MODEL) {
    it('functional suite (set LLAMA_NODE_MODEL_PATH to enable)', (t) => t.skip());
}

async function collect(gen) {
    let text = '';
    for await (const tok of gen) text += typeof tok === 'string' ? tok : tok.text;
    return text;
}

// A question as the model expects to see it: rendered through its chat
// template (thinking off), with the template's stops. Instruct models are
// out of distribution on a bare prompt (Gemma 4 answers "The sun is" with
// "a a a a a…"), which makes a readability check on raw continuation test
// the model, not the code path. Falls back to the raw text when the model
// has no usable template.
function chatPrompt(m, question) {
    if (m.chatTemplate) {
        try {
            const r = m.applyChatTemplateJinja(
                [{ role: 'user', content: question }], { enableThinking: false });
            return { prompt: r.prompt, stop: r.additionalStops };
        } catch (_) { /* template can't render: use the raw text */ }
    }
    return { prompt: question, stop: undefined };
}

// Sanity-check that generated text looks like language rather than a stuck
// sampler: enough unique characters, and word breaks once there is room
// for several words. Grammar-constrained outputs are exempt (they may
// legitimately be a single word).
function assertReadableText(s, label) {
    const t = s.trim();
    assert.ok(t.length >= 3, `${label}: output too short: ${JSON.stringify(s)}`);
    const unique = new Set(t).size;
    assert.ok(unique >= 4,
        `${label}: only ${unique} unique characters in ${JSON.stringify(t)}`);
    assert.ok(!/^(.)\1+$/.test(t),
        `${label}: output is one repeated character: ${JSON.stringify(t)}`);
    if (t.length >= 24) {
        const spaces = (t.match(/\s/g) || []).length;
        assert.ok(spaces >= 2,
            `${label}: expected word breaks in ${JSON.stringify(t)}`);
    }
}

describeModel('LlamaModel functional', () => {
    /** @type {import('../js').LlamaModel} */
    let model;

    before(async () => {
        model = await LlamaModel.load(MODEL, { nCtx: 512 });
    });

    after(() => {
        model?.dispose();
    });

    // Tests that load their own instance of MODEL run with the shared one
    // unloaded. Two copies of a big model (e.g. a 12B Q6_K) can exceed the
    // Metal working set, which fails at random with
    // kIOGPUCommandBufferCallbackErrorOutOfMemory → "llama_process failed, ret=-3".
    async function exclusive(fn) {
        model.dispose();
        try {
            return await fn();
        } finally {
            model = await LlamaModel.load(MODEL, { nCtx: 512 });
        }
    }

    // Fresh-KV generation with quiet defaults; tests override as needed.
    const gen = (prompt, opts = {}) =>
        model.generate(prompt, { nPredict: 16, resetContext: true, ...opts });

    describe('model metadata', () => {
        it('getModelInfo() has the documented shape', () => {
            const info = model.getModelInfo();
            assert.equal(typeof info.description, 'string');
            assert.ok(info.nParams > 0);
            assert.ok(info.modelSize > 0);
            assert.ok(info.trainContextLength > 0);
            assert.ok(info.embeddingSize > 0);
            assert.ok(info.nLayer > 0);
            assert.ok(info.vocabSize > 0);
            assert.equal(typeof info.specialTokens.bos, 'number');
            assert.equal(typeof info.specialTokens.eos, 'number');
            assert.ok(Array.isArray(info.suppressTokens));
        });

        it('memoryUsage() reports weights, and context state after a generate', async () => {
            const before = model.memoryUsage();
            assert.ok(before.modelBytes > 0);
            assert.ok(before.nParams > 0);
            assert.equal(before.modelBytes, model.getModelInfo().modelSize);
            assert.equal(before.nParams, model.getModelInfo().nParams);
            // Context may or may not exist yet depending on test order.
            assert.ok(before.stateBytes === null || before.stateBytes > 0);

            await collect(gen('Hi', { nPredict: 2 }));
            // No decode in flight now, so the context is observable.
            const after = model.memoryUsage();
            assert.ok(after.stateBytes > 0, `expected stateBytes > 0, got ${after.stateBytes}`);
        });

        it('chatTemplate is a string or null', () => {
            const t = model.chatTemplate;
            assert.ok(t === null || typeof t === 'string');
        });

        it('tokenize/detokenize round-trips plain text', () => {
            const text = 'The quick brown fox jumps over the lazy dog.';
            const tokens = model.tokenize(text, { addSpecial: false });
            assert.ok(Array.isArray(tokens) && tokens.length > 0);
            assert.equal(model.detokenize(tokens), text);
        });
    });

    describe('generate()', () => {
        it('yields strings and respects nPredict', async () => {
            const chunks = [];
            for await (const tok of gen('The sky is', { nPredict: 8 })) {
                assert.equal(typeof tok, 'string');
                chunks.push(tok);
            }
            assert.ok(chunks.length > 0, 'no tokens produced');
            // One chunk per token (no stop sequences configured) — the cap
            // bounds the chunk count.
            assert.ok(chunks.length <= 8, `expected <= 8 chunks, got ${chunks.length}`);
        });

        it('free-form output reads like language', async () => {
            const out = await collect(gen('Write one sentence about the sea.', {
                nPredict: 32, temperature: 0,
            }));
            assertReadableText(out, 'free-form generation');
        });

        it('temperature 0 is deterministic', async () => {
            const a = await collect(gen('Count: one, two,', { temperature: 0 }));
            const b = await collect(gen('Count: one, two,', { temperature: 0 }));
            assert.equal(a, b);
        });

        it('a fixed seed is deterministic at temperature > 0', async () => {
            const opts = { temperature: 0.9, seed: 1234 };
            const a = await collect(gen('Write a word:', opts));
            const b = await collect(gen('Write a word:', opts));
            assert.equal(a, b);
        });

        it('stop sequences truncate the output and are not included', async () => {
            const out = await collect(gen('List:\n- apple\n- banana\n-', {
                nPredict: 64, stop: ['\n'],
            }));
            assert.ok(!out.includes('\n'), `output contains a stop sequence: ${JSON.stringify(out)}`);
        });

        it('logprobs mode yields objects with logprob and topLogprobs', async () => {
            let items = 0;
            for await (const item of gen('Hello', { nPredict: 4, topLogprobs: 3 })) {
                items++;
                assert.equal(typeof item.text, 'string');
                assert.equal(typeof item.logprob, 'number');
                assert.ok(item.logprob <= 0, 'logprob must be <= 0');
                assert.ok(Array.isArray(item.topLogprobs));
                assert.ok(item.topLogprobs.length <= 3);
                for (const alt of item.topLogprobs) {
                    assert.equal(typeof alt.token, 'string');
                    assert.equal(typeof alt.logprob, 'number');
                }
            }
            assert.ok(items > 0);
        });

        it('accepts logitBias without error', async () => {
            const eos = model.getModelInfo().specialTokens.eos;
            const out = await collect(gen('Hi', { nPredict: 4, logitBias: { [eos]: -100 } }));
            assert.equal(typeof out, 'string');
        });
    });

    describe('context accumulation', () => {
        // Positions are explicit with llama.cpp's llama_batch_ext: a
        // follow-up generate() must continue at the end of the KV sequence.
        it('a split prompt continues exactly like the single-shot prompt', async () => {
            // Decode "…Paris." (the 1 sampled token is never fed back), then
            // continue without resetting. Same tokens, same positions →
            // same greedy output as the joined prompt.
            await collect(gen('The capital of France is Paris.', { nPredict: 1, temperature: 0 }));
            const split = await collect(model.generate(' The capital of Italy is',
                { nPredict: 4, temperature: 0 }));
            const whole = await collect(gen('The capital of France is Paris. The capital of Italy is',
                { nPredict: 4, temperature: 0 }));
            assert.equal(split, whole);
        });

        it('overflowing the context is a clean error', async () => {
            await assert.rejects(collect(gen('word '.repeat(2000), { nPredict: 2 })),
                /context size exceeded/);
            assert.equal(typeof await collect(gen('Hi', { nPredict: 2 })), 'string');
        });
    });

    describe('samplers', () => {
        const configs = {
            'typical-p':   { typicalP: 0.9 },
            'xtc':         { xtcProbability: 0.5, xtcThreshold: 0.1 },
            'top-n-sigma': { topNSigma: 1.5 },
            'dry':         { dryMultiplier: 0.8 },
            'mirostat v1': { mirostat: 1 },
            'mirostat v2': { mirostat: 2 },
            'dynatemp':    { dynatempRange: 0.5 },
            'adaptive-p':  { adaptivePTarget: 0.3, minP: 0.05, topK: 0, topP: 1 },
        };
        for (const [name, cfg] of Object.entries(configs)) {
            it(`${name} produces readable output`, async () => {
                const out = await collect(gen('Describe the sea briefly.', {
                    seed: 42, nPredict: 24, ...cfg,
                }));
                assertReadableText(out, name);
            });
        }

        it('rejects an invalid mirostat version', async () => {
            await assert.rejects(collect(gen('x', { mirostat: 3 })), RangeError);
        });
    });

    describe('grammar', () => {
        const YES_NO = 'root ::= "yes" | "no"';

        it('eager grammar constrains output exactly', async () => {
            const out = await collect(gen('Is water wet? Answer:', {
                nPredict: 8, grammar: YES_NO,
            }));
            assert.ok(['yes', 'no'].includes(out),
                `grammar violated: ${JSON.stringify(out)}`);
        });

        it('a JSON grammar yields parseable JSON', async () => {
            const out = await collect(gen('Give me a JSON object with a name field.', {
                nPredict: 48,
                grammar: [
                    'root ::= "{" ws "\\"name\\"" ws ":" ws string ws "}"',
                    'string ::= "\\"" [a-zA-Z0-9 ]* "\\""',
                    'ws ::= [ \\t\\n]*',
                ].join('\n'),
            }));
            const parsed = JSON.parse(out);
            assert.equal(typeof parsed.name, 'string');
        });

        it('grammarFile is read and applied', async () => {
            const file = path.join(os.tmpdir(), `llama-node-test-${process.pid}.gbnf`);
            fs.writeFileSync(file, YES_NO);
            try {
                const out = await collect(gen('Is fire cold? Answer:', {
                    nPredict: 8, grammarFile: file,
                }));
                assert.ok(['yes', 'no'].includes(out),
                    `grammarFile violated: ${JSON.stringify(out)}`);
            } finally {
                fs.rmSync(file, { force: true });
            }
        });

        it('an invalid grammar rejects instead of crashing the process', async () => {
            // ≤ 0.16 pushed a null sampler into the chain and aborted.
            for (const grammar of ['root ::= [', 'root ::= undefined_rule']) {
                await assert.rejects(collect(gen('Hi', { grammar })),
                    /failed to parse grammar/);
            }
            // The model is still usable afterwards.
            assert.equal(await collect(gen('Is water wet? Answer:', {
                nPredict: 8, grammar: YES_NO,
            })).then((o) => ['yes', 'no'].includes(o)), true);
        });

        it('a grammarPrefill the grammar rejects is a clear error', async () => {
            await assert.rejects(
                collect(gen('Hi', { grammar: YES_NO, grammarPrefill: 'maybe' })),
                /grammarPrefill does not match the grammar/);
        });

        it('a lazy grammar stays inactive until its trigger fires', async () => {
            // The trigger pattern can never match, so the grammar must not
            // constrain the output at all.
            const out = await collect(gen('Write one sentence about the sea.', {
                nPredict: 24, temperature: 0,
                grammar: YES_NO,
                grammarTriggerPatterns: ['NEVER_MATCHES_\\d{9}'],
            }));
            assertReadableText(out, 'lazy grammar (untriggered)');
            assert.notEqual(out.trim(), 'yes');
            assert.notEqual(out.trim(), 'no');
        });
    });

    describe('chat templating', () => {
        it('parseChatResponse handles the legacy format standalone', () => {
            const msg = model.parseChatResponse('plain text answer', { format: 'legacy' });
            assert.equal(msg.content, 'plain text answer');
            assert.equal(msg.reasoningContent, '');
            assert.deepEqual(msg.toolCalls, []);
        });

        it('chat() returns readable content end to end', async (t) => {
            if (!model.chatTemplate) return t.skip('model has no chat template');
            const result = await model.chat({
                messages: [{ role: 'user', content: 'In one short sentence, what is the moon?' }],
                nPredict: 48, temperature: 0, resetContext: true,
            });
            assert.equal(typeof result.format, 'string');
            assertReadableText(result.content || result.reasoningContent, 'chat() content');
        });

        it('chat() moves the thinking block out of content into reasoningContent', async (t) => {
            if (!model.chatTemplate) return t.skip('model has no chat template');
            const messages = [{ role: 'user', content: 'What is 17 + 25? Think it through, then answer.' }];
            const tag = model.applyChatTemplateJinja(messages).thinkingStartTag?.trim();
            if (!tag) return t.skip('template has no thinking block');
            // ≤ 0.16 never asked the parser to extract reasoning: the block
            // stayed in `content` and reasoningContent was always ''.
            const res = await model.chat({ messages, nPredict: 256, temperature: 0, resetContext: true });
            assert.ok(!res.content.includes(tag),
                `thinking tag left in content: ${JSON.stringify(res.content.slice(0, 120))}`);
            assert.ok(res.reasoningContent.length > 0, 'reasoningContent is empty');
            // With thinking off, the template's empty block must not leak either.
            const off = await model.chat({
                messages, enableThinking: false, nPredict: 32, temperature: 0, resetContext: true,
            });
            assert.ok(!off.content.includes(tag),
                `empty thinking block left in content: ${JSON.stringify(off.content.slice(0, 120))}`);
        });

        it('jsonSchema flows through the template into a working grammar', async (t) => {
            if (!model.chatTemplate) return t.skip('model has no chat template');
            let rendered;
            try {
                rendered = model.applyChatTemplateJinja(
                    [{ role: 'user', content: 'Give me a color as JSON.' }],
                    { enableThinking: false,   // thinking models would spend nPredict in <think>
                      jsonSchema: {
                        type: 'object',
                        properties: { color: { type: 'string' } },
                        required: ['color'],
                    } });
            } catch (e) {
                return t.skip(`template cannot render schemas: ${e.message}`);
            }
            assert.ok(rendered.grammar, 'no grammar emitted for jsonSchema');
            // Template grammars begin with the assistant header that is
            // already in the prompt; grammarPrefill advances past it.
            const out = await collect(gen(rendered.prompt, {
                nPredict: 64, temperature: 0, grammar: rendered.grammar,
                grammarPrefill: rendered.generationPrompt,
                stop: rendered.additionalStops,
            }));
            const parsed = model.parseChatResponse(out, {
                format: rendered.format, parser: rendered.parser,
                generationPrompt: rendered.generationPrompt,
            });
            const json = JSON.parse(parsed.content.replace(/^```json\s*|\s*```$/g, ''));
            assert.equal(typeof json.color, 'string');
        });

        it('chat() with tools returns a parsed tool call', async (t) => {
            if (!model.chatTemplate) return t.skip('model has no chat template');
            const tools = [{ type: 'function', function: {
                name: 'get_weather', description: 'Current weather for a city.',
                parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] },
            } }];
            let rendered;
            try {
                rendered = model.applyChatTemplateJinja([{ role: 'user', content: 'x' }],
                    { tools, toolChoice: 'required' });
            } catch (e) {
                return t.skip(`template cannot render tools: ${e.message}`);
            }
            // Templates without tool calling (e.g. Gemma 3) render the
            // prompt but emit no tool-call grammar; the model then answers
            // in prose, which is correct behaviour, not a parsing failure.
            if (!rendered.grammar) {
                return t.skip(`template has no tool-call support (format ${rendered.format})`);
            }
            // Parsing is token-aware upstream: special tokens such as
            // <tool_call> / <|tool_call> must reach the parser as token ids,
            // or tool calls silently come back empty.
            const res = await model.chat({
                messages: [{ role: 'user', content: 'What is the weather in Paris?' }],
                tools, toolChoice: 'required',
                nPredict: 96, temperature: 0, resetContext: true,
            });
            assert.equal(res.toolCalls.length, 1, `no tool call parsed from ${JSON.stringify(res.raw)}`);
            assert.equal(res.toolCalls[0].name, 'get_weather');
            assert.match(JSON.parse(res.toolCalls[0].arguments).city, /paris/i);
        });

        it('chat() with jsonSchema returns schema-shaped JSON content', async (t) => {
            if (!model.chatTemplate) return t.skip('model has no chat template');
            const res = await model.chat({
                messages: [{ role: 'user', content: 'Give me a color as JSON.' }],
                jsonSchema: {
                    type: 'object',
                    properties: { color: { type: 'string' } },
                    required: ['color'],
                },
                enableThinking: false,
                nPredict: 64, temperature: 0, resetContext: true,
            });
            // Regression (≤ 0.16): the grammar was not prefilled with the
            // generation prompt, so the model re-emitted the assistant
            // header into the output before the JSON.
            assert.ok(!res.raw.includes(model.applyChatTemplateJinja(
                [{ role: 'user', content: 'x' }]).generationPrompt ?? '\u0000'),
                `assistant header leaked into output: ${JSON.stringify(res.raw)}`);
            const json = JSON.parse(res.content.replace(/^```json\s*|\s*```$/g, ''));
            assert.equal(typeof json.color, 'string');
        });
    });

    describe('context options', () => {
        it('quantized KV cache + forced flash attention generate readable text', () => exclusive(async () => {
            const scratch = await LlamaModel.load(MODEL, {
                nCtx: 256, cacheTypeK: 'q8_0', cacheTypeV: 'q8_0', flashAttention: 'on',
            });
            try {
                const { prompt, stop } = chatPrompt(scratch, 'In one short sentence, what is the sun?');
                const out = await collect(scratch.generate(prompt, {
                    nPredict: 24, resetContext: true, temperature: 0, stop,
                }));
                assertReadableText(out, 'quantized KV generation');
            } finally {
                scratch.dispose();
            }
        }));
    });

    describe('reasoning budget', () => {
        it('force-closes the thinking block when the budget runs out', async () => {
            // Pre-arm via the prefill so counting starts at token 0 even on
            // non-thinking models; the forced end tag must then appear early.
            const out = await collect(gen('Puzzle: 2+2=? Work it out.', {
                nPredict: 64, temperature: 0,   // unseeded sampling sometimes ends at token 0
                reasoningBudget: 8,
                reasoningBudgetStartTag: '<think>',
                reasoningBudgetEndTags: ['</think>'],
                reasoningBudgetPrefill: '<think>',
            }));
            assert.ok(out.includes('</think>'),
                `forced </think> not found in: ${JSON.stringify(out)}`);
        });
    });

    describe('session state', () => {
        it('saveState/loadState round-trips the token record', async () => {
            const statePath = path.join(os.tmpdir(), `llama-node-test-state-${process.pid}.bin`);
            try {
                const prompt = 'The capital of France is';
                await collect(gen(prompt, { nPredict: 4, temperature: 0 }));
                const tokens = model.tokenize(prompt);
                await model.saveState(statePath, { tokens });
                assert.ok(fs.statSync(statePath).size > 0);

                // Clobber the KV, then restore.
                await collect(gen('Count to five:', { nPredict: 4 }));
                const restored = await model.loadState(statePath);
                assert.deepEqual(restored, tokens);
            } finally {
                fs.rmSync(statePath, { force: true });
            }
        });

        it('generate() continues from a restored state', async () => {
            const statePath = path.join(os.tmpdir(), `llama-node-test-state2-${process.pid}.bin`);
            try {
                const prompt = 'The capital of France is Paris.';
                await collect(gen(prompt, { nPredict: 1, temperature: 0 }));
                await model.saveState(statePath, { tokens: model.tokenize(prompt) });
                const live = await collect(model.generate(' The capital of Italy is',
                    { nPredict: 4, temperature: 0 }));

                await collect(gen('Something unrelated', { nPredict: 2 }));
                await model.loadState(statePath);
                const restored = await collect(model.generate(' The capital of Italy is',
                    { nPredict: 4, temperature: 0 }));
                assert.equal(restored, live);
            } finally {
                fs.rmSync(statePath, { force: true });
            }
        });

        it('loadState rejects a nonexistent file', async () => {
            await assert.rejects(model.loadState('/nonexistent/state.bin'),
                /llama_state_load_file failed/);
        });
    });

    describe('cancellation', () => {
        it('opts.signal aborts with AbortError and the model stays usable', async () => {
            const ac = new AbortController();
            const run = (async () => {
                for await (const _ of model.generate('Write a very long story.', {
                    nPredict: 512, resetContext: true, signal: ac.signal,
                })) {
                    ac.abort(); // cancel after the first token
                }
            })();
            await assert.rejects(run, (err) => err.name === 'AbortError');

            const out = await collect(gen('Hi', { nPredict: 4 }));
            assert.equal(typeof out, 'string');
        });

        it('signal.reason propagates per the AbortSignal contract', async () => {
            const ac = new AbortController();
            const myErr = new Error('custom cancel reason');
            const run = (async () => {
                for await (const _ of model.generate('Another long story.', {
                    nPredict: 512, resetContext: true, signal: ac.signal,
                })) {
                    ac.abort(myErr);
                }
            })();
            await assert.rejects(run, (err) => err === myErr);
        });

        it('model.abort() ends all in-flight generations without an error', async () => {
            // Documented contract: only opts.signal throws; global abort()
            // ends the streams silently (possibly truncated).
            const run = async () => {
                let n = 0;
                for await (const _ of model.generate('Tell me everything about cats.', {
                    nPredict: 512, resetContext: true,
                })) {
                    if (++n === 1) model.abort();
                }
                return n;
            };
            const produced = await run();
            assert.ok(produced >= 1);
        });

        it('concurrent generate() calls queue and both complete', async () => {
            const [a, b] = await Promise.all([
                collect(gen('Say alpha:', { nPredict: 4 })),
                collect(gen('Say bravo:', { nPredict: 4 })),
            ]);
            assert.equal(typeof a, 'string');
            assert.equal(typeof b, 'string');
        });
    });

    describe('embeddings', () => {
        it('embed() rejects when the model was not opened with embeddings: true', async () => {
            await assert.rejects(model.embed('hello'), /embeddings: true/);
        });

        it('embed() returns a Float32Array of n_embd length', () => exclusive(async () => {
            const embedModel = await LlamaModel.load(MODEL, { nCtx: 256, embeddings: true });
            try {
                const vec = await embedModel.embed('hello world');
                assert.ok(vec instanceof Float32Array);
                assert.equal(vec.length, embedModel.getModelInfo().embeddingSize);
                assert.ok(vec.some((x) => x !== 0), 'embedding is all zeros');
            } finally {
                embedModel.dispose();
            }
        }));

        it('a pooled embeddings model still generates, and embed() is unaffected', () => exclusive(async () => {
            // Upstream skips the LM head for pooled embedding contexts; the
            // wrapper turns embeddings off for the duration of generate().
            // ≤ 0.16 + this llama.cpp would hit GGML_ASSERT(logits != nullptr).
            const m = await LlamaModel.load(MODEL, { nCtx: 256, embeddings: true, poolingType: 'mean' });
            try {
                const before = await m.embed('hello world');
                const { prompt, stop } = chatPrompt(m, 'In one short sentence, what is the capital of France?');
                const out = await collect(m.generate(prompt,
                    { nPredict: 24, temperature: 0, stop }));
                assertReadableText(out, 'generate on pooled embeddings model');
                const after = await m.embed('hello world');
                assert.deepEqual(after, before);
            } finally {
                m.dispose();
            }
        }));
    });

    describe('LoRA', () => {
        it('rejects a nonexistent adapter path', () => exclusive(async () => {
            await assert.rejects(
                LlamaModel.load(MODEL, { nCtx: 256, loras: ['/nonexistent/adapter.gguf'] }),
                /Failed to load LoRA adapter/);
        }));

        const itLora = LORA ? it : it.skip;
        itLora('loads and generates with a real adapter (LLAMA_NODE_LORA_PATH)', () => exclusive(async () => {
            const loraModel = await LlamaModel.load(MODEL, {
                nCtx: 256, loras: [{ path: LORA, scale: 1.0 }],
            });
            try {
                const out = await collect(loraModel.generate('Hello', {
                    nPredict: 4, resetContext: true,
                }));
                assert.equal(typeof out, 'string');
            } finally {
                loraModel.dispose();
            }
        }));
    });

    describe('quantize()', () => {
        const out = path.join(os.tmpdir(), `llama-node-test-requant-${process.pid}.gguf`);
        after(() => fs.rmSync(out, { force: true }));

        it('dryRun resolves without writing the output', async () => {
            await quantize(MODEL, out, { ftype: 'Q4_0', allowRequantize: true, dryRun: true });
            assert.equal(fs.existsSync(out), false);
        });

        it('opts.signal stops a running conversion and removes the partial file', async () => {
            const ac = new AbortController();
            const run = quantize(MODEL, out, { ftype: 'Q4_0', allowRequantize: true, signal: ac.signal });
            // Abort once the output file exists, i.e. tensors are being written.
            const t0 = Date.now();
            while (!fs.existsSync(out) && Date.now() - t0 < 30_000) {
                await new Promise((r) => setTimeout(r, 10));
            }
            ac.abort();
            await assert.rejects(run, (err) => err.name === 'AbortError');
            assert.equal(fs.existsSync(out), false, 'partial output left behind');
        });
    });

    describe('inspect()', () => {
        it('reads GGUF metadata without loading weights', async () => {
            const result = await inspect(MODEL);
            assert.ok(result.version >= 2);
            assert.equal(typeof result.metadata['general.architecture'], 'string');
            assert.ok(Array.isArray(result.tensors) && result.tensors.length > 0);
            assert.equal(typeof result.tensors[0].type, 'string');
        });

    });

    describe('lifecycle', () => {
        it('pool loads, generates, and unload disposes', () => exclusive(async () => {
            const pool = new LlamaModelPool();
            pool.register('m', MODEL, { nCtx: 256 });
            const out = await collect(pool.generate('m', 'Hello', {
                nPredict: 4, resetContext: true,
            }));
            assert.equal(typeof out, 'string');
            const instance = pool.load('m');
            pool.unload('m');
            assert.throws(() => instance.tokenize('x'), /has been disposed/);
            pool.dispose();
        }));

        it('process.exit() with an undisposed model exits with the requested code', () => exclusive(async () => {
            // ≤ 0.16 on macOS: Metal's static destructors found the model's
            // buffers still allocated and aborted (status 134 / SIGABRT),
            // also in the middle of a generation.
            const script = `
                const { LlamaModel } = require(${JSON.stringify(path.resolve(__dirname, '..', 'js'))});
                (async () => {
                    const m = await LlamaModel.load(${JSON.stringify(MODEL)}, { nCtx: 256 });
                    let n = 0;
                    for await (const _ of m.generate('Write a long story.', { nPredict: 200 })) {
                        if (++n === 3) process.exit(7);
                    }
                    process.exit(7);
                })();`;
            const child = spawnSync(process.execPath, ['-e', script], { encoding: 'utf8' });
            assert.equal(child.signal, null, `child died on ${child.signal}: ${child.stderr.slice(-400)}`);
            assert.equal(child.status, 7);
        }));

        it('use-after-dispose throws a clear error', () => exclusive(async () => {
            const scratch = await LlamaModel.load(MODEL, { nCtx: 256 });
            scratch.dispose();
            scratch.dispose(); // idempotent
            assert.throws(() => scratch.tokenize('x'), /has been disposed/);
            assert.throws(() => scratch.getModelInfo(), /has been disposed/);
            assert.throws(() => scratch.memoryUsage(), /has been disposed/);
            await assert.rejects(collect(scratch.generate('x')), /has been disposed/);
        }));
    });
});
