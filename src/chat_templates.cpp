// Jinja-based chat template renderer with tool-call support + response parser.
//
// Wraps libcommon's common_chat_templates_apply() / common_chat_parse(), which:
//   - renders the model's built-in Jinja chat template with tools / json_schema
//   - auto-generates a GBNF grammar that constrains the model's tool-call /
//     json-schema output (eager, or lazy with triggers; plus stops and
//     preserved tokens) and tags the output with a parser "format" name
//   - parses model-side responses back into { content, reasoning, tool_calls }
//     with the PEG parser built for that render (see "Parser cache" below).
//
// Auto-fallback: some GGUFs store a legacy template *alias* (e.g. the literal
// string "mistral-v7-tekken") in tokenizer.chat_template instead of Jinja
// source. libcommon's Jinja renderer would treat that as a zero-interpolation
// template and return the alias verbatim — useless. We detect this case,
// fall back to llama_chat_apply_template() (the legacy C API which resolves
// aliases), and return the plain rendered prompt. If tools/jsonSchema were
// supplied we throw — the legacy path cannot honour them, and silent drops
// produced real bugs during development.

#include "llama_model.h"

#include "chat.h"
#include "common.h"
#include "peg-parser.h"

#include "json.h"  // libcommon's common_json (nlohmann is no longer exposed)

#include <exception>
#include <map>
#include <string>
#include <vector>


// ---------------------------------------------------------------------------
// Parser cache
// ---------------------------------------------------------------------------
//
// Upstream's chat refactor (#30210) removed common_peg_arena::save()/load(),
// so the parser can no longer round-trip the JS boundary as a serialized
// blob. Instead, the arena stays alive here and JS gets an opaque handle
// string ("llama-node-parser:<id>"). The JS contract is unchanged (opaque
// string in, opaque string out), but handles are only valid on the instance
// that produced them, while it is alive, for the last PARSER_CACHE_MAX
// applies. chat() uses apply → generate → parse on one instance, well within
// that. Only touched on the JS main thread — no locking needed.

static constexpr size_t PARSER_CACHE_MAX = 16;
static const char       PARSER_HANDLE_PREFIX[] = "llama-node-parser:";

struct ParserCache {
    // Insertion-ordered by id (monotonic counter), so begin() is the oldest.
    std::map<uint64_t, common_peg_arena> arenas;
    uint64_t next_id = 1;
};

void FreeParserCache(ParserCache * cache) {
    delete cache;
}

static std::string store_parser(ParserCache & cache, common_peg_arena && arena) {
    const uint64_t id = cache.next_id++;
    cache.arenas.emplace(id, std::move(arena));
    while (cache.arenas.size() > PARSER_CACHE_MAX) {
        cache.arenas.erase(cache.arenas.begin());
    }
    return std::string(PARSER_HANDLE_PREFIX) + std::to_string(id);
}

// Returns nullptr when the handle is unknown (evicted, or from another
// instance); sets malformed=true when the string is not a handle at all.
static const common_peg_arena * find_parser(
    const ParserCache * cache, const std::string & handle, bool & malformed)
{
    malformed = false;
    const size_t prefix_len = sizeof(PARSER_HANDLE_PREFIX) - 1;
    if (handle.compare(0, prefix_len, PARSER_HANDLE_PREFIX) != 0) {
        malformed = true;
        return nullptr;
    }
    uint64_t id = 0;
    try {
        id = std::stoull(handle.substr(prefix_len));
    } catch (const std::exception &) {
        malformed = true;
        return nullptr;
    }
    if (!cache) return nullptr;
    auto it = cache->arenas.find(id);
    return it == cache->arenas.end() ? nullptr : &it->second;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Convert libcommon's typed triggers into the (patterns[], tokens[]) pair
// accepted by llama_sampler_init_grammar_lazy_patterns().
// Uses common/common.h's regex_escape() for COMMON_GRAMMAR_TRIGGER_TYPE_WORD.
static void flatten_triggers(
    const std::vector<common_grammar_trigger> & triggers,
    std::vector<std::string>                  & out_patterns,
    std::vector<llama_token>                  & out_tokens)
{
    for (const auto & t : triggers) {
        switch (t.type) {
            case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                out_patterns.push_back(regex_escape(t.value));
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                out_patterns.push_back(t.value);
                break;
            case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                // PATTERN_FULL means the trigger pattern must match the entire
                // accumulated output, so we ensure both anchors are present.
                // Previous logic only added them when *both* were missing,
                // which produced single-anchored regexes (`^foo` or `foo$`)
                // for inputs that already had one anchor.
                std::string p;
                p.reserve(t.value.size() + 2);
                if (t.value.empty() || t.value.front() != '^') p.push_back('^');
                p.append(t.value);
                if (t.value.empty() || t.value.back() != '$')  p.push_back('$');
                out_patterns.push_back(std::move(p));
                break;
            }
            case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                out_tokens.push_back(t.token);
                break;
        }
    }
}

static common_chat_tool_choice parse_tool_choice(const std::string & s) {
    if (s == "required") return COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    if (s == "none")     return COMMON_CHAT_TOOL_CHOICE_NONE;
    return COMMON_CHAT_TOOL_CHOICE_AUTO;
}

// Heuristic: is this template string full Jinja, or just a legacy alias name
// (e.g. "mistral-v7-tekken")? Full Jinja always contains at least one `{%` or
// `{{`; aliases are short, alphanumeric with dashes.
static bool looks_like_jinja(const std::string & tmpl) {
    return tmpl.find("{%") != std::string::npos ||
           tmpl.find("{{") != std::string::npos;
}

// Render via llama_chat_apply_template() (the legacy C API that resolves
// named aliases). Used as a fallback when the embedded template is not Jinja.
static std::string render_legacy(
    llama_model *       model,
    const common_json & messages_json,
    bool                add_generation_prompt,
    std::string &       error_out)
{
    const char * tmpl = llama_model_chat_template(model, nullptr);

    std::vector<std::string> roles;
    std::vector<std::string> contents;
    std::vector<llama_chat_message> chat;
    roles.reserve(messages_json.size());
    contents.reserve(messages_json.size());
    chat.reserve(messages_json.size());

    // common_json has no iterators; index through the array.
    for (size_t i = 0; i < messages_json.size(); ++i) {
        const common_json & m = messages_json.at(i);
        if (!m.contains("role") || !m.contains("content")) {
            error_out = "legacy fallback: each message must have role + content (string)";
            return {};
        }
        const common_json & c = m.at("content");
        if (!c.is_string()) {
            error_out = "legacy fallback: content must be a plain string (legacy path has no tool/multipart support)";
            return {};
        }
        roles.push_back(m.at("role").get<std::string>());
        contents.push_back(c.get<std::string>());
    }
    for (size_t i = 0; i < roles.size(); ++i) {
        chat.push_back({ roles[i].c_str(), contents[i].c_str() });
    }

    int32_t len = llama_chat_apply_template(
        tmpl, chat.data(), chat.size(), add_generation_prompt, nullptr, 0);
    if (len < 0) {
        error_out = "llama_chat_apply_template: unsupported template";
        return {};
    }
    std::vector<char> buf((size_t)len + 1);
    llama_chat_apply_template(
        tmpl, chat.data(), chat.size(), add_generation_prompt, buf.data(), buf.size());
    return std::string(buf.data(), (size_t)len);
}

// Map a format name ("Content-only", "peg-native", …) back to the enum by
// walking the enum and comparing against common_chat_format_name(), so new
// upstream formats are picked up automatically.
static common_chat_format parse_format_name(const std::string & name) {
    for (int f = 0; f < COMMON_CHAT_FORMAT_COUNT; ++f) {
        if (name == common_chat_format_name((common_chat_format) f)) {
            return (common_chat_format) f;
        }
    }
    throw std::runtime_error("Unknown chat format name: " + name);
}

// ---------------------------------------------------------------------------
// applyChatTemplateJinja(messagesJson, toolsJson, opts)
// ---------------------------------------------------------------------------
//
//   info[0] : messages JSON string   (OAI-compat array)
//   info[1] : tools JSON string      (OAI-compat array; "[]" if none)
//   info[2] : options object
//
// Returns:
//   { prompt, format,
//     parser?,                          -- opaque handle to a cached PEG arena
//     generationPrompt?,
//     grammar?, grammarLazy?,
//     grammarTriggerPatterns?, grammarTriggerTokens?,
//     preservedTokens?, additionalStops?,
//     thinkingStartTag?, thinkingEndTags? }
//
// On alias-only templates, returns:
//   { prompt, format: "legacy" }
// and throws if tools/jsonSchema were supplied.
//
Napi::Value LlamaModel::ApplyChatTemplateJinja(const Napi::CallbackInfo & info) {
    Napi::Env env = info.Env();

    if (!model_) {
        Napi::Error::New(env, "LlamaModel has been disposed")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    if (info.Length() < 3 ||
        !info[0].IsString() ||
        !info[1].IsString() ||
        !info[2].IsObject())
    {
        Napi::TypeError::New(env,
            "applyChatTemplateJinja(messagesJson: string, toolsJson: string, opts: object)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    const std::string messages_str = info[0].As<Napi::String>().Utf8Value();
    const std::string tools_str    = info[1].As<Napi::String>().Utf8Value();
    Napi::Object      opts         = info[2].As<Napi::Object>();

    std::string template_override;
    if (opts.Has("chatTemplateOverride") && opts.Get("chatTemplateOverride").IsString()) {
        template_override = opts.Get("chatTemplateOverride").As<Napi::String>().Utf8Value();
    }

    const bool has_tools =
        !tools_str.empty() && tools_str != "[]" && tools_str != "null";
    const bool has_schema =
        opts.Has("jsonSchema") && opts.Get("jsonSchema").IsString() &&
        !opts.Get("jsonSchema").As<Napi::String>().Utf8Value().empty();

    // ---- Detect alias-only template → legacy fallback path ----
    if (template_override.empty()) {
        const char * embedded = llama_model_chat_template(model_, nullptr);
        if (!embedded || !looks_like_jinja(embedded)) {
            if (has_tools || has_schema) {
                Napi::Error::New(env,
                    "applyChatTemplateJinja: model's embedded template is a legacy "
                    "alias; tools / jsonSchema cannot be honoured on this path. "
                    "Provide `chatTemplateOverride` with full Jinja source, or "
                    "call applyChatTemplate() (legacy) without tools.")
                    .ThrowAsJavaScriptException();
                return env.Undefined();
            }

            bool add_gen_prompt = true;
            if (opts.Has("addGenerationPrompt") && opts.Get("addGenerationPrompt").IsBoolean()) {
                add_gen_prompt = opts.Get("addGenerationPrompt").As<Napi::Boolean>().Value();
            }

            common_json messages_json;
            try {
                messages_json = common_json::parse(messages_str);
            } catch (const std::exception & e) {
                Napi::Error::New(env, std::string("messages JSON parse failed: ") + e.what())
                    .ThrowAsJavaScriptException();
                return env.Undefined();
            }

            std::string err;
            std::string prompt = render_legacy(model_, messages_json, add_gen_prompt, err);
            if (!err.empty()) {
                Napi::Error::New(env, err).ThrowAsJavaScriptException();
                return env.Undefined();
            }

            Napi::Object result = Napi::Object::New(env);
            result.Set("prompt", Napi::String::New(env, prompt));
            result.Set("format", Napi::String::New(env, "legacy"));
            return result;
        }
    }

    // ---- Lazy-init the templates bundle (possibly with override) ----
    if (!chat_templates_) {
        auto tmpls = common_chat_templates_init(model_, template_override);
        if (!tmpls) {
            Napi::Error::New(env, "common_chat_templates_init failed")
                .ThrowAsJavaScriptException();
            return env.Undefined();
        }
        chat_templates_ = tmpls.release();  // freed in dtor/Dispose
    }

    common_chat_templates_inputs inputs;

    try {
        const common_json messages_json = common_json::parse(messages_str);
        inputs.messages = common_chat_msgs_parse_oaicompat(messages_json);

        if (has_tools) {
            const common_json tools_json = common_json::parse(tools_str);
            inputs.tools = common_chat_tools_parse_oaicompat(tools_json);
        }
    } catch (const std::exception & e) {
        Napi::Error::New(env,
            std::string("Failed to parse messages/tools JSON: ") + e.what())
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    // ---- Options ----
    inputs.use_jinja             = true;
    inputs.add_generation_prompt = true;
    inputs.parallel_tool_calls   = false;
    inputs.enable_thinking       = true;
    // Without this the generated parser leaves the thinking block inside
    // `content` and reasoningContent stays empty (the default is NONE).
    inputs.reasoning_format      = COMMON_REASONING_FORMAT_AUTO;
    inputs.tool_choice           = COMMON_CHAT_TOOL_CHOICE_AUTO;

    if (opts.Has("addGenerationPrompt") && opts.Get("addGenerationPrompt").IsBoolean()) {
        inputs.add_generation_prompt = opts.Get("addGenerationPrompt").As<Napi::Boolean>().Value();
    }
    if (opts.Has("parallelToolCalls") && opts.Get("parallelToolCalls").IsBoolean()) {
        inputs.parallel_tool_calls = opts.Get("parallelToolCalls").As<Napi::Boolean>().Value();
    }
    if (opts.Has("enableThinking") && opts.Get("enableThinking").IsBoolean()) {
        inputs.enable_thinking = opts.Get("enableThinking").As<Napi::Boolean>().Value();
    }
    if (opts.Has("toolChoice") && opts.Get("toolChoice").IsString()) {
        inputs.tool_choice = parse_tool_choice(
            opts.Get("toolChoice").As<Napi::String>().Utf8Value());
    }
    if (opts.Has("grammar") && opts.Get("grammar").IsString()) {
        inputs.grammar = opts.Get("grammar").As<Napi::String>().Utf8Value();
    }
    if (opts.Has("jsonSchema") && opts.Get("jsonSchema").IsString()) {
        inputs.json_schema = opts.Get("jsonSchema").As<Napi::String>().Utf8Value();
    }
    if (opts.Has("chatTemplateKwargs") && opts.Get("chatTemplateKwargs").IsObject()) {
        Napi::Object kw = opts.Get("chatTemplateKwargs").As<Napi::Object>();
        Napi::Array  keys = kw.GetPropertyNames();
        for (uint32_t i = 0; i < keys.Length(); ++i) {
            std::string k = keys.Get(i).As<Napi::String>().Utf8Value();
            Napi::Value v = kw.Get(k);
            if (v.IsString()) {
                inputs.chat_template_kwargs[k] = v.As<Napi::String>().Utf8Value();
            }
        }
    }

    // ---- Apply ----
    common_chat_params params;
    try {
        params = common_chat_templates_apply(chat_templates_, inputs);
    } catch (const std::exception & e) {
        Napi::Error::New(env,
            std::string("common_chat_templates_apply failed: ") + e.what())
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    // ---- Build return object ----
    Napi::Object result = Napi::Object::New(env);
    // params.prompt is a list of parts (template text vs. user input). The
    // joined string matches upstream's default (chat_input_special = true:
    // special tokens inside user content are parsed like template text).
    result.Set("prompt", Napi::String::New(env, params.prompt.str()));
    result.Set("format", Napi::String::New(env, common_chat_format_name(params.format)));
    if (!params.parser.empty()) {
        if (!parser_cache_) parser_cache_ = new ParserCache();
        result.Set("parser", Napi::String::New(env,
            store_parser(*parser_cache_, std::move(params.parser))));
    }
    if (!params.generation_prompt.empty()) {
        result.Set("generationPrompt", Napi::String::New(env, params.generation_prompt));
    }

    if (!params.grammar.empty()) {
        result.Set("grammar",     Napi::String::New(env, params.grammar));
        result.Set("grammarLazy", Napi::Boolean::New(env, params.grammar_lazy));

        if (!params.grammar_triggers.empty()) {
            std::vector<std::string> pats;
            std::vector<llama_token> toks;
            flatten_triggers(params.grammar_triggers, pats, toks);

            Napi::Array pats_arr = Napi::Array::New(env, pats.size());
            for (size_t i = 0; i < pats.size(); ++i) {
                pats_arr.Set((uint32_t)i, Napi::String::New(env, pats[i]));
            }
            Napi::Array toks_arr = Napi::Array::New(env, toks.size());
            for (size_t i = 0; i < toks.size(); ++i) {
                toks_arr.Set((uint32_t)i, Napi::Number::New(env, (double)toks[i]));
            }
            result.Set("grammarTriggerPatterns", pats_arr);
            result.Set("grammarTriggerTokens",  toks_arr);
        }
    }

    if (!params.preserved_tokens.empty()) {
        Napi::Array arr = Napi::Array::New(env, params.preserved_tokens.size());
        for (size_t i = 0; i < params.preserved_tokens.size(); ++i) {
            arr.Set((uint32_t)i, Napi::String::New(env, params.preserved_tokens[i]));
        }
        result.Set("preservedTokens", arr);
    }

    if (!params.additional_stops.empty()) {
        Napi::Array arr = Napi::Array::New(env, params.additional_stops.size());
        for (size_t i = 0; i < params.additional_stops.size(); ++i) {
            arr.Set((uint32_t)i, Napi::String::New(env, params.additional_stops[i]));
        }
        result.Set("additionalStops", arr);
    }

    // Thinking-block delimiters detected by the auto parser (e.g. "<think>" /
    // "</think>"). chat() forwards these into generate()'s reasoning-budget
    // options when `reasoningBudget` is set.
    if (!params.thinking_start_tag.empty()) {
        result.Set("thinkingStartTag", Napi::String::New(env, params.thinking_start_tag));
    }
    if (!params.thinking_end_tags.empty()) {
        Napi::Array arr = Napi::Array::New(env, params.thinking_end_tags.size());
        for (size_t i = 0; i < params.thinking_end_tags.size(); ++i) {
            arr.Set((uint32_t)i, Napi::String::New(env, params.thinking_end_tags[i]));
        }
        result.Set("thinkingEndTags", arr);
    }

    return result;
}

// ---------------------------------------------------------------------------
// parseChatResponse(text, { format, parser?, generationPrompt?, isPartial? })
// ---------------------------------------------------------------------------
//
// Resolves the opaque `parser` handle from applyChatTemplateJinja() and
// returns { content, reasoningContent, toolCalls: [{name, arguments, id}] }.
// Works for all formats emitted by libcommon; the legacy fallback path
// (format === "legacy") can't be parsed this way, so we return content-only.
//
Napi::Value LlamaModel::ParseChatResponse(const Napi::CallbackInfo & info) {
    Napi::Env env = info.Env();

    if (info.Length() < 2 || !info[0].IsString() || !info[1].IsObject()) {
        Napi::TypeError::New(env,
            "parseChatResponse(text: string, opts: { format, parser?, generationPrompt?, isPartial? })")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    const std::string text = info[0].As<Napi::String>().Utf8Value();
    Napi::Object      opts = info[1].As<Napi::Object>();

    if (!opts.Has("format") || !opts.Get("format").IsString()) {
        Napi::TypeError::New(env, "parseChatResponse: opts.format (string) is required")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    const std::string format_name = opts.Get("format").As<Napi::String>().Utf8Value();

    // Legacy-path outputs have no parser; return content as-is.
    if (format_name == "legacy") {
        Napi::Object msg = Napi::Object::New(env);
        msg.Set("content",          Napi::String::New(env, text));
        msg.Set("reasoningContent", Napi::String::New(env, ""));
        msg.Set("toolCalls",        Napi::Array::New(env, 0));
        return msg;
    }

    common_chat_parser_params pparams;
    try {
        pparams.format = parse_format_name(format_name);
    } catch (const std::exception & e) {
        Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
        return env.Undefined();
    }

    // Parsers are token-aware (upstream #29307): special tokens such as
    // Gemma's <|tool_call> are matched by id, so text-only input silently
    // misses them. Re-tokenize like common_chat_session does; the helper
    // falls back to text-only when pieces don't round-trip.
    auto to_input = [this](const std::string & s) {
        return vocab_ ? common_chat_input_tokenize(vocab_, s) : common_chat_input(s);
    };
    if (opts.Has("generationPrompt") && opts.Get("generationPrompt").IsString()) {
        pparams.generation_prompt =
            to_input(opts.Get("generationPrompt").As<Napi::String>().Utf8Value());
    }
    // `parseToolCalls` was dropped upstream in the chat refactor (#30210) —
    // tool calls are now always parsed when the format has them. The option
    // is accepted and ignored for backward compatibility.
    bool is_partial = false;
    if (opts.Has("isPartial") && opts.Get("isPartial").IsBoolean()) {
        is_partial = opts.Get("isPartial").As<Napi::Boolean>().Value();
    }

    // Resolve the opaque parser handle produced by applyChatTemplateJinja().
    // Empty string → libcommon falls back to a pure-content parser.
    if (opts.Has("parser") && opts.Get("parser").IsString()) {
        const std::string handle = opts.Get("parser").As<Napi::String>().Utf8Value();
        if (!handle.empty()) {
            bool malformed = false;
            const common_peg_arena * arena = find_parser(parser_cache_, handle, malformed);
            if (malformed) {
                Napi::Error::New(env,
                    "parseChatResponse: `parser` is not a handle from this "
                    "version's applyChatTemplateJinja(). Serialized parser "
                    "blobs from earlier versions are no longer supported — "
                    "re-run applyChatTemplateJinja().")
                    .ThrowAsJavaScriptException();
                return env.Undefined();
            }
            if (!arena) {
                Napi::Error::New(env,
                    "parseChatResponse: parser handle has expired or belongs "
                    "to another model instance — re-run applyChatTemplateJinja() "
                    "on this instance.")
                    .ThrowAsJavaScriptException();
                return env.Undefined();
            }
            pparams.parser = *arena;
        }
    }

    common_chat_msg msg;
    try {
        msg = common_chat_parse(to_input(text), is_partial, pparams);
    } catch (const std::exception & e) {
        Napi::Error::New(env, std::string("common_chat_parse failed: ") + e.what())
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }

    // ---- Build return object ----
    Napi::Object out = Napi::Object::New(env);
    out.Set("content",          Napi::String::New(env, msg.content));
    out.Set("reasoningContent", Napi::String::New(env, msg.reasoning_content));

    Napi::Array calls = Napi::Array::New(env, msg.tool_calls.size());
    for (size_t i = 0; i < msg.tool_calls.size(); ++i) {
        Napi::Object c = Napi::Object::New(env);
        c.Set("name",      Napi::String::New(env, msg.tool_calls[i].name));
        c.Set("arguments", Napi::String::New(env, msg.tool_calls[i].arguments));
        c.Set("id",        Napi::String::New(env, msg.tool_calls[i].id));
        calls.Set((uint32_t)i, c);
    }
    out.Set("toolCalls", calls);

    if (!msg.tool_name.empty())    out.Set("toolName",   Napi::String::New(env, msg.tool_name));
    if (!msg.tool_call_id.empty()) out.Set("toolCallId", Napi::String::New(env, msg.tool_call_id));

    return out;
}
