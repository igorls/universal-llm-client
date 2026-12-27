/**
 * Universal LLM Client v3 — OpenAI-Compatible Provider
 *
 * Implements BaseLLMClient for OpenAI-compatible APIs.
 * Works with: OpenAI, OpenRouter, LM Studio, LlamaCpp, vLLM, Groq, Together.
 */

import { BaseLLMClient, ASSUMED_CONTEXT_LENGTH } from '../client.js';
import { requestModel } from '../request-model.js';
import {
    resolveThinking,
    isOpenAIReasoningModel,
    supportsChatTemplateKwargs,
    isStrictOpenAICompatHost,
    qwenReasoningEffort,
    qwen4ReasoningEffort,
    museReasoningEffort,
    isOllamaEndpoint,
} from '../thinking.js';
import { httpRequest, httpStream, parseSSE, buildHeaders } from '../http.js';
import { createDecoder, StandardChatDecoder } from '../stream-decoder.js';
import {
    normalizeJsonSchema,
    getJsonSchemaFromConfig,
    type JSONSchema,
    type StructuredOutputOptions,
} from '../structured-output.js';
import type {
    LLMClientOptions,
    LLMChatMessage,
    LLMChatResponse,
    ChatOptions,
    ModelMetadata,
    OpenAIResponse,
    OpenAIModelInfo,
    LLMToolCall,
    LLMToolDefinition,
    TokenUsageInfo,
    ThinkingLevel,
} from '../interfaces.js';
import type { DecodedEvent, StreamDecoder } from '../stream-decoder.js';
import type { Auditor } from '../auditor.js';
import { shortenForOverflowRetry, type EmbeddingBatchRequest, type EmbeddingBatchResponse } from '../embeddings.js';
import { gemmaArgsToJson, isGemmaDiffusionModel, parseGemmaDiffusionOutput } from '../gemma-diffusion.js';
import { extractGemmaThoughtChannels, stripGemmaChannelMarkers } from '../gemma-channel.js';
import { StreamLoopGuard } from '../stream-guard.js';
import { LLMHttpError, LLMProviderError } from '../errors.js';
import {
    isPublicOpenAI,
    isPublishedOpenAIModel,
    publishedOpenAIModelInfo,
} from './openai-model-catalog.js';
import { ResponsesClient, parseModelVariant, type ResponsesAuth } from './openai-responses.js';
import {
    assertDecisionQuestions,
    DecisionContextLimitError,
    isDecisionContextLimit,
    parseDecisionResponse,
    type DecideOptions,
    type DecisionQuestions,
    type DecisionResult,
    type DecisionState,
} from '../decision.js';
import {
    decisionApiFor,
    openAIDecisionRequest,
    parseOpenAIDecisionResponse,
    systemOneDecisionRequest,
} from '../decision-protocols.js';

const VLLM_AUTO_TOOL_CHOICE_HINT =
    'vLLM rejected automatic tool choice. Retrying with text-level tool calling. To use native tool_calls, start vLLM with --enable-auto-tool-choice and --tool-call-parser <parser>.';

/**
 * Whether the OpenAI-compatible provider should omit `response_format` on the
 * wire (prompt-only structured output). Controlled by
 * {@link LLMClientOptions.omitResponseFormat} (default: send format when requested).
 *
 * Operators can set `omitResponseFormat: true` for engines that mishandle
 * structured-output headers. (A 2026-07-20 vLLM + Gemma-4 NVFP4 EngineCore
 * crash on `json_object` was fixed on the serving side; the option remains as
 * an escape hatch.)
 */
export function shouldOmitResponseFormatWire(options: {
    readonly omitResponseFormat?: boolean;
    readonly url?: string;
    readonly model?: string;
}): boolean {
    return options.omitResponseFormat === true;
}

function isCerebrasEndpoint(url: string | undefined): boolean {
    return (url ?? '').toLowerCase().includes('api.cerebras.ai');
}

function normalizeModelId(model: string): string {
    return model.toLowerCase();
}

/**
 * Guess a capability list from the model id. OpenAI-compatible endpoints
 * (vLLM, llama.cpp, gateways) rarely advertise modalities on `/v1/models`, and
 * a caller that sees no `vision` flag may strip images even when the served
 * weights are multimodal. Conservative: only families known to accept
 * OpenAI-style `image_url` parts get `vision`; `tools` is tagged for families
 * with documented function calling.
 *
 * @deprecated Name matching is the last resort. `getModelInfo()` prefers a
 * declared `capabilities` list and anything the endpoint reports, and marks
 * a result from this function `capabilitiesSource: 'inferred'`. No new names
 * will be added; declare `capabilities` in config for models it does not know.
 */
export function inferOpenAICompatCapabilities(model: string): string[] {
    const m = normalizeModelId(model);
    const caps = new Set<string>(['completion']);

    // Multimodal / vision-language families (OpenAI image_url or equivalent)
    const vision =
        /gemma-?4/.test(m) ||
        /gemma-?3(?!\s*embedding)/.test(m) || // Gemma 3 IT is multimodal; skip embeddinggemma
        /\bgpt-4o\b/.test(m) ||
        /\bgpt-4\.1\b/.test(m) ||
        /\bgpt-5\b/.test(m) ||
        /o[1-4](-|$)/.test(m) ||
        /claude-(3|4|sonnet|opus|haiku)/.test(m) ||
        /llava|bakllava|moondream|pixtral|molmo|internvl|minicpm-v|phi-4-multimodal|phi-3\.5-vision/.test(m) ||
        /qwen[-_.]?(2\.5-)?vl|qwen3-vl|qwen.*-vl|vl.*qwen/.test(m) ||
        // Qwen 3.5+ and Qwen 4 are natively multimodal without a -VL suffix
        // (proven live: qwen3.8 on vLLM and Qwen4-35B-A3B on NInfer answer
        // image_url; video needs the server's --limit-mm-per-prompt raised).
        // Original Qwen3 text models stay out.
        isQwen36PlusModelId(m) ||
        isQwen4ModelId(m) ||
        /llama-?4/.test(m) ||
        /mistral-small.*vision|mistral-medium/.test(m) ||
        /glm-4v|glm-ocr|step-1v|aria\b|idefics|paligemma/.test(m);
    if (vision) caps.add('vision');

    // Native / OpenAI tool calling (not exhaustive; safe over-tag for chat IT models)
    const tools =
        /gemma-?4/.test(m) ||
        /\bgpt-4|\bgpt-5|\bo[1-4]/.test(m) ||
        /claude|qwen|llama|mistral|glm|kimi|deepseek|command-r|minimax/.test(m);
    if (tools) caps.add('tools');

    return [...caps];
}

/**
 * `info` with name-inferred capabilities when it carries none. Marked
 * `inferred` when a name rule matched, `assumed` when only the protocol's
 * baseline (`completion`) is left.
 */
function withInferredCapabilities(model: string, info: ModelMetadata): ModelMetadata {
    if (info.capabilities?.length) return info;
    const capabilities = inferOpenAICompatCapabilities(model);
    const matched = capabilities.some(c => c !== 'completion');
    return { ...info, capabilities, capabilitiesSource: matched ? 'inferred' : 'assumed' };
}

/**
 * Choose which Chat Completions output-token cap field to send for an endpoint
 * and model.
 *
 * Decision order:
 * 1. **Endpoint protocol (`https://api.openai.com`, `api.cerebras.ai`)** →
 *    `'max_completion_tokens'`. OpenAI deprecated `max_tokens` across
 *    `/v1/chat/completions` in favor of `max_completion_tokens` (accepted by
 *    legacy `gpt-4o`/`gpt-4.1`, required by `o1`–`o4`, `gpt-5*`, `gpt-6*`, and
 *    future/unknown OpenAI models); Cerebras did the same. Deciding by endpoint
 *    protocol ensures models the client has never heard of on `api.openai.com`
 *    send `max_completion_tokens` without extending a model-name regex.
 * 2. **Other strict hosted OpenAI-compatible gateways** (`openrouter.ai`,
 *    `api.groq.com`, `api.deepseek.com`, …) → `'max_completion_tokens'` when
 *    the model is a known OpenAI reasoning model (`o*`, `gpt-5*`) or appears in
 *    the published OpenAI model catalog (`MODEL_CATALOG`), and `'max_tokens'`
 *    for third-party / unknown models so gateways that expect `max_tokens` keep
 *    working.
 * 3. **Self-hosted / custom OpenAI-compatible servers** (vLLM, llama.cpp,
 *    Ollama `/v1`, LM Studio, custom gateways) → `'max_tokens'` by default for
 *    broad server compatibility. An explicit `max_completion_tokens` in
 *    `parameters` / `defaultParameters` is always preserved verbatim.
 *
 * Intentionally decoupled from {@link isOpenAIReasoningModel}, which also
 * controls fixed-temperature stripping and `reasoning_effort` normalization —
 * non-reasoning models on `api.openai.com` (`gpt-4o`, unknown future chat
 * models) keep caller-supplied `temperature`. Published GPT-6 models do not
 * reach this path on the public API: they use the Responses API.
 */
export function openAIOutputTokenParam(
    url: string | undefined,
    model: string,
): 'max_completion_tokens' | 'max_tokens' {
    if (isPublicOpenAI(url) || isCerebrasEndpoint(url)) {
        return 'max_completion_tokens';
    }
    const baseModel = parseModelVariant(model).model;
    if (
        isStrictOpenAICompatHost(url)
        && (isOpenAIReasoningModel(baseModel) || isPublishedOpenAIModel(baseModel))
    ) {
        return 'max_completion_tokens';
    }
    return 'max_tokens';
}

function applyMaxTokensParam(
    params: Record<string, unknown>,
    maxTokens: number | undefined,
    url: string | undefined,
    model: string,
): void {
    if (openAIOutputTokenParam(url, model) === 'max_completion_tokens') {
        // Promote any legacy `max_tokens` carried in defaultParameters/parameters
        // and strip it so endpoints that reject `max_tokens` (HTTP 400
        // unsupported_parameter) only ever receive `max_completion_tokens`.
        if (params['max_tokens'] !== undefined && params['max_completion_tokens'] === undefined) {
            params['max_completion_tokens'] = params['max_tokens'];
        }
        delete params['max_tokens'];
        if (maxTokens !== undefined && params['max_completion_tokens'] === undefined) {
            params['max_completion_tokens'] = maxTokens;
        }
        return;
    }
    if (maxTokens !== undefined && params['max_tokens'] === undefined && params['max_completion_tokens'] === undefined) {
        params['max_tokens'] = maxTokens;
    }
}

/** Shared worker settings may come from an Ollama route; only their OpenAI equivalents belong on this wire. */
function normalizeServingParameters(params: Record<string, unknown>, options?: ChatOptions): number | undefined {
    const legacyOutputBound = params['num_predict'];
    delete params['num_predict'];
    delete params['num_ctx'];
    delete params['keep_alive'];

    const legacyFormat = params['format'];
    delete params['format'];
    if (params['response_format'] === undefined) {
        if (legacyFormat === 'json') {
            params['response_format'] = { type: 'json_object' };
        } else if (legacyFormat && typeof legacyFormat === 'object' && !Array.isArray(legacyFormat)) {
            params['response_format'] = {
                type: 'json_schema',
                json_schema: { name: 'response', schema: legacyFormat },
            };
        }
    }

    // Ollama's negative sentinels mean unbounded generation and have no finite
    // OpenAI equivalent. An explicit per-call bound takes priority over an alias.
    return options?.maxTokens ?? (
        typeof legacyOutputBound === 'number' && Number.isSafeInteger(legacyOutputBound) && legacyOutputBound > 0
            ? legacyOutputBound
            : undefined
    );
}

function cerebrasReasoningEffort(level: ThinkingLevel | undefined): 'low' | 'medium' | 'high' {
    if (level === 'high') return 'high';
    if (level === 'low' || level === 'minimal') return 'low';
    return 'medium';
}

function usesGemmaCerebrasReasoningDefault(model: string): boolean {
    return normalizeModelId(model) === 'gemma-4-31b';
}

/** True for Gemma family model ids (ollama `gemma4:…`, vLLM `gemma-4-…`, HF names). */
export function isGemmaModelId(model: string): boolean {
    return /gemma/i.test(model);
}

/** True for Qwen3 family ids (`qwen3:4b`, `qwen3.8-27b-nvfp4`, `Qwen/Qwen3-32B`). */
export function isQwen3ModelId(model: string): boolean {
    return /qwen[-_]?3/i.test(model);
}

/**
 * Qwen3.5 / 3.6 / 3.8 (and later 3.x) — thinking recipe is temp 1.0, not the
 * original Qwen3 0.6. Served ids look like `qwen3.8-27b-nvfp4`.
 */
export function isQwen36PlusModelId(model: string): boolean {
    return /qwen[-_]?3(?:[._-]?(?:[5-9]|1[0-9])|\.[5-9])/i.test(model);
}

/**
 * True for Qwen4 family ids (`Qwen4-35B-A3B`, `qwen4-27b-nvfp4`, `qwen4:35b`).
 * Qwen4 is natively multimodal and shares the Qwen3.8 sampling card, but its
 * thinking defaults ON at effort `high` and its efforts are low/high/xhigh
 * (no `medium`; the served template rejects it).
 */
export function isQwen4ModelId(model: string): boolean {
    return /qwen[-_]?4(?!\d)/i.test(model);
}

/** True for Muse Glimmer ids and their variants (`muse-glimmer`, `muse-glimmer:unbound`). */
export function isMuseGlimmerModelId(model: string): boolean {
    return /muse[-_]glimmer/i.test(model);
}

/**
 * True for the reserved request name `default`, which NInfer accepts for
 * whichever model the server loaded. The name says nothing about the model
 * family, so family rules must key off the id the server reports instead.
 */
export function isServedModelAlias(model: string | undefined): boolean {
    return model?.trim().toLowerCase() === 'default';
}

/** How long a failed served-model lookup is trusted before the next call asks again. */
const SERVED_MODEL_RETRY_MS = 30_000;

/**
 * Dual-mode Gemma request defaults for OpenAI-compatible servers (vLLM).
 *
 * Goals (live Canvas incident + Google/vLLM docs):
 * - **Reasoning OFF:** pin `enable_thinking:false` so the chat template never
 *   freestyles a thought channel (`thought`×N degeneration with tools/vision).
 * - **Reasoning ON:** pin `enable_thinking:true` so the real thought channel
 *   opens correctly; keep Google's sampling so CoT doesn't collapse to loops.
 * - **Both:** temp 1.0 / top_p 0.95 / top_k 64 (Google standardized config);
 *   mild `repetition_penalty` (stronger when off) to break pure token runs
 *   without crushing legitimate restatement in CoT.
 *
 * Never overwrites caller-supplied sampling or an explicit
 * `chat_template_kwargs.enable_thinking`. Skips Cerebras (uses
 * `reasoning_effort` instead; rejects unknown fields).
 */
export function applyGemmaDualModeRequestDefaults(input: {
    readonly model: string;
    readonly url?: string;
    readonly body: Record<string, unknown>;
    /** Resolved thinking intent; `undefined` = caller did not set → default OFF. */
    readonly thinking?: { readonly enabled: boolean; readonly level?: string };
}): void {
    if (!isGemmaModelId(input.model)) return;
    if (isCerebrasEndpoint(input.url)) return;

    const { body, thinking } = input;
    const thinkingOn = thinking?.enabled === true;

    // Google standardized sampling — same for thinking and non-thinking.
    if (body['temperature'] === undefined) body['temperature'] = 1.0;
    if (body['top_p'] === undefined) body['top_p'] = 0.95;
    if (body['top_k'] === undefined) body['top_k'] = 64;

    // Anti-runaway without killing CoT diversity.
    // OFF: slightly stronger (stops freestyle "thoughtthought…" spam).
    // ON: gentler so intermediate reasoning can restate premises.
    if (body['repetition_penalty'] === undefined && endpointAcceptsRepetitionPenalty(input.url)) {
        body['repetition_penalty'] = thinkingOn ? 1.05 : 1.1;
    }

    // Always pin enable_thinking on vLLM/self-hosted so the template is never
    // ambiguous. User-supplied kwargs win.
    if (supportsChatTemplateKwargs(input.url)) {
        const existing = (body['chat_template_kwargs'] as Record<string, unknown> | undefined) ?? {};
        if (existing['enable_thinking'] === undefined) {
            body['chat_template_kwargs'] = {
                ...existing,
                enable_thinking: thinkingOn,
            };
        }
    }
}

/**
 * Dual-mode Qwen3 request defaults for OpenAI-compatible servers (vLLM).
 *
 * Official cards (Qwen3 / 3.6 / 3.8):
 * - **Instruct / thinking OFF:** temperature 0.7, top_p 0.8, top_k 20,
 *   presence_penalty 1.5 (stops the endless restatement loops).
 * - **Thinking ON (3.6+ / 3.8):** temperature 1.0, top_p 0.95, top_k 20,
 *   presence_penalty 0.
 * - **Thinking ON (original Qwen3):** temperature 0.6, top_p 0.95, top_k 20.
 *
 * The card's `presence_penalty` covers restatement WITHIN one completion. It
 * cannot reach restatement ACROSS turns: presence/frequency penalties only
 * score tokens already emitted in the current completion, while the text being
 * copied lives in the prompt. In a long chat thread whose newest user turn adds
 * no new content (an emoji, a bare "ok"), the model's own previous reply is
 * then the highest-probability continuation — and the card's narrow
 * top_p 0.8 / top_k 20 sharpens that into a byte-identical repeat. Measured on
 * one such turn, N=30: 9/30 byte-identical and 14/30 near-identical under card
 * sampling alone; 0/30 and 3/30 with `repetition_penalty` 1.1 added.
 * `repetition_penalty` is the one vLLM penalty that also scores PROMPT tokens,
 * so it is the only knob that reaches this failure — the same reason
 * {@link applyGemmaDualModeRequestDefaults} already carries it. It likewise
 * stops the model echoing prefixes it saw on history lines, which is the same
 * copy-from-prompt mechanism.
 *
 * Always pin `enable_thinking` on vLLM — Qwen3.8 thinking checkpoints default
 * the thought channel ON, which leaks CoT on visitor surfaces.
 *
 * Never overwrites caller-supplied sampling or an explicit
 * `chat_template_kwargs.enable_thinking`. Skips Cerebras.
 */
export function applyQwenRequestDefaults(input: {
    readonly model: string;
    readonly url?: string;
    readonly body: Record<string, unknown>;
    readonly thinking?: { readonly enabled: boolean; readonly level?: string };
}): void {
    const qwen4 = isQwen4ModelId(input.model);
    if (!qwen4 && !isQwen3ModelId(input.model)) return;
    if (isCerebrasEndpoint(input.url)) return;

    const { body, thinking } = input;
    const thinkingOn = thinking?.enabled === true;
    // Qwen4 follows the 3.6+ card (same sampling, preserve_thinking, effort knob).
    const plus = qwen4 || isQwen36PlusModelId(input.model);
    const effort = qwen4 ? qwen4ReasoningEffort : qwenReasoningEffort;

    if (thinkingOn) {
        if (body['temperature'] === undefined) body['temperature'] = plus ? 1.0 : 0.6;
        if (body['top_p'] === undefined) body['top_p'] = 0.95;
        if (body['top_k'] === undefined) body['top_k'] = 20;
        if (plus && body['presence_penalty'] === undefined) body['presence_penalty'] = 0;
    } else {
        if (body['temperature'] === undefined) body['temperature'] = 0.7;
        if (body['top_p'] === undefined) body['top_p'] = 0.8;
        if (body['top_k'] === undefined) body['top_k'] = 20;
        if (body['presence_penalty'] === undefined) body['presence_penalty'] = 1.5;
    }

    // Cross-turn anti-copy (see the note above). Gentler with thinking ON so
    // intermediate reasoning can still restate premises.
    if (body['repetition_penalty'] === undefined && endpointAcceptsRepetitionPenalty(input.url)) {
        body['repetition_penalty'] = thinkingOn ? 1.05 : 1.1;
    }

    if (supportsChatTemplateKwargs(input.url)) {
        const existing = (body['chat_template_kwargs'] as Record<string, unknown> | undefined) ?? {};
        const kwargs: Record<string, unknown> = { ...existing };
        if (kwargs['enable_thinking'] === undefined) {
            kwargs['enable_thinking'] = thinkingOn;
        }
        if (plus && thinkingOn && kwargs['preserve_thinking'] === undefined) {
            kwargs['preserve_thinking'] = true;
        }
        // Qwen3.8/4 effort is a separate template knob. Official values are
        // low/medium/xhigh (3.8) and low/high/xhigh (4); omit when thinking
        // is off on vLLM (rejects `none`; NInfer rejects `off` beside
        // enable_thinking).
        // Ollama /v1 is the opposite: `none` is the off switch.
        if (plus && kwargs['reasoning_effort'] === undefined) {
            if (thinkingOn) {
                kwargs['reasoning_effort'] = effort(thinking?.level);
            } else if (isOllamaEndpoint(input.url)) {
                kwargs['reasoning_effort'] = 'none';
            }
        }
        body['chat_template_kwargs'] = kwargs;
    }

    if (plus && body['reasoning_effort'] === undefined) {
        if (thinkingOn) {
            body['reasoning_effort'] = effort(thinking?.level);
        } else if (isOllamaEndpoint(input.url)) {
            body['reasoning_effort'] = 'none';
        }
    }
}

/**
 * Reasoning effort for Muse Glimmer on self-hosted OpenAI-compatible servers.
 *
 * Its chat template reasons at `xhigh` when no effort is named, so without this
 * a `thinking: 'low'` turn ran at the slowest setting. Only an explicit level is
 * sent; `thinking: true` keeps the model's default. As with Qwen, the effort goes
 * out at the top level (NInfer) and in `chat_template_kwargs` (servers that pass
 * those straight to the template); the nested copy is dropped for servers known
 * to refuse it. Never overrides an effort or `enable_thinking: false` set by the
 * caller. Skips strict hosted gateways.
 */
export function applyMuseRequestDefaults(input: {
    readonly model: string;
    readonly url?: string;
    readonly body: Record<string, unknown>;
    readonly thinking?: { readonly enabled: boolean; readonly level?: string };
}): void {
    const { body, thinking, url } = input;
    if (!thinking?.enabled || !isMuseGlimmerModelId(input.model) || !supportsChatTemplateKwargs(url)) return;

    const kwargs = body['chat_template_kwargs'] as Record<string, unknown> | undefined;
    if (body['reasoning_effort'] !== undefined || kwargs?.['reasoning_effort'] !== undefined) return;
    if (kwargs?.['enable_thinking'] === false) return;

    const level = museReasoningEffort(thinking.level);
    if (!level) return;
    // `xhigh` is not among the efforts Ollama documents.
    const effort = level === 'xhigh' && isOllamaEndpoint(url) ? 'high' : level;
    body['reasoning_effort'] = effort;
    body['chat_template_kwargs'] = { ...kwargs, reasoning_effort: effort };
}

function normalizeMessagesForOpenAICompat(messages: LLMChatMessage[]): LLMChatMessage[] {
    let sawNonSystem = false;

    return messages.map(message => {
        if (message.role !== 'system') {
            sawNonSystem = true;
            return toOpenAICompatMessage(message, message.content);
        }

        if (!sawNonSystem) {
            return toOpenAICompatMessage(message, message.content);
        }

        return toOpenAICompatMessage({
            role: 'user',
            content: `[SYSTEM MESSAGE]\n${stringifyMessageContent(message.content)}`,
        });
    });
}

/** True when a tool-call arguments payload is a JSON object/array literal. */
function isValidToolArgumentsJson(args: unknown): boolean {
    if (typeof args !== 'string') return false;
    try {
        JSON.parse(args);
        return true;
    } catch {
        return false;
    }
}

/**
 * Outbound history frames must NEVER carry non-JSON tool-call arguments:
 * vLLM's serving layer json.loads-validates every assistant tool_calls
 * frame in the request and 400s the whole turn ("Unterminated string
 * starting at: line 1 column N") when one is malformed — observed live
 * after a max_tokens-truncated call left partial arguments in history.
 * The frame is informational (the paired tool result tells the story), so
 * a stub preserves the exchange without poisoning the request.
 */
function sanitizeOutboundToolCalls(
    toolCalls: LLMChatMessage['tool_calls'],
): LLMChatMessage['tool_calls'] {
    if (!toolCalls?.length) return toolCalls;
    if (toolCalls.every(tc => isValidToolArgumentsJson(tc.function.arguments))) return toolCalls;
    return toolCalls.map(tc =>
        isValidToolArgumentsJson(tc.function.arguments)
            ? tc
            : {
                ...tc,
                function: {
                    ...tc.function,
                    arguments: JSON.stringify({ _invalid: 'arguments were truncated/malformed and stubbed' }),
                },
            },
    );
}

/**
 * Wire shape for OpenAI-compat multimodal parts. Our internal audio type is
 * `type: "audio"` + `{ data, mimeType }`; OpenAI / vLLM expect either
 * `audio_url` (data URL — used by vLLM Gemma audio) or `input_audio`.
 * Convert at the boundary so Google/Anthropic keep the internal shape.
 */
type OpenAIWireContentPart =
    | { type: 'text'; text: string }
    | { type: 'image_url'; image_url: { url: string; detail?: 'auto' | 'low' | 'high' } }
    | { type: 'audio_url'; audio_url: { url: string } };

/**
 * Map internal {@link LLMContentPart}s to OpenAI-compat wire parts.
 * Internal `type: "audio"` → `audio_url` with a `data:{mime};base64,…` URL
 * (the format proven against vLLM Gemma multimodal; see audio-lab).
 */
export function toOpenAIWireContent(
    content: LLMChatMessage['content'],
): string | OpenAIWireContentPart[] {
    if (typeof content === 'string' || content == null) {
        return content ?? '';
    }
    return content.map((part): OpenAIWireContentPart => {
        if (part.type === 'text') {
            return { type: 'text', text: part.text };
        }
        if (part.type === 'image_url') {
            return { type: 'image_url', image_url: part.image_url };
        }
        // Internal audio → audio_url data URI for vLLM / OpenAI-compat servers.
        const mime = (part.audio.mimeType || 'audio/ogg').split(';')[0]!.trim() || 'audio/ogg';
        const data = part.audio.data;
        const url = data.startsWith('data:')
            ? data
            : `data:${mime};base64,${data}`;
        return { type: 'audio_url', audio_url: { url } };
    });
}

function toOpenAICompatMessage(
    message: LLMChatMessage,
    content: LLMChatMessage['content'] = message.content,
): LLMChatMessage {
    // Cast: wire content may include `audio_url` parts not in the internal
    // LLMContentPart union (internal keeps `type: "audio"` for Google/etc.).
    const normalized: LLMChatMessage = {
        role: message.role,
        content: toOpenAIWireContent(content ?? '') as LLMChatMessage['content'],
    };

    if (message.role === 'assistant' && message.tool_calls) {
        normalized.tool_calls = sanitizeOutboundToolCalls(message.tool_calls);
    }
    if (message.role === 'tool' && message.tool_call_id) {
        normalized.tool_call_id = message.tool_call_id;
    }

    return normalized;
}

function stringifyMessageContent(content: LLMChatMessage['content']): string {
    if (typeof content === 'string') return content;
    return content
        .map(part => {
            if (part.type === 'text') return part.text;
            if (part.type === 'image_url') return `[Image: ${part.image_url.url}]`;
            if (part.type === 'audio') return `[Audio: ${part.audio.mimeType}]`;
            return '';
        })
        .filter(Boolean)
        .join('\n');
}

function hasToolDefinitions(body: Record<string, unknown>): boolean {
    const tools = body['tools'];
    return Array.isArray(tools) && tools.length > 0;
}

/**
 * `chat_template_kwargs` options an endpoint has rejected, keyed by origin.
 *
 * vLLM consumes `chat_template_kwargs.reasoning_effort`; ninfer answers it with
 * HTTP 400 `chat_template_option_not_supported` and honours the TOP-LEVEL
 * `reasoning_effort` instead. The two are indistinguishable by URL — both are a
 * bare host:port — so unlike the strict-host cases this capability cannot be
 * guessed from a hostname list. It is learned once per endpoint and remembered.
 *
 * Dropping the nested copy is never load-bearing: the top-level field is always
 * set alongside it.
 */
const UNSUPPORTED_TEMPLATE_OPTIONS = new Map<string, Set<string>>();

/**
 * Server identity per endpoint, from the `owned_by` field of the `/v1/models`
 * card. That probe already happens (context-window resolution) and is awaited
 * before the first body is sent, so this costs nothing and is known in time to
 * shape the FIRST request — no failed turn required to discover it.
 */
const ENDPOINT_SERVER = new Map<string, string>();

/** `chat_template_kwargs` options a given server is known to reject outright. */
const SERVER_TEMPLATE_OPTION_BLOCKLIST: Readonly<Record<string, readonly string[]>> = {
    // Honours the TOP-LEVEL `reasoning_effort` and 400s on the nested copy.
    ninfer: ['reasoning_effort'],
};

/**
 * Servers that reject a non-neutral `repetition_penalty` with HTTP 400 (ninfer
 * has no sampler transform for it and accepts only 1). The family defaults
 * below add one when the caller did not, so on these servers every such
 * request failed and a failover chain silently moved the load elsewhere.
 */
const SERVERS_WITHOUT_REPETITION_PENALTY: ReadonlySet<string> = new Set(['ninfer']);

/** Endpoints that answered a `repetition_penalty` with a 400, learned once and remembered. */
const ENDPOINTS_WITHOUT_REPETITION_PENALTY = new Set<string>();

/** Times an embedding batch refused as too long is cut and sent again. */
const EMBEDDING_OVERFLOW_RETRIES = 3;

/** The field a server rejected, when it provides a structured error. */
function refusedEmbeddingParam(error: LLMHttpError): string | undefined {
    try {
        const parsed = JSON.parse(error.body) as { param?: unknown; error?: { param?: unknown } };
        const param = parsed?.error?.param ?? parsed?.param;
        return typeof param === 'string' && param.length > 0 ? param : undefined;
    } catch {
        return undefined;
    }
}

const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

/** The OpenAI base64 wire representation is a packed array of little-endian IEEE-754 float32 values. */
function decodeEmbedding(encoded: string): Float32Array {
    // `Uint8Array.fromBase64` is newer than the TypeScript library this package
    // builds against, so it is read through a local type.
    const native = (Uint8Array as unknown as { fromBase64?: (encoded: string) => Uint8Array }).fromBase64;
    const bytes = typeof native === 'function'
        ? native.call(Uint8Array, encoded)
        : Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    if (bytes.length === 0 || bytes.length % 4 !== 0) throw new Error('Invalid base64 embedding byte length');
    const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    if (!LITTLE_ENDIAN) {
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let i = 0; i < values.length; i++) values[i] = view.getFloat32(i * 4, true);
    }
    if (!values.every(Number.isFinite)) throw new Error('Non-finite value in base64 embedding');
    return values;
}

/**
 * False when the endpoint identified itself as, or already proved to be, a
 * server that rejects `repetition_penalty`.
 */
function endpointAcceptsRepetitionPenalty(url: string | undefined): boolean {
    if (!url) return true;
    const key = templateOptionEndpointKey(url);
    if (ENDPOINTS_WITHOUT_REPETITION_PENALTY.has(key)) return false;
    const server = ENDPOINT_SERVER.get(key);
    return !(server && SERVERS_WITHOUT_REPETITION_PENALTY.has(server));
}

/** True when `value` is a server's 400 refusing `repetition_penalty`. */
function isRepetitionPenaltyRejection(value: unknown): boolean {
    const text = value instanceof Error ? value.message : typeof value === 'string' ? value : JSON.stringify(value ?? '');
    return /repetition_penalty_not_supported|"param"\s*:\s*"repetition_penalty"/.test(text);
}

/** `body` without `repetition_penalty` when this endpoint cannot take one; the same object otherwise. */
function withoutRejectedSampling(url: string, body: Record<string, unknown>): Record<string, unknown> {
    if (body['repetition_penalty'] === undefined || endpointAcceptsRepetitionPenalty(url)) return body;
    const { repetition_penalty: _dropped, ...rest } = body;
    return rest;
}

function noteEndpointServer(url: string, ownedBy: string): void {
    const server = ownedBy.trim().toLowerCase();
    if (server) ENDPOINT_SERVER.set(templateOptionEndpointKey(url), server);
}

/** Options to omit for this endpoint: known-server rules plus anything learned. */
function blockedTemplateOptions(url: string): ReadonlySet<string> {
    const key = templateOptionEndpointKey(url);
    const learned = UNSUPPORTED_TEMPLATE_OPTIONS.get(key);
    const server = ENDPOINT_SERVER.get(key);
    const byServer = server ? SERVER_TEMPLATE_OPTION_BLOCKLIST[server] : undefined;
    if (!learned?.size && !byServer?.length) return EMPTY_OPTION_SET;
    return new Set<string>([...(byServer ?? []), ...(learned ?? [])]);
}

const EMPTY_OPTION_SET: ReadonlySet<string> = new Set<string>();

function templateOptionEndpointKey(url: string): string {
    try {
        const parsed = new URL(url);
        return `${parsed.protocol}//${parsed.host}`;
    } catch {
        return url;
    }
}

/**
 * The offending option name when `value` is a chat-template-option 400, else
 * null. Falls back to `reasoning_effort` when the server flags the param
 * without naming the key.
 */
function unsupportedChatTemplateOption(value: unknown): string | null {
    const text = value instanceof Error
        ? value.message
        : typeof value === 'string'
            ? value
            : JSON.stringify(value ?? '');
    if (!text.includes('chat_template_option_not_supported')) return null;
    const named = /chat_template_kwargs\.([A-Za-z0-9_]+)/.exec(text);
    return named?.[1] ?? 'reasoning_effort';
}

function noteUnsupportedTemplateOption(url: string, option: string): void {
    const key = templateOptionEndpointKey(url);
    const known = UNSUPPORTED_TEMPLATE_OPTIONS.get(key) ?? new Set<string>();
    known.add(option);
    UNSUPPORTED_TEMPLATE_OPTIONS.set(key, known);
}

/** Body without the `chat_template_kwargs` options this endpoint has rejected. */
function withoutUnsupportedTemplateOptions(
    url: string,
    body: Record<string, unknown>,
): Record<string, unknown> {
    const known = blockedTemplateOptions(url);
    if (!known.size) return body;
    const kwargs = body['chat_template_kwargs'] as Record<string, unknown> | undefined;
    if (!kwargs) return body;
    const kept: Record<string, unknown> = {};
    for (const [name, value] of Object.entries(kwargs)) {
        if (!known.has(name)) kept[name] = value;
    }
    if (Object.keys(kept).length === Object.keys(kwargs).length) return body;
    const next = { ...body };
    if (Object.keys(kept).length > 0) next['chat_template_kwargs'] = kept;
    else delete next['chat_template_kwargs'];
    return next;
}

function isVllmAutoToolChoiceError(value: unknown): boolean {
    const text = value instanceof Error
        ? value.message
        : typeof value === 'string'
            ? value
            : JSON.stringify(value ?? '');
    const normalized = text.toLowerCase();
    return (
        normalized.includes('auto')
        && normalized.includes('tool choice requires --enable-auto-tool-choice')
        && normalized.includes('--tool-call-parser')
    );
}

async function requestWithVllmToolFallback<T>(
    url: string,
    request: {
        readonly headers: Record<string, string>;
        readonly body: Record<string, unknown>;
        readonly timeout: number;
    },
    tools: LLMToolDefinition[] | undefined,
    onFallback: () => void,
): Promise<import('../http.js').HttpResponse<T>> {
    // Options this endpoint already rejected are dropped before we spend a
    // request on them, so the 400 below is paid once per endpoint, not per turn.
    const body = withoutRejectedSampling(url, withoutUnsupportedTemplateOptions(url, request.body));
    try {
        return await httpRequest<T>(url, {
            method: 'POST',
            headers: request.headers,
            body,
            timeout: request.timeout,
        });
    } catch (error) {
        const rejectedOption = unsupportedChatTemplateOption(error);
        if (rejectedOption) {
            noteUnsupportedTemplateOption(url, rejectedOption);
            return httpRequest<T>(url, {
                method: 'POST',
                headers: request.headers,
                body: withoutUnsupportedTemplateOptions(url, body),
                timeout: request.timeout,
            });
        }
        if (body['repetition_penalty'] !== undefined && isRepetitionPenaltyRejection(error)) {
            ENDPOINTS_WITHOUT_REPETITION_PENALTY.add(templateOptionEndpointKey(url));
            return httpRequest<T>(url, {
                method: 'POST',
                headers: request.headers,
                body: withoutRejectedSampling(url, body),
                timeout: request.timeout,
            });
        }
        if (
            tools?.length
            && hasToolDefinitions(body)
            && isVllmAutoToolChoiceError(error)
        ) {
            onFallback();
            return httpRequest<T>(url, {
                method: 'POST',
                headers: request.headers,
                body: withoutNativeTools(body, tools),
                timeout: request.timeout,
            });
        }
        throw error;
    }
}

function parseJsonObject(text: string): Record<string, unknown> | null {
    try {
        const parsed = JSON.parse(text) as unknown;
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
            return parsed as Record<string, unknown>;
        }
    } catch {
        /* not JSON */
    }
    return null;
}

function normalizeLooseArguments(rawArgs: string): string | null {
    const trimmed = rawArgs.trim();
    if (!trimmed) return '{}';
    const jsonArgs = parseJsonObject(trimmed);
    if (jsonArgs) return JSON.stringify(jsonArgs);

    const unwrapped = trimmed.startsWith('{') && trimmed.endsWith('}') ? trimmed.slice(1, -1).trim() : trimmed;
    try {
        return gemmaArgsToJson(unwrapped);
    } catch {
        return null;
    }
}

/**
 * Strip trailing junk a server-side tool parser may leave on a tool NAME
 * (`"sessions("` → `"sessions"`). Only a trailing run of opener/whitespace
 * characters is removed — anything else passes through unchanged so
 * downstream "unknown tool" reporting still sees the evidence.
 */
export function sanitizeToolCallName(raw: string): string {
    return raw.trim().replace(/[({\s]+$/u, '');
}

/**
 * Best-effort recovery for a non-JSON tool-argument string: tolerate a
 * trailing `)` run left by a sliced `name({...})` form, then parse strict
 * JSON, then gemma pseudo-JSON — but ONLY for balanced non-strict brace
 * bodies. A truncated strict-JSON string (`{"key": "va`) must return null
 * untouched: the malformed-arguments stub machinery owns that case, and
 * lenient pseudo-JSON parsing would silently mangle it instead.
 */
export function recoverLooseToolArguments(rawArgs: string): string | null {
    const trimmed = rawArgs.trim();
    if (!trimmed) return '{}';

    const stripped = trimmed.replace(/[)\s]+$/u, '');
    const candidates = stripped !== trimmed && stripped.endsWith('}') ? [stripped, trimmed] : [trimmed];
    for (const candidate of candidates) {
        const obj = parseJsonObject(candidate);
        if (obj) return JSON.stringify(obj);
    }

    const loose = stripped.endsWith('}') ? stripped : trimmed;
    if (loose.startsWith('{') && loose.endsWith('}') && !loose.startsWith('{"')) {
        try {
            return gemmaArgsToJson(loose.slice(1, -1).trim());
        } catch {
            return null;
        }
    }
    return null;
}

function parseTextToolCallBody(content: string): Array<{ name: string; arguments: string }> {
    const body = content.trim();
    if (!body) return [];

    try {
        const parsed = JSON.parse(body) as unknown;
        const rawCalls = Array.isArray(parsed) ? parsed : [parsed];
        const calls: Array<{ name: string; arguments: string }> = [];
        for (const rawCall of rawCalls) {
            if (!rawCall || typeof rawCall !== 'object') continue;
            const record = rawCall as Record<string, unknown>;
            const name = record['name'];
            if (typeof name !== 'string' || !name) continue;
            const args = record['arguments'] ?? record['parameters'] ?? record['args'] ?? {};
            calls.push({
                name,
                arguments: typeof args === 'string' ? JSON.stringify(parseJsonObject(args) ?? {}) : JSON.stringify(args ?? {}),
            });
        }
        if (calls.length > 0) return calls;
    } catch {
        /* not structured JSON */
    }

    const bareGemmaCallMatch = /^call:([@A-Za-z_][@A-Za-z0-9_.:-]*)\s*[\({]([\s\S]*)[\)}]\s*$/u.exec(body);
    if (bareGemmaCallMatch) {
        const rawArgs = bareGemmaCallMatch[2]!.trim();
        const argumentsJson = normalizeLooseArguments(rawArgs);
        if (argumentsJson) return [{ name: bareGemmaCallMatch[1]!, arguments: argumentsJson }];
    }

    const functionCallMatch = /^([@A-Za-z_][@A-Za-z0-9_.:-]*)\s*\(([\s\S]*)\)\s*$/u.exec(body);
    if (functionCallMatch) {
        const rawArgs = functionCallMatch[2]!.trim();
        const argumentsJson = normalizeLooseArguments(rawArgs);
        if (argumentsJson) return [{ name: functionCallMatch[1]!, arguments: argumentsJson }];
    }

    const calls: Array<{ name: string; arguments: string }> = [];
    const funcPattern = /<function=([@A-Za-z_][@A-Za-z0-9_.:-]*)>([\s\S]*?)<\/function>/g;
    let fMatch: RegExpExecArray | null;
    while ((fMatch = funcPattern.exec(body)) !== null) {
        const args: Record<string, string> = {};
        const paramPattern = /<parameter=([A-Za-z_][A-Za-z0-9_-]*)>([\s\S]*?)<\/parameter>/g;
        let pMatch: RegExpExecArray | null;
        while ((pMatch = paramPattern.exec(fMatch[2] ?? '')) !== null) {
            args[pMatch[1]!] = pMatch[2]!.trim();
        }
        calls.push({ name: fMatch[1]!, arguments: JSON.stringify(args) });
    }
    return calls;
}

function findBareGemmaCallSegments(content: string): string[] {
    const segments: string[] = [];
    const startPattern = /call:[@A-Za-z_][@A-Za-z0-9_.:-]*\s*[\({]/gu;
    let match: RegExpExecArray | null;

    while ((match = startPattern.exec(content)) !== null) {
        const start = match.index;
        const opener = content[match.index + match[0].length - 1]!;
        const openIdx = match.index + match[0].length - 1;
        const primaryClose = opener === '(' ? ')' : '}';
        const toleratedClose = opener === '(' ? '}' : undefined;

        let depth = 0;
        let quote: string | null = null;
        let escaped = false;
        for (let i = openIdx; i < content.length; i++) {
            const ch = content[i]!;
            if (quote) {
                if (escaped) {
                    escaped = false;
                } else if (ch === '\\') {
                    escaped = true;
                } else if (ch === quote) {
                    quote = null;
                }
                continue;
            }

            if (ch === '"' || ch === "'") {
                quote = ch;
            } else if (ch === opener) {
                depth++;
            } else if (ch === primaryClose) {
                depth--;
                if (depth === 0) {
                    segments.push(content.slice(start, i + 1));
                    startPattern.lastIndex = i + 1;
                    break;
                }
            } else if (depth === 1 && toleratedClose !== undefined && ch === toleratedClose) {
                const rawArgs = content.slice(openIdx + 1, i).trim();
                if (rawArgs.startsWith('{')) continue;
                if (!normalizeLooseArguments(rawArgs)) continue;
                segments.push(content.slice(start, i + 1));
                startPattern.lastIndex = i + 1;
                break;
            }
        }
    }

    return segments;
}

function recoverToolCallsFromText(
    content: string,
    knownToolNames: Set<string>,
    generateId: () => string,
): { calls: LLMToolCall[]; cleanContent: string } | null {
    if (!content || content.length < 10) return null;

    const calls: LLMToolCall[] = [];
    let cleanContent = content;
    const isKnownTool = (name: string) => knownToolNames.has(name);

    const toolCallPattern = /<tool_call>([\s\S]*?)<\/tool_call>/g;
    let tcMatch: RegExpExecArray | null;
    while ((tcMatch = toolCallPattern.exec(content)) !== null) {
        const parsedCalls = parseTextToolCallBody(tcMatch[1]!);
        let matched = false;
        for (const parsed of parsedCalls) {
            if (!isKnownTool(parsed.name)) continue;
            matched = true;
            calls.push({
                id: generateId(),
                type: 'function',
                function: { name: parsed.name, arguments: parsed.arguments },
            });
        }
        if (matched) cleanContent = cleanContent.replace(tcMatch[0], '');
    }

    for (const segment of findBareGemmaCallSegments(content)) {
        const parsedCalls = parseTextToolCallBody(segment);
        let matched = false;
        for (const parsed of parsedCalls) {
            if (!isKnownTool(parsed.name)) continue;
            matched = true;
            calls.push({
                id: generateId(),
                type: 'function',
                function: { name: parsed.name, arguments: parsed.arguments },
            });
        }
        if (matched) cleanContent = cleanContent.replace(segment, '');
    }

    if (calls.length === 0) return null;
    return { calls, cleanContent: cleanContent.trim() };
}

function toolFallbackInstruction(tools: LLMToolDefinition[]): LLMChatMessage {
    const toolLines = tools.map(tool => {
        const fn = tool.function;
        return `- ${fn.name}: ${fn.description}\n  parameters JSON schema: ${JSON.stringify(fn.parameters)}`;
    });
    return {
        role: 'system',
        content:
            'The server does not support native OpenAI tool parsing for this request. '
            + 'Use this text tool protocol instead.\n\n'
            + 'When you need a tool, respond with exactly one or more tool calls and no prose:\n'
            + '<tool_call>tool_name({"argument":"value"})</tool_call>\n\n'
            + 'After tool results are provided, answer the user normally. Available tools:\n'
            + toolLines.join('\n'),
    };
}

function withTextToolFallbackMessages(messages: LLMChatMessage[], tools: LLMToolDefinition[]): LLMChatMessage[] {
    return [toolFallbackInstruction(tools), ...messages];
}

function withoutNativeTools(body: Record<string, unknown>, tools: LLMToolDefinition[]): Record<string, unknown> {
    const fallbackBody = { ...body };
    delete fallbackBody['tools'];
    delete fallbackBody['tool_choice'];
    fallbackBody['messages'] = withTextToolFallbackMessages(
        (body['messages'] as LLMChatMessage[]) ?? [],
        tools,
    );
    return fallbackBody;
}

export interface OpenAICompatibleClientOptions extends LLMClientOptions {
    /** Refresh once per operation. Model probes and retries share that operation's credentials. */
    readonly authResolver?: () => Promise<ResponsesAuth>;
}

export class OpenAICompatibleClient extends BaseLLMClient {
    private readonly authResolver: OpenAICompatibleClientOptions['authResolver'];
    private responses?: ResponsesClient;

    /**
     * The client for the Responses API, when this model's requests belong
     * there: a published OpenAI reasoning model on the public API. Chat
     * Completions rejects function tools and a non-default `temperature` for
     * those models unless reasoning effort is `none`.
     */
    private responsesClient(): ResponsesClient | undefined {
        if (!isPublishedOpenAIModel(parseModelVariant(this.options.model).model) || !isPublicOpenAI(this.options.url)) {
            return undefined;
        }
        this.responses ??= new ResponsesClient({
            ...this.options,
            transport: this.options.responsesTransport,
            authResolver: this.authResolver,
        }, this.auditor);
        if (this.responses.model !== this.options.model) this.responses.setModel(this.options.model);
        return this.responses;
    }

    /**
     * The Responses API has one output cap, set from `maxTokens`. A cap that
     * arrived under a Chat Completions or Ollama name is carried over, in the
     * order the Chat Completions path applies them.
     */
    private withResponsesOutputBound(options?: ChatOptions): ChatOptions | undefined {
        const params: Record<string, unknown> = { ...this.options.defaultParameters, ...options?.parameters };
        const explicit = params['max_completion_tokens'] ?? params['max_tokens'];
        const bound = typeof explicit === 'number' ? explicit : normalizeServingParameters(params, options);
        return bound === undefined || bound === options?.maxTokens ? options : { ...options, maxTokens: bound };
    }
    private warnedVllmToolFallback = false;

    /**
     * DiffusionGemma on trimmed vLLM builds has no server-side reasoning or
     * tool-call parser — the native channel protocol is handled client-side
     * (see gemma-diffusion.ts). Auto-detected from the model name; override
     * with `gemmaNativeProtocol` in LLMClientOptions.
     */
    private get gemmaNative(): boolean {
        return this.options.gemmaNativeProtocol ?? isGemmaDiffusionModel(this.familyModel);
    }

    /** The id the server reported behind `default`: first from `/models`, then from each response. */
    private servedModelId: string | undefined;
    private servedModelLookup: Promise<void> | undefined;
    private servedModelLookupFailedAt = 0;

    /**
     * The model id that family rules (sampling, thinking, vision, Gemma
     * parsing, output bounds) key off. For `default` that is the served id;
     * until it is known, the configured name, which matches no family.
     */
    private get familyModel(): string {
        return isServedModelAlias(this.options.model)
            ? this.servedModelId ?? this.options.model
            : this.options.model;
    }

    /**
     * Learn the served id behind `default` from `/models` (`data[0]` is the
     * served model). One lookup in flight per client; a failed lookup is not
     * repeated for {@link SERVED_MODEL_RETRY_MS}.
     */
    private async resolveServedModel(headers: Record<string, string>): Promise<void> {
        if (!isServedModelAlias(this.options.model) || this.servedModelId) return;
        if (Date.now() - this.servedModelLookupFailedAt < SERVED_MODEL_RETRY_MS) return;
        this.servedModelLookup ??= this.requestModels(headers)
            .then(
                ids => {
                    const id = ids.find(candidate => !isServedModelAlias(candidate));
                    if (id) this.servedModelId = id;
                    else this.servedModelLookupFailedAt = Date.now();
                },
                // A failed listing is a failed lookup: retried later, never fatal.
                () => {
                    this.servedModelLookupFailedAt = Date.now();
                },
            )
            .finally(() => {
                this.servedModelLookup = undefined;
            });
        await this.servedModelLookup;
    }

    /**
     * Track the id a response reports for `default`, so swapping the model on
     * the server takes effect from the next call without a restart.
     */
    private noteServedModel(reported: unknown): void {
        if (!isServedModelAlias(this.options.model)) return;
        if (typeof reported !== 'string') return;
        const id = reported.trim();
        if (id && !isServedModelAlias(id)) this.servedModelId = id;
    }

    /**
     * Build a full endpoint URL, respecting apiBasePath (already baked into this.options.url)
     * and any queryParams provided at the provider config level.
     */
    private buildUrl(suffix: string): string {
        const raw = this.options.url.replace(/\/+$/, '');
        // Split off any query string already on the configured base URL so the
        // path is inserted before it (avoids `host/v1?k=v/chat/completions`).
        const qIdx = raw.indexOf('?');
        const basePath = (qIdx === -1 ? raw : raw.slice(0, qIdx)).replace(/\/+$/, '');
        const existingQuery = qIdx === -1 ? '' : raw.slice(qIdx + 1);
        const path = suffix.startsWith('/') ? suffix : '/' + suffix;

        const search = new URLSearchParams(existingQuery);
        const qp = this.options.queryParams;
        if (qp) {
            for (const [k, v] of Object.entries(qp)) {
                if (v != null) search.set(k, String(v));
            }
        }
        const qs = search.toString();
        return basePath + path + (qs ? `?${qs}` : '');
    }

    constructor({ authResolver, ...options }: OpenAICompatibleClientOptions, auditor?: Auditor) {
        let base = (options.url || 'https://api.openai.com').replace(/\/+$/, '');

        // Respect apiBasePath (from ProviderConfig.apiBasePath). Default "/v1" for broad compatibility.
        // Set apiBasePath: '' (or '/') when you are supplying a *complete* path already
        // (e.g. full Azure ".../deployments/my-model" URL) or for non-/v1 OpenAI-compatible servers.
        const desired = options.apiBasePath;
        const shouldAppend = desired !== '' && desired !== '/';

        if (shouldAppend) {
            // Normalize to exactly one leading slash and no trailing slash
            // (so 'v1', '/v1', '//v1' and '/v1/' all become '/v1').
            const basePath = ('/' + (desired || '/v1').replace(/^\/+/, '')).replace(/\/+$/, '');
            if (!base.endsWith(basePath)) {
                base += basePath;
            }
        }

        super({ ...options, url: base }, auditor);
        this.authResolver = authResolver;
    }

    /** Capture credentials before asynchronous model discovery. Concurrent calls
     * must never write tokens to the client or read a later call's credentials. */
    private async requestHeaders(): Promise<Record<string, string>> {
        if (!this.authResolver) return buildHeaders(this.options);
        const { accessToken } = await this.authResolver();
        if (!accessToken?.trim()) {
            throw new LLMProviderError('openai', 'No access token available — sign in first');
        }
        const authName = (this.options.authHeader || 'Authorization').toLowerCase();
        const extraHeaders = Object.fromEntries(
            Object.entries(this.options.extraHeaders ?? {}).filter(([name]) => name.toLowerCase() !== authName),
        );
        return buildHeaders({ ...this.options, apiKey: accessToken, extraHeaders });
    }

    private warnVllmToolFallback(): void {
        if (this.warnedVllmToolFallback) return;
        this.warnedVllmToolFallback = true;
        console.warn(`[OpenAI] ${VLLM_AUTO_TOOL_CHOICE_HINT}`);
    }

    // ========================================================================
    // Chat
    // ========================================================================

    async chat(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): Promise<LLMChatResponse> {
        const responses = this.responsesClient();
        if (responses) return responses.chat(messages, this.withResponsesOutputBound(options));
        // Structured output and tools can now be used together.\n        // The provider sends both response_format and tools in the request.\n        // The Router handles skipping validation when the response contains tool calls.

        const headers = await this.requestHeaders();
        const url = this.buildUrl('/chat/completions');
        const tools = options?.tools;
        await this.resolveServedModel(headers);

        const body: Record<string, unknown> = {
            model: requestModel(this.options.model, options?.model, this.options.url),
            messages: this.convertMessages(messages),
            ...this.buildRequestParams(options),
        };

        // Handle structured output. Some engines (vLLM Gemma-4 NVFP4) hard-crash
        // on wire `response_format` — omit and rely on prompt discipline.
        const omitWireFormat = shouldOmitResponseFormatWire({
            omitResponseFormat: this.options.omitResponseFormat,
            url: this.options.url,
            model: this.familyModel,
        });
        if (!omitWireFormat) {
            const schemaOptions = this.extractSchemaOptions(options);
            if (schemaOptions) {
                body['response_format'] = this.buildResponseFormat(schemaOptions);
            } else if (options?.responseFormat) {
                body['response_format'] = options.responseFormat;
            }
        }

        if (tools?.length) {
            body['tools'] = tools;
            if (options?.toolChoice) {
                body['tool_choice'] = options.toolChoice;
            }
        }

        if (this.gemmaNative) {
            // Markers must survive decoding for client-side parsing,
            // and request-level tool parsing is unavailable server-side.
            body['skip_special_tokens'] = false;
            if (tools?.length) body['tool_choice'] = 'none';
            // Diffusion vLLM builds generate exactly ONE 256-token block when
            // max_tokens is omitted — long turns get truncated mid-thought.
            // Give the model a real budget unless the caller set one.
            if (body['max_tokens'] == null && body['max_completion_tokens'] == null) {
                body[openAIOutputTokenParam(this.options.url, this.familyModel)] = 4096;
            }
        }

        this.applyFamilySamplingDefaults(body, this.resolveCallThinking(options));
        await this.applyDefaultOutputBound(body, messages, tools, headers);

        const start = Date.now();
        this.auditor.record({
            timestamp: start,
            type: 'request',
            provider: 'openai',
            model: this.familyModel,
        });

        const response = await requestWithVllmToolFallback<OpenAIResponse>(
            url,
            {
                headers,
                body,
                // Local single-request inference (vLLM/llama.cpp on busy GPUs)
                // routinely exceeds 30s; align with the BentoKit module client.
                timeout: this.options.timeout ?? 60000,
            },
            tools,
            () => this.warnVllmToolFallback(),
        );

        const data = response.data;
        const choice = data.choices[0];
        this.noteServedModel(data.model);

        if (!choice) {
            throw new Error('No choices returned from OpenAI API');
        }

        // vLLM / OpenAI-compatible `usage` carries no timing, so derive decode
        // throughput from the client-measured wall-clock duration.
        const durationMs = Date.now() - start;
        const usage: TokenUsageInfo | undefined = data.usage
            ? {
                inputTokens: data.usage.prompt_tokens,
                outputTokens: data.usage.completion_tokens,
                totalTokens: data.usage.total_tokens,
                cachedTokens: data.usage.prompt_tokens_details?.cached_tokens,
                reasoningTokens: data.usage.completion_tokens_details?.reasoning_tokens,
                durationMs,
                tokensPerSecond: durationMs > 0
                    ? data.usage.completion_tokens / (durationMs / 1000)
                    : undefined,
            }
            : undefined;

        // Normalize tool calls (ensure IDs and JSON-parseable empty args exist).
        let toolCalls = choice.message.tool_calls?.map(tc => this.normalizeToolCall(tc));

        // Get content, handling null case
        let content = choice.message.content || '';
        let reasoning: string | undefined;

        // Reasoning models served over the OpenAI-compatible API (vLLM
        // `--reasoning-parser`, DeepSeek-R1, etc.) return the chain-of-thought
        // in a dedicated field instead of inline <think> tags. vLLM uses
        // `reasoning_content`; some gateways use `reasoning`.
        // Join both fields when a gateway populates them differently instead
        // of silently dropping one (defensive — most servers set exactly one).
        const serverReasoning =
            [choice.message.reasoning, choice.message.reasoning_content]
                .filter((value): value is string => typeof value === 'string' && value.length > 0)
                .join('\n\n') || undefined;
        if (typeof serverReasoning === 'string' && serverReasoning.length > 0) {
            reasoning = serverReasoning;
        }

        if (this.gemmaNative && content) {
            const parsed = parseGemmaDiffusionOutput(content);
            content = parsed.content;
            if (parsed.reasoning) reasoning = parsed.reasoning;
            if (!toolCalls?.length && parsed.toolCalls.length) {
                toolCalls = parsed.toolCalls.map(tc => ({
                    id: this.generateToolCallId(),
                    type: 'function' as const,
                    function: { name: tc.name, arguments: tc.argumentsJson },
                }));
            }
        } else if (isGemmaModelId(this.familyModel) && content) {
            // Autoregressive Gemma-4 on vLLM without `--reasoning-parser gemma4`
            // embeds the thought channel in `content`. Split it so callers get
            // clean answers + reasoning (same contract as the stream path).
            const extracted = extractGemmaThoughtChannels(content);
            if (extracted.found) {
                content = extracted.content.trim();
                if (extracted.reasoning) {
                    reasoning = reasoning
                        ? `${reasoning}\n\n${extracted.reasoning}`
                        : extracted.reasoning;
                }
            }
            // Unclosed / truncated thought channel (max_tokens mid-CoT): keep
            // markers out of the user-visible answer.
            if (/<\|channel/i.test(content) || /<\|thought/i.test(content)) {
                const unclosed = content.match(
                    /<\|channel\|?>\s*'?\s*(?:thought|think)\s*'?\s*\r?\n?([\s\S]*)$/i,
                );
                if (unclosed) {
                    const thought = (unclosed[1] ?? '').trim();
                    if (thought) {
                        reasoning = reasoning ? `${reasoning}\n\n${thought}` : thought;
                    }
                    content = content.slice(0, unclosed.index).trim();
                } else {
                    content = stripGemmaChannelMarkers(content).trim();
                }
            }
            if (reasoning) reasoning = stripGemmaChannelMarkers(reasoning);
        }

        if (!toolCalls?.length && tools?.length && content) {
            const knownToolNames = new Set(tools.map(tool => tool.function.name));
            const recovered = recoverToolCallsFromText(content, knownToolNames, () => this.generateToolCallId());
            if (recovered) {
                toolCalls = recovered.calls;
                content = recovered.cleanContent;
            }
        }

        const result: LLMChatResponse = {
            message: {
                role: 'assistant',
                content,
                tool_calls: toolCalls,
            },
            ...(reasoning !== undefined && { reasoning }),
            usage,
            finishReason: choice.finish_reason,
            provider: 'openai',
            ...(typeof data.model === 'string' && data.model && { model: data.model }),
        };

        this.auditor.record({
            timestamp: Date.now(),
            type: 'response',
            provider: 'openai',
            model: this.familyModel,
            duration: Date.now() - start,
            usage,
        });

        return result;
    }

    // ========================================================================
    // Streaming
    // ========================================================================

    async *chatStream(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        const responses = this.responsesClient();
        if (responses) return yield* responses.chatStream(messages, this.withResponsesOutputBound(options));
        const headers = await this.requestHeaders();
        const url = this.buildUrl('/chat/completions');
        const tools = options?.tools;
        const knownToolNames = new Set(tools?.map(tool => tool.function.name) ?? []);
        await this.resolveServedModel(headers);

        const body: Record<string, unknown> = {
            model: requestModel(this.options.model, options?.model, this.options.url),
            messages: this.convertMessages(messages),
            stream: true,
            // Without this, OpenAI-compatible servers (vLLM, llama.cpp, LM Studio)
            // omit the `usage` object from the stream entirely — the final-chunk
            // usage parser below then never fires and consumers get NO token
            // accounting for streamed turns (billing/telemetry silently empty).
            stream_options: { include_usage: true },
            ...this.buildRequestParams(options),
        };

        if (tools?.length) {
            body['tools'] = tools;
            if (options?.toolChoice) {
                body['tool_choice'] = options.toolChoice;
            }
        }

        if (this.gemmaNative) {
            body['skip_special_tokens'] = false;
            if (tools?.length) body['tool_choice'] = 'none';
            // See the chat() gemma-native block: parser-less diffusion vLLM
            // needs an explicit output budget or it stops after one block.
            if (body['max_tokens'] == null && body['max_completion_tokens'] == null) {
                body[openAIOutputTokenParam(this.options.url, this.familyModel)] = 4096;
            }
        }

        this.applyFamilySamplingDefaults(body, this.resolveCallThinking(options));
        await this.applyDefaultOutputBound(body, messages, tools, headers);

        const start = Date.now();
        this.auditor.record({
            timestamp: start,
            type: 'stream_start',
            provider: 'openai',
            model: this.familyModel,
        });

        // Client-side runaway protection: feed every streamed delta (content
        // AND reasoning — reasoning loops are the common failure) into the
        // guard; on detection, abort the socket so the SERVER stops generating.
        const loopGuard = new StreamLoopGuard();
        const loopAbort = new AbortController();
        const effectiveSignal = options?.signal
            ? AbortSignal.any([options.signal, loopAbort.signal])
            : loopAbort.signal;
        const abortOnLoop = (): boolean => {
            const d = loopGuard.detection;
            if (!d) return false;
            console.warn(
                `[openai] Stream loop guard triggered (${d.reason}${d.pattern ? `: "${d.pattern}" ×${d.repeats}` : ''}) after ${d.totalChars} chars — aborting generation`,
            );
            loopAbort.abort();
            return true;
        };

        // In gemma-native mode, or when a caller selects an explicit decoder,
        // the decoder classifies content into typed events instead of exposing
        // raw deltas with protocol tags still attached.
        const decoderEvents: DecodedEvent[] = [];
        const decoderOption = options?.decoder;
        const decoderInstanceProvided = Boolean(decoderOption && typeof decoderOption === 'object');
        const yieldDecoderEvents = !decoderInstanceProvided
            && (this.gemmaNative || typeof decoderOption === 'string' || knownToolNames.size > 0);
        const decoder: StreamDecoder = typeof decoderOption === 'string'
            ? createDecoder(decoderOption, e => decoderEvents.push(e), { knownToolNames })
            : decoderInstanceProvided
                ? decoderOption as StreamDecoder
                : new StandardChatDecoder(yieldDecoderEvents ? e => decoderEvents.push(e) : () => {}, { knownToolNames });
        const decoderToolCalls: LLMToolCall[] = [];
        const takeDecoderEvents = function* (): Generator<DecodedEvent> {
            while (decoderEvents.length) {
                const event = decoderEvents.shift()!;
                if (event.type === 'tool_call') {
                    decoderToolCalls.push(...event.calls);
                    yield event;
                } else if (yieldDecoderEvents) {
                    yield event;
                }
            }
        };

        // Track accumulated tool calls across chunks
        const toolCallAccum: Map<number, {
            id: string;
            type: 'function';
            function: { name: string; arguments: string };
        }> = new Map();

        // Pre-strip what this endpoint has already rejected, so a known-bad
        // option costs one 400 for the process rather than one per stream.
        let activeBody = withoutRejectedSampling(url, withoutUnsupportedTemplateOptions(url, body));
        let retriedWithTextTools = false;
        // Deltas already yielded to the consumer. The vLLM tool-choice 400
        // fires pre-stream, so a retry after ANY emitted delta would replay
        // content the caller already received — guard against it.
        let emittedDeltas = 0;
        // Natural finish reason from the final chunk ('stop' | 'tool_calls' |
        // 'length' | ...). 'length' means the output cap cut the generation —
        // any accumulated tool call is partial by construction.
        let lastFinishReason: string | undefined;

        let usage: TokenUsageInfo | undefined;
        // The model id the server reports on its chunks (the served id behind `default`).
        let reportedModel: string | undefined;
        // Accumulates reasoning deltas from servers that stream a dedicated
        // `reasoning` / `reasoning_content` field (vLLM, DeepSeek-R1, etc.).
        let reasoningBuffer = '';
        // Head-of-stream buffer for the thinking channel — see the marker
        // filter at the reasoning-delta yield site. null = filter done.
        let thinkingHeadPending: string | null = '';

        while (true) {
            const stream = httpStream(url, {
                method: 'POST',
                headers,
                body: activeBody,
                // Per-chunk IDLE timeout (resets on every chunk — see httpStream).
                // Thinking models legitimately pause between visible chunks;
                // floor at 5 minutes so a healthy long pause isn't killed while
                // a genuinely wedged stream still aborts.
                timeout: Math.max(this.options.timeout ?? 300000, 300000),
                // Caller aborts + loop-guard aborts MUST reach the socket;
                // without this the server keeps generating after a cancel.
                signal: effectiveSignal,
            });

            try {
                for await (const { data } of parseSSE(stream)) {
                    try {
                        const parsed = JSON.parse(data) as {
                            choices?: Array<{
                                delta?: {
                                    content?: string;
                                    // Reasoning-model chain-of-thought deltas (vLLM
                                    // `--reasoning-parser`, DeepSeek-R1, etc.).
                                    reasoning?: string;
                                    reasoning_content?: string;
                                    tool_calls?: Array<{
                                        index: number;
                                        id?: string;
                                        type?: string;
                                        function?: { name?: string; arguments?: string };
                                    }>;
                                };
                                finish_reason?: string;
                            }>;
                            usage?: {
                                prompt_tokens: number;
                                completion_tokens: number;
                                total_tokens: number;
                                completion_tokens_details?: {
                                    reasoning_tokens?: number;
                                };
                                prompt_tokens_details?: {
                                    cached_tokens?: number;
                                };
                            };
                            model?: string;
                        };

                        if (typeof parsed.model === 'string' && parsed.model) {
                            reportedModel = parsed.model;
                            this.noteServedModel(parsed.model);
                        }

                        if (parsed.usage) {
                            usage = {
                                inputTokens: parsed.usage.prompt_tokens,
                                outputTokens: parsed.usage.completion_tokens,
                                totalTokens: parsed.usage.total_tokens,
                                cachedTokens: parsed.usage.prompt_tokens_details?.cached_tokens,
                                reasoningTokens: parsed.usage.completion_tokens_details?.reasoning_tokens,
                            };
                        }

                        const delta = parsed.choices?.[0]?.delta;
                        if (!delta) continue;
                        if (delta.content || delta.reasoning || delta.reasoning_content || delta.tool_calls) {
                            emittedDeltas++;
                        }

                        // Surface server-side reasoning deltas as thinking events.
                        const reasoningDelta = delta.reasoning ?? delta.reasoning_content;
                        if (reasoningDelta) {
                            reasoningBuffer += reasoningDelta;
                            decoder.pushReasoning?.(reasoningDelta);
                            if (yieldDecoderEvents) {
                                for (const event of takeDecoderEvents()) yield event;
                            } else {
                                // Head-of-stream marker filter: gemma leaks literal
                                // channel markers (e.g. `<|channel|>' think'`) at the
                                // START of the reasoning stream when the server-side
                                // parser routed the text but kept the marker. Buffer
                                // the head until a newline (or 96 chars) so a marker
                                // split across chunks is stripped before display.
                                if (thinkingHeadPending !== null) {
                                    thinkingHeadPending += reasoningDelta;
                                    if (thinkingHeadPending.includes('\n') || thinkingHeadPending.length >= 96) {
                                        const cleaned = stripGemmaChannelMarkers(thinkingHeadPending);
                                        thinkingHeadPending = null;
                                        if (cleaned) yield { type: 'thinking', content: cleaned };
                                    }
                                } else {
                                    yield { type: 'thinking', content: reasoningDelta };
                                }
                            }
                            if (loopGuard.push(reasoningDelta) && abortOnLoop()) break;
                        }

                        if (delta.content) {
                            decoder.push(delta.content);
                            if (yieldDecoderEvents) {
                                for (const event of takeDecoderEvents()) yield event;
                            } else {
                                yield { type: 'text', content: delta.content };
                            }
                            if (loopGuard.push(delta.content) && abortOnLoop()) break;
                        }

                        // Accumulate streamed tool calls
                        if (delta.tool_calls) {
                            for (const tc of delta.tool_calls) {
                                const existing = toolCallAccum.get(tc.index);
                                if (!existing) {
                                    toolCallAccum.set(tc.index, {
                                        id: tc.id || this.generateToolCallId(),
                                        type: 'function',
                                        function: {
                                            name: tc.function?.name || '',
                                            arguments: tc.function?.arguments || '',
                                        },
                                    });
                                } else {
                                    if (tc.function?.arguments) {
                                        existing.function.arguments += tc.function.arguments;
                                    }
                                    if (tc.function?.name) {
                                        existing.function.name += tc.function.name;
                                    }
                                }
                                // Tool-call ARGUMENTS are a loop channel too: a model
                                // with content and reasoning both empty can still spiral
                                // inside e.g. a think-tool argument (observed live).
                                if (tc.function?.arguments && loopGuard.push(tc.function.arguments) && abortOnLoop()) {
                                    break;
                                }
                            }
                            // Live progress for UIs (e.g. streaming JSON argument
                            // previews). Distinct from `tool_call`, which means
                            // "complete / safe to execute". Snapshots use raw
                            // accumulated strings — no empty→`{}` coercion and no
                            // name sanitize — so partials never look executable.
                            // Each event is a full snapshot of current accumulation.
                            // (OpenAI streams arg tokens; Anthropic/Google emit
                            // complete tool_call only — this is not cross-provider
                            // parity, just progress for OpenAI-style deltas.)
                            if (toolCallAccum.size > 0) {
                                const calls = Array.from(toolCallAccum.values()).map(tc => ({
                                    id: tc.id,
                                    type: 'function' as const,
                                    function: {
                                        name: tc.function.name,
                                        arguments: tc.function.arguments,
                                    },
                                }));
                                yield { type: 'tool_call_delta', calls };
                            }
                            if (loopGuard.detection) break;
                        }

                        if (parsed.choices?.[0]?.finish_reason) {
                            lastFinishReason = parsed.choices[0].finish_reason;
                        }

                        // Emit complete tool calls when stream finishes (execute-ready).
                        // Kept separate from tool_call_delta so for-await consumers that
                        // run tools on `tool_call` only fire once with normalized args.
                        if (parsed.choices?.[0]?.finish_reason === 'tool_calls' || parsed.choices?.[0]?.finish_reason === 'stop') {
                            if (toolCallAccum.size > 0) {
                                const calls = Array.from(toolCallAccum.values())
                                    .map(tc => this.normalizeToolCall(tc));
                                yield { type: 'tool_call', calls };
                            }
                        }
                    } catch {
                        // Skip unparseable SSE data
                    }
                }
                break;
            } catch (error) {
                // Loop-guard abort races the in-flight read — the stream was
                // intentionally killed; salvage what streamed as a clean end.
                if (loopGuard.detection) break;
                // Same pre-stream shape as the tool-choice retry below: the
                // chat-template 400 is rejected before any token is produced, so
                // retrying cannot replay content the caller already saw.
                const rejectedOption = unsupportedChatTemplateOption(error);
                if (rejectedOption && emittedDeltas === 0) {
                    noteUnsupportedTemplateOption(url, rejectedOption);
                    const stripped = withoutUnsupportedTemplateOptions(url, activeBody);
                    if (stripped !== activeBody) {
                        activeBody = stripped;
                        continue;
                    }
                }
                if (emittedDeltas === 0 && activeBody['repetition_penalty'] !== undefined && isRepetitionPenaltyRejection(error)) {
                    ENDPOINTS_WITHOUT_REPETITION_PENALTY.add(templateOptionEndpointKey(url));
                    activeBody = withoutRejectedSampling(url, activeBody);
                    continue;
                }
                if (
                    !retriedWithTextTools
                    && emittedDeltas === 0
                    && tools?.length
                    && hasToolDefinitions(activeBody)
                    && isVllmAutoToolChoiceError(error)
                ) {
                    this.warnVllmToolFallback();
                    activeBody = withoutNativeTools(activeBody, tools);
                    retriedWithTextTools = true;
                    continue;
                }
                throw error;
            }
        }

        decoder.flush();
        if (yieldDecoderEvents) {
            for (const event of takeDecoderEvents()) yield event;
        }
        // Flush a still-buffered thinking head (short reasoning that never hit
        // the newline/size threshold).
        if (thinkingHeadPending) {
            const cleaned = stripGemmaChannelMarkers(thinkingHeadPending);
            thinkingHeadPending = null;
            if (cleaned) yield { type: 'thinking', content: cleaned };
        }

        // Augment usage with client-measured timing (vLLM streams no timing).
        if (usage) {
            const durationMs = Date.now() - start;
            usage = {
                ...usage,
                durationMs,
                tokensPerSecond: durationMs > 0
                    ? usage.outputTokens / (durationMs / 1000)
                    : undefined,
            };
        }

        this.auditor.record({
            timestamp: Date.now(),
            type: 'stream_end',
            provider: 'openai',
            model: this.familyModel,
            duration: Date.now() - start,
            usage,
        });

        // A guard-aborted stream was cut mid-generation: any accumulated tool
        // call is partial by construction (its argument tail is the loop
        // garbage that triggered the abort) — never execute it. Same for a
        // 'length'-truncated stream whose accumulated arguments don't parse:
        // executing them misfires, and re-sending the partial JSON in the
        // next request makes vLLM 400 the whole turn ("Unterminated string").
        let finalToolCalls = loopGuard.detection
            ? undefined
            : toolCallAccum.size > 0
                ? Array.from(toolCallAccum.values()).map(tc => this.normalizeToolCall(tc))
                : decoderToolCalls.length > 0
                    ? decoderToolCalls
                    : undefined;
        let droppedToolCalls: string[] = [];
        if (finalToolCalls?.length) {
            const valid = finalToolCalls.filter(tc => isValidToolArgumentsJson(tc.function.arguments));
            droppedToolCalls = finalToolCalls
                .filter(tc => !isValidToolArgumentsJson(tc.function.arguments))
                .map(tc => tc.function.name || 'unknown');
            if (valid.length < finalToolCalls.length) {
                console.warn(
                    `[openai] Dropped ${finalToolCalls.length - valid.length} tool call(s) with malformed arguments (finish_reason=${lastFinishReason ?? 'unknown'})`,
                );
                finalToolCalls = valid.length > 0 ? valid : undefined;
            }
        }
        let cleanContent = stripGemmaChannelMarkers(decoder.getCleanContent());
        // Prefer the server's dedicated reasoning field; fall back to <think>
        // tags parsed from the content stream by the decoder. Strip any leaked
        // channel markers in either case (observed: `<|channel|>' think'` at
        // the head of vLLM gemma reasoning).
        const decodedReasoning = decoder.getReasoning();
        let reasoning = decodedReasoning !== undefined ? decodedReasoning : yieldDecoderEvents ? undefined : reasoningBuffer;
        if (reasoning) reasoning = stripGemmaChannelMarkers(reasoning);

        if (this.gemmaNative) {
            // Native tool-call blocks live in the text channel; extract them.
            const parsed = parseGemmaDiffusionOutput(cleanContent);
            cleanContent = parsed.content;
            if (parsed.reasoning) {
                reasoning = reasoning ? `${reasoning}\n\n${parsed.reasoning}` : parsed.reasoning;
            }
            if (!finalToolCalls?.length && parsed.toolCalls.length) {
                finalToolCalls = parsed.toolCalls.map(tc => ({
                    id: this.generateToolCallId(),
                    type: 'function' as const,
                    function: { name: tc.name, arguments: tc.argumentsJson },
                }));
                yield { type: 'tool_call', calls: finalToolCalls };
            }
        }

        if (!finalToolCalls?.length && tools?.length && cleanContent && !loopGuard.detection) {
            const knownToolNames = new Set(tools.map(tool => tool.function.name));
            const recovered = recoverToolCallsFromText(cleanContent, knownToolNames, () => this.generateToolCallId());
            if (recovered) {
                finalToolCalls = recovered.calls;
                cleanContent = recovered.cleanContent;
                yield { type: 'tool_call', calls: finalToolCalls };
            }
        }

        return {
            message: {
                role: 'assistant',
                content: cleanContent,
                tool_calls: finalToolCalls,
            },
            reasoning,
            usage,
            provider: 'openai',
            ...(reportedModel && { model: reportedModel }),
            ...(droppedToolCalls.length > 0 && { droppedToolCalls }),
            // Consumers can tell a guard-aborted turn from a natural stop and
            // e.g. nudge the model instead of trusting the truncated output.
            // The natural finish_reason ('length' etc.) flows through so the
            // tool loop's truncation handling can react.
            ...(loopGuard.detection
                ? { finishReason: 'degeneration' }
                : lastFinishReason
                    ? { finishReason: lastFinishReason }
                    : {}),
        };
    }

    private normalizeToolCall(
        toolCall: Partial<LLMToolCall> & { function?: Partial<LLMToolCall['function']> },
    ): LLMToolCall {
        // Boundary defense: server-side tool parsers (observed with vLLM's
        // gemma4 parser on pseudo-call text) can deliver names with trailing
        // junk ("sessions(") and argument strings that aren't valid JSON.
        // Executing those verbatim burns a whole turn on "Unknown tool: x("
        // + "Unterminated string" errors the model cannot self-correct from.
        const name = sanitizeToolCallName(toolCall.function?.name || '');
        let args = this.normalizeToolArguments(toolCall.function?.arguments);
        if (!isValidToolArgumentsJson(args)) {
            const recovered = recoverLooseToolArguments(args);
            if (recovered) args = recovered;
        }
        return {
            ...toolCall,
            id: toolCall.id || this.generateToolCallId(),
            type: 'function',
            function: {
                ...toolCall.function,
                name,
                arguments: args,
            },
        };
    }

    private normalizeToolArguments(args: unknown): string {
        if (typeof args === 'string') {
            return args.trim().length > 0 ? args : '{}';
        }
        if (args == null) {
            return '{}';
        }
        return JSON.stringify(args) ?? '{}';
    }

    // ========================================================================
    // Embeddings
    // ========================================================================

    async embed(text: string): Promise<number[]> {
        return (await this.embedArray([text]))[0] ?? [];
    }

    /** One `/embeddings` request for the whole array, instead of a request per text. */
    override async embedArray(texts: string[]): Promise<number[][]> {
        if (texts.length === 0) return [];
        const response = await this.requestEmbeddings({ texts, titles: texts.map(() => undefined), truncate: true });
        return response.embeddings.map(vector => Array.isArray(vector) ? vector : Array.from(vector));
    }

    /**
     * `POST /embeddings` with the batch. A single input goes as a string, the
     * form every compatible server accepts. Vectors are put back in input order
     * by their `index`. `dimensions` is sent only when asked for: servers that
     * do not know the field may reject it.
     *
     * These servers refuse an input longer than the model's window (NInfer,
     * vLLM and OpenAI answer 400, some gateways 413) where Ollama would cut
     * it. When the call allows truncation, the batch is sent again with every
     * input cut to about two thirds of the longest, up to three times, so one
     * long input does not cost the rest of the batch. A refusal that names a
     * field other than `input` is not about length and is thrown at once.
     */
    protected override async requestEmbeddings(
        request: EmbeddingBatchRequest,
    ): Promise<EmbeddingBatchResponse<number[] | Float32Array>> {
        const headers = await this.requestHeaders();
        let texts = request.texts;
        let encoding = request.encodingFormat ?? 'float';
        let cuts = 0;
        for (;;) {
            try {
                return await this.postEmbeddings(request, texts, encoding, headers);
            } catch (error) {
                if (!(error instanceof LLMHttpError)) throw error;
                const param = refusedEmbeddingParam(error);
                if (
                    encoding === 'base64' && (error.status === 400 || error.status === 422) &&
                    (!param || param === 'encoding_format')
                ) {
                    encoding = 'float';
                    continue;
                }
                const mayOverflow = (error.status === 400 || error.status === 413) && (!param || param === 'input');
                if (!mayOverflow || !request.truncate || cuts >= EMBEDDING_OVERFLOW_RETRIES) throw error;
                const shorter = shortenForOverflowRetry(texts);
                if (!shorter) throw error;
                texts = shorter;
                cuts++;
            }
        }
    }

    private async postEmbeddings(
        request: EmbeddingBatchRequest,
        texts: string[],
        encoding: 'float' | 'base64',
        headers: Record<string, string>,
    ): Promise<EmbeddingBatchResponse<number[] | Float32Array>> {
        const response = await httpRequest<{
            model?: string;
            data?: Array<{ index?: number; embedding?: number[] | string }>;
            usage?: { prompt_tokens?: number };
        }>(this.buildUrl('/embeddings'), {
            method: 'POST',
            headers,
            body: {
                model: this.options.model,
                input: texts.length === 1 ? texts[0] : texts,
                encoding_format: encoding,
                ...(request.dimensions ? { dimensions: request.dimensions } : {}),
            },
            timeout: this.options.timeout ?? 30000,
            signal: request.signal,
        });
        const data = response.data.data;
        if (!Array.isArray(data)) {
            throw new Error('Embedding response has no data array');
        }
        const ordered: (number[] | Float32Array)[] = new Array(request.texts.length);
        data.forEach((item, position) => {
            const index = item.index ?? position;
            if (Number.isInteger(index) && index >= 0 && index < ordered.length) {
                if (typeof item.embedding === 'string') ordered[index] = decodeEmbedding(item.embedding);
                else if (Array.isArray(item.embedding)) ordered[index] = item.embedding;
            }
        });
        const embeddings = Array.from(ordered, vector => vector ?? []);
        if (embeddings.some(vector => vector.length === 0)) {
            throw new Error(`Embedding response is missing vectors for some of ${request.texts.length} inputs`);
        }
        const inputTokens = response.data.usage?.prompt_tokens;
        return {
            embeddings,
            ...(response.data.model ? { model: response.data.model } : {}),
            ...(typeof inputTokens === 'number' ? { inputTokens } : {}),
        };
    }

    protected override embeddingBatchLimit(): number {
        return 128;
    }

    // ========================================================================
    // Decisions
    // ========================================================================

    /**
     * Ask a decision model. A System One server adds `/systemone` beside its
     * OpenAI-compatible routes (`policy`, `temperature`, `promptCacheKey` and
     * `extraBody` carry NInfer extensions, while images travel as TypeSafe
     * `assets` in JSON or multipart form-data); TypeSafe serves the same
     * protocol without NInfer extensions; OpenAI's own API serves `/decisions`,
     * translated to and from System One (decision-protocols.ts).
     */
    override async decide<const Questions extends DecisionQuestions>(
        state: DecisionState,
        questions: Questions,
        options?: DecideOptions,
    ): Promise<DecisionResult<Questions>> {
        assertDecisionQuestions(questions);
        // A static-key decision must attach the caller's signal in this tick.
        // A refresh can suspend, so check for cancellation again before dispatch.
        const requestHeaders = this.authResolver ? await this.requestHeaders() : buildHeaders(this.options);
        options?.signal?.throwIfAborted();
        // Gemini is reached through the Google client; an OpenAI-compatible client never speaks it.
        const detected = decisionApiFor(this.options.url);
        const api = this.options.decisionApi ?? (detected === 'gemini' ? 'systemone' : detected);
        const model = options?.model ?? this.options.model;
        const images = options?.images ?? [];
        try {
            const request = (
                path: string,
                body: Record<string, unknown> | FormData,
                headers: Readonly<Record<string, string>> = {},
                tapBody?: unknown,
            ) =>
                httpRequest<unknown>(this.buildUrl(path), {
                    method: 'POST',
                    headers: { ...requestHeaders, ...headers },
                    body,
                    ...(tapBody !== undefined ? { tapBody } : {}),
                    timeout: options?.timeout ?? this.options.timeout ?? 30000,
                    ...(options?.signal ? { signal: options.signal } : {}),
                    ...(options?.fetch ? { fetch: options.fetch } : {}),
                });
            if (api === 'openai') {
                const response = await request('/decisions', openAIDecisionRequest(model, state, questions, images));
                return parseOpenAIDecisionResponse(questions, response.data, this.options.url);
            }
            const prepared = systemOneDecisionRequest(model, state, questions, {
                images,
                imageTransport: options?.imageTransport,
                promptCacheKey: options?.promptCacheKey,
                policy: options?.policy,
                readout: options?.readout,
                boxConfidence: options?.boxConfidence,
                temperature: options?.temperature,
                extraBody: options?.extraBody,
                includeExtensions: api !== 'typesafe',
            });
            const response = await request('/systemone', prepared.body, prepared.headers, prepared.jsonBody);
            return parseDecisionResponse(questions, response.data, this.options.url);
        } catch (error) {
            if (error instanceof LLMHttpError && isDecisionContextLimit(error)) {
                throw new DecisionContextLimitError(error.status, error.body, error.url);
            }
            throw error;
        }
    }

    // ========================================================================
    // Model Discovery
    // ========================================================================

    /** The endpoint's model ids. A failed listing throws instead of reading as an empty list. */
    async getModels(): Promise<string[]> {
        return this.requestModels(await this.requestHeaders());
    }

    private async requestModels(headers: Record<string, string>): Promise<string[]> {
        const url = this.buildUrl('/models');
        const response = await httpRequest<{
            data: OpenAIModelInfo[];
        }>(url, {
            headers,
            timeout: 5000,
        });
        return response.data.data.map(m => m.id);
    }

    // ========================================================================
    // Internals
    // ========================================================================

    /** Cached endpoint-reported model metadata, keyed by model id. */
    private modelInfoCache = new Map<string, ModelMetadata>();

    /**
     * Context length the endpoint itself advertised — never the conservative
     * 8192 fallback. Undefined for cloud endpoints that expose no window
     * metadata. Negative results are cached so cloud endpoints pay the /models
     * probe exactly once per client.
     */
    private knownWindowCache = new Map<string, number | null>();

    private async resolveKnownContextLength(model: string, headers: Record<string, string>): Promise<number | undefined> {
        const cached = this.knownWindowCache.get(model);
        if (cached !== undefined) return cached ?? undefined;
        // Only a REAL advertised window counts here. getModelInfo()'s conservative
        // 8192 default is for budgeting callers — feeding it into output-bounding
        // would make every server-managed cloud API look like an 8K-window backend
        // and silently cap max_tokens, breaking applyDefaultOutputBound's "cloud
        // APIs keep today's behavior" contract.
        const probed = await this.probeContextLength(model, headers);
        this.knownWindowCache.set(model, probed ?? null);
        return probed ?? undefined;
    }

    /**
     * Probe the endpoint's REAL context window for a model from the live
     * `/models` card (vLLM `max_model_len` / llama.cpp `meta.n_ctx_train`).
     * Returns `undefined` when the endpoint advertises no window — callers
     * decide whether to apply a default (budgeting) or leave the request
     * unbounded (output-bounding).
     */
    private async probeContextLength(model: string, headers: Record<string, string>): Promise<number | undefined> {
        try {
            const response = await httpRequest<{
                data?: Array<{
                    id: string;
                    max_model_len?: number;
                    /** xAI and some OpenAI-compat hosts advertise this field. */
                    context_length?: number;
                    /** Server identity: 'vllm', 'ninfer', 'library' (ollama), … */
                    owned_by?: string;
                    meta?: { n_ctx_train?: number };
                }>;
            }>(this.buildUrl('/models'), {
                headers,
                timeout: 5000,
            });
            if (response.ok) {
                const cards = response.data.data ?? [];
                const card = cards.find(m => m.id === model) ?? cards[0];
                // Free side-effect of a probe we already make: the card says
                // which server this is, which decides request shape below.
                if (card?.owned_by) noteEndpointServer(this.options.url ?? '', card.owned_by);
                const ctx = card?.max_model_len ?? card?.context_length ?? card?.meta?.n_ctx_train;
                if (typeof ctx === 'number' && ctx > 0) return ctx;
            }
        } catch {
            // Endpoint variant without metadata — unknown window.
        }
        return undefined;
    }

    /**
     * Family-aware sampling + dual-mode thinking defaults (Gemma / Qwen3 / Muse Glimmer).
     * See {@link applyGemmaDualModeRequestDefaults}, {@link applyQwenRequestDefaults}
     * and {@link applyMuseRequestDefaults}.
     */
    private applyFamilySamplingDefaults(
        body: Record<string, unknown>,
        thinking?: { readonly enabled: boolean; readonly level?: string },
    ): void {
        const family = {
            model: this.familyModel,
            url: this.options.url,
            body,
            thinking,
        };
        applyGemmaDualModeRequestDefaults(family);
        applyQwenRequestDefaults(family);
        applyMuseRequestDefaults(family);
    }

    /**
     * Bound the output when the caller didn't. Hard-window backends treat an
     * omitted max_tokens as "generate until the window fills" — a reasoning
     * loop then runs for minutes and the oversized result overflows the next
     * request. Only applies when the endpoint advertises its REAL window (vLLM
     * max_model_len / llama.cpp n_ctx_train): cloud APIs with server-managed
     * defaults keep today's behavior. A declared `contextLength` does not
     * bound output; it describes the model in `getModelInfo()`.
     *
     * Thinking-ON turns get a higher floor/cap so a real CoT + answer can finish
     * without being clipped into another retry spiral.
     */
    private async applyDefaultOutputBound(
        body: Record<string, unknown>,
        messages: LLMChatMessage[],
        tools: LLMToolDefinition[] | undefined,
        headers: Record<string, string>,
    ): Promise<void> {
        if (body['max_tokens'] != null || body['max_completion_tokens'] != null) return;
        const window = await this.resolveKnownContextLength(this.familyModel, headers);
        if (!window) return;
        const promptChars = JSON.stringify(messages).length + (tools?.length ? JSON.stringify(tools).length : 0);
        const promptEstimate = Math.ceil(promptChars / 4);
        const MARGIN = 512;
        const thinkingOn =
            (body['chat_template_kwargs'] as { enable_thinking?: boolean } | undefined)?.enable_thinking === true;
        // Thinking needs headroom for the thought channel + final answer.
        // Without a high enough floor, enable_thinking:true burns the whole
        // budget inside CoT and returns empty content (measured live).
        const CAP = thinkingOn ? 16_384 : 8_192;
        const FLOOR = thinkingOn ? 2_048 : 256;
        const bound = Math.max(FLOOR, Math.min(CAP, window - promptEstimate - MARGIN));
        body[openAIOutputTokenParam(this.options.url, this.familyModel)] = bound;
    }

    /**
     * Each value resolves declared, then endpoint, then name inference, then
     * the conservative default; the `*Source` fields say which one answered.
     */
    override async getModelInfo(modelName?: string): Promise<ModelMetadata> {
        const headers = await this.requestHeaders();
        let model = modelName ?? this.options.model;
        // `default` carries no family: describe the served model behind it, and
        // cache by that id so a model swap on the server is described afresh.
        if (isServedModelAlias(model) && isServedModelAlias(this.options.model)) {
            await this.resolveServedModel(headers);
            model = this.familyModel;
        }

        // Config already answers both questions: nothing to ask the endpoint.
        if (this.declaresModelInfo(modelName)) {
            return this.withDeclaredModelInfo({ model, contextLength: ASSUMED_CONTEXT_LENGTH }, modelName);
        }

        let info = this.modelInfoCache.get(model);
        if (!info) {
            // Ask the endpoint for its real window (vLLM reports `max_model_len`
            // per model card, llama.cpp exposes `meta.n_ctx_train`) before
            // falling back to the conservative default — otherwise every local
            // vLLM/llama.cpp server is treated as an 8K-context model and callers
            // budget/truncate against the wrong window. The fallback keeps this
            // method total so budgeting callers always get a number;
            // output-bounding uses resolveKnownContextLength() alone, which never
            // applies it. Sharing that cache means one probe serves both.
            //
            // /models rarely includes modalities. Prefer the published public
            // model card before falling back to compatible model name inference.
            const probed = await this.resolveKnownContextLength(model, headers);
            const published = publishedOpenAIModelInfo(parseModelVariant(model).model, this.options.url);
            info = withInferredCapabilities(model, {
                model,
                contextLength: probed ?? published?.contextLength ?? ASSUMED_CONTEXT_LENGTH,
                contextLengthSource: probed !== undefined ? 'endpoint' : published !== undefined ? 'inferred' : 'assumed',
                ...(published ? { capabilities: [...published.capabilities], capabilitiesSource: 'inferred' } : {}),
            });
            this.modelInfoCache.set(model, info);
        }
        return this.withDeclaredModelInfo(info, modelName);
    }

    private convertMessages(messages: LLMChatMessage[]): LLMChatMessage[] {
        return normalizeMessagesForOpenAICompat(messages);
    }

    private buildRequestParams(options?: ChatOptions): Record<string, unknown> {
        const params: Record<string, unknown> = {
            ...this.options.defaultParameters,
            ...options?.parameters,
        };
        if (options?.temperature !== undefined) params['temperature'] = options.temperature;
        if (
            typeof options?.conversationId === 'string'
            && options.conversationId.trim().length > 0
            && isPublicOpenAI(this.options.url)
            && params['prompt_cache_key'] === undefined
        ) {
            params['prompt_cache_key'] = options.conversationId;
        }
        applyMaxTokensParam(params, normalizeServingParameters(params, options), this.options.url, this.familyModel);
        if (this.options.omitResponseFormat) delete params['response_format'];

        // Unified thinking flag. Per-call overrides model config; only emitted
        // when explicitly set for non-Gemma models (so servers that reject
        // unknown fields are unaffected). OpenAI reasoning models use
        // `reasoning_effort`; vLLM / Qwen use `chat_template_kwargs.enable_thinking`.
        // Gemma on vLLM is special-cased below + in applyGemmaDualModeRequestDefaults
        // so enable_thinking is ALWAYS pinned (on or off) — ambiguity freestyles
        // a broken thought channel.
        const thinking = resolveThinking(options?.thinking, this.options.thinking);
        if (isCerebrasEndpoint(this.options.url)) {
            if (params['reasoning_effort'] === undefined && params['disable_reasoning'] === undefined) {
                if (thinking) {
                    params['reasoning_effort'] = thinking.enabled ? cerebrasReasoningEffort(thinking.level) : 'none';
                } else if (usesGemmaCerebrasReasoningDefault(this.familyModel)) {
                    params['reasoning_effort'] = 'medium';
                }
            }
        } else if (thinking) {
            if (isOpenAIReasoningModel(this.familyModel)) {
                if (params['reasoning_effort'] === undefined) {
                    params['reasoning_effort'] = thinking.enabled ? (thinking.level ?? 'medium') : 'minimal';
                }
            } else if (supportsChatTemplateKwargs(this.options.url)) {
                // `chat_template_kwargs` is a self-hosted vLLM/Qwen extension.
                // Official OpenAI and hosted OpenAI-compatible gateways (Cerebras,
                // Groq, Fireworks, …) reject unknown body fields with HTTP 400,
                // so only send it to endpoints not on the strict-host list.
                const existing = (params['chat_template_kwargs'] as Record<string, unknown> | undefined) ?? {};
                // existing (user parameters) wins over our enable_thinking key order
                params['chat_template_kwargs'] = { enable_thinking: thinking.enabled, ...existing };
            }
        }

        // gpt-5.x / o-series reasoning models on strict hosted OpenAI-compat
        // endpoints (api.openai.com, …) reject non-default `temperature` and
        // `reasoning_effort` alongside function tools with HTTP 400. Output-cap
        // naming (`max_completion_tokens` vs `max_tokens`) is handled separately
        // by `openAIOutputTokenParam` above so non-reasoning models on
        // `api.openai.com` (`gpt-4o`, unknown future models) still send
        // `max_completion_tokens` without losing `temperature`.
        if (isOpenAIReasoningModel(this.familyModel) && isStrictOpenAICompatHost(this.options.url)) {
            // (a) non-default `temperature` is rejected — omit it (server default = 1).
            delete params['temperature'];
            // (b) `reasoning_effort` is rejected ALONGSIDE function tools unless
            //     it is 'none' (routing tool turns through /v1/responses is the
            //     alternative; forcing 'none' is the minimal in-band fix).
            if ((options?.tools?.length ?? 0) > 0) {
                params['reasoning_effort'] = 'none';
            }
        }
        return params;
    }

    /** Resolve thinking for a call (shared by chat + stream body assembly). */
    private resolveCallThinking(options?: ChatOptions) {
        return resolveThinking(options?.thinking, this.options.thinking);
    }

    // ========================================================================
    // Structured Output Helpers
    // ========================================================================

    /**
     * Build OpenAI response_format for structured output.
     */
    private buildResponseFormat(options: StructuredOutputOptions<unknown> & { strict?: boolean }): Record<string, unknown> {
        let jsonSchema: JSONSchema;
        let name: string;
        let description: string | undefined;

        // Prefer jsonSchema if provided (handles raw JSON Schema case)
        if (options.jsonSchema) {
            // Use raw JSON Schema
            jsonSchema = normalizeJsonSchema(options.jsonSchema);
            name = options.name || 'response';
            description = options.description;
        } else if (options.schemaConfig) {
            // Use SchemaConfig's embedded JSON Schema
            jsonSchema = getJsonSchemaFromConfig(options.schemaConfig);
            name = options.name || options.schemaConfig.name || 'response';
            description = options.description || options.schemaConfig.description;
        } else {
            // Should not happen - we check this in extractSchemaOptions
            throw new Error('Either schemaConfig or jsonSchema must be provided');
        }

        // OpenAI strict mode — configurable, defaults to true for reliable structured output
        return {
            type: 'json_schema',
            json_schema: {
                name,
                ...(description && { description }),
                schema: jsonSchema,
                strict: options.strict ?? true,
            },
        };
    }
}
