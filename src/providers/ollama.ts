/**
 * Universal LLM Client v3 — Ollama Provider
 *
 * Implements BaseLLMClient for Ollama's native API.
 * Supports chat, streaming (NDJSON), embeddings, model discovery,
 * context length detection via /api/show, and structured output.
 *
 * Structured Output Assertions:
 * - VAL-PROVIDER-OLLAMA-001: format parameter with JSON Schema
 * - VAL-PROVIDER-OLLAMA-003: Vision with base64 extraction alongside format
 * - VAL-PROVIDER-OLLAMA-004: format "json" vs schema modes
 */

import { BaseLLMClient, ASSUMED_CONTEXT_LENGTH } from '../client.js';
import { ollamaThinkValue, resolveThinking, type OllamaThinkValue } from '../thinking.js';
import { httpRequest, httpStream, parseNDJSON, buildHeaders } from '../http.js';
import { StandardChatDecoder } from '../stream-decoder.js';
import {
    normalizeJsonSchema,
    getJsonSchemaFromConfig,
} from '../structured-output.js';
import { extractGemmaThoughtChannels, stripGemmaChannelMarkers } from '../gemma-channel.js';
import { LLMHttpError, LLMProviderError, extractProviderErrorMessage } from '../errors.js';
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
import { decisionImageToBase64, serializeSystemOneQuestions } from '../decision-protocols.js';
import { StreamLoopGuard } from '../stream-guard.js';
import type {
    LLMClientOptions,
    LLMChatMessage,
    LLMChatResponse,
    ChatOptions,
    ModelMetadata,
    OllamaResponse,
    OllamaModelInfo,
    LLMToolDefinition,
    LLMToolCall,
    TokenUsageInfo,
} from '../interfaces.js';
import type { DecodedEvent } from '../stream-decoder.js';
import type { Auditor } from '../auditor.js';
import { shortenForOverflowRetry, type EmbeddingBatchRequest, type EmbeddingBatchResponse } from '../embeddings.js';

/** Ollama's refusal for an embedding input longer than the model's window. */
function isContextOverflow(body: string): boolean {
    return body.toLowerCase().includes('input length exceeds the context length');
}

/** Whether a model lists Ollama's "thinking" capability; undefined when that cannot be told. */
export type OllamaThinkingSupport = (model: string) => Promise<boolean | undefined>;

/**
 * A cached lookup of the "thinking" capability `/api/show` reports for each model on one Ollama endpoint.
 * Capabilities do not change while a model name points at the same weights, so each model is asked once.
 * A failed lookup answers undefined (and is kept: a server without `/api/show` is not asked again).
 */
export function ollamaThinkingSupport(url: string, headers: () => Record<string, string>): OllamaThinkingSupport {
    const known = new Map<string, Promise<boolean | undefined>>();
    return model => {
        let answer = known.get(model);
        if (!answer) {
            answer = httpRequest<Record<string, unknown>>(`${url}/api/show`, {
                method: 'POST',
                headers: headers(),
                body: { model },
                timeout: 5000,
            }).then(
                response => {
                    const capabilities = response.data?.['capabilities'];
                    return Array.isArray(capabilities) ? capabilities.includes('thinking') : undefined;
                },
                () => undefined,
            );
            known.set(model, answer);
        }
        return answer;
    };
}

/**
 * The `think` to send to Ollama's `/api/chat`, or undefined to leave it out. Official Ollama thinking control is
 * `think` only (boolean or low|medium|high|max); never send `reasoning_effort`, a Qwen/vLLM knob not in its API.
 *
 * - Unset (`think` undefined): left out, so Ollama applies the model's own default (see `ollamaThinkValue`).
 * - Off: `false`, which every model accepts.
 * - On or a level: sent as asked, unless the model lacks the "thinking" capability. Ollama rejects `think` on
 *   such a model with HTTP 400, so every request would fail; it is left out instead. When the capability cannot
 *   be read, the request goes as asked.
 */
export async function ollamaThinkField<T extends OllamaThinkValue>(
    think: T | undefined,
    model: string,
    supportsThinking: OllamaThinkingSupport,
): Promise<T | undefined> {
    if (think === undefined || think === false) return think;
    return (await supportsThinking(model)) === false ? undefined : think;
}

export class OllamaClient extends BaseLLMClient {
    private readonly supportsThinking: OllamaThinkingSupport;

    constructor(options: LLMClientOptions, auditor?: Auditor) {
        super({
            ...options,
            url: (options.url || 'http://localhost:11434').replace(/\/+$/, ''),
        }, auditor);
        this.supportsThinking = ollamaThinkingSupport(this.options.url!, () => buildHeaders(this.options));
    }

    // ========================================================================
    // Thinking
    // ========================================================================

    /** Set (or leave out) Ollama's `think` on a request; see `ollamaThinkField`. */
    private async applyThinking(
        body: Record<string, unknown>,
        model: string,
        thinking: ChatOptions['thinking'] | LLMClientOptions['thinking'],
    ): Promise<void> {
        const asked = ollamaThinkValue(resolveThinking(thinking, this.options.thinking));
        const think = await ollamaThinkField(asked, model, this.supportsThinking);
        if (think !== undefined) body['think'] = think;
        else if (asked !== undefined) this.debugLog(`Model ${model} does not support thinking; sending no "think"`);
    }

    // ========================================================================
    // Chat
    // ========================================================================

    async chat(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): Promise<LLMChatResponse> {
        // Structured output and tools can now be used together.\n        // The provider sends both format and tools in the request.\n        // The Router handles skipping validation when the response contains tool calls.

        const url = `${this.options.url}/api/chat`;
        // Per-call model override (same endpoint/credentials), else the configured model.
        const model = options?.model ?? this.options.model;
        const tools = options?.tools ?? (Object.keys(this.toolRegistry).length > 0 ? this.getToolDefinitions() : undefined);

        const body: Record<string, unknown> = {
            model,
            messages: this.convertMessages(messages),
            stream: false,
            options: this.buildOllamaOptions(options),
        };
        this.hoistKeepAlive(body);

        if (tools?.length) {
            body['tools'] = this.convertToolsToOllama(tools);
        }

        await this.applyThinking(body, model, options?.thinking);

        // Handle structured output via format parameter
        const schemaOptions = this.extractSchemaOptions(options);
        if (schemaOptions) {
            body['format'] = this.buildFormatParameter(schemaOptions);
        } else if (options?.responseFormat) {
            // Legacy json_object mode - map to Ollama's "json" format
            body['format'] = 'json';
        }

        const start = Date.now();
        this.auditor.record({
            timestamp: start,
            type: 'request',
            provider: 'ollama',
            model,
        });

        const response = await httpRequest<OllamaResponse>(url, {
            method: 'POST',
            headers: buildHeaders(this.options),
            body,
            timeout: this.options.timeout ?? 30000,
        });

        const data = response.data;

        // Ollama can answer HTTP 200 with a bare `{"error":"…"}` (quota/session
        // limit, bad request) instead of a completion. Fail hard so the Router's
        // failover engages — never let it flow through as the model's reply.
        const providerError = extractProviderErrorMessage(data);
        if (providerError) {
            throw new LLMProviderError('ollama', `Ollama error: ${providerError}`);
        }
        if (!data.message) {
            throw new LLMProviderError('ollama', `Ollama returned no message: ${JSON.stringify(data).slice(0, 300)}`);
        }

        const usage: TokenUsageInfo | undefined = (data.prompt_eval_count || data.eval_count)
            ? {
                inputTokens: data.prompt_eval_count ?? 0,
                outputTokens: data.eval_count ?? 0,
                totalTokens: (data.prompt_eval_count ?? 0) + (data.eval_count ?? 0),
                // Ollama reports server-precise timing in nanoseconds.
                durationMs: data.total_duration ? data.total_duration / 1e6 : undefined,
                tokensPerSecond: data.eval_duration && data.eval_count
                    ? data.eval_count / (data.eval_duration / 1e9)
                    : undefined,
            }
            : undefined;

        // Normalize tool calls (Ollama sometimes omits IDs and empty args).
        const toolCalls = data.message.tool_calls?.map(tc => this.normalizeToolCall(tc));

        const gemmaContent = extractGemmaThoughtChannels(data.message.content || '');
        const reasoning = [data.message.thinking, gemmaContent.reasoning].filter(Boolean).join('\n\n') || undefined;

        const result: LLMChatResponse = {
            message: {
                role: 'assistant',
                content: gemmaContent.content,
                tool_calls: toolCalls,
            },
            finishReason: data.done_reason,
            reasoning,
            usage,
            provider: 'ollama',
        };

        this.auditor.record({
            timestamp: Date.now(),
            type: 'response',
            provider: 'ollama',
            model,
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
        const url = `${this.options.url}/api/chat`;
        // Per-call model override (same endpoint/credentials), else the configured model.
        const model = options?.model ?? this.options.model;
        const tools = options?.tools ?? (Object.keys(this.toolRegistry).length > 0 ? this.getToolDefinitions() : undefined);

        const body: Record<string, unknown> = {
            model,
            messages: this.convertMessages(messages),
            stream: true,
            options: this.buildOllamaOptions(options),
        };
        this.hoistKeepAlive(body);

        if (tools?.length) {
            body['tools'] = this.convertToolsToOllama(tools);
        }

        await this.applyThinking(body, model, options?.thinking);

        // Handle structured output via format parameter — same as chat(). Without
        // this, streaming structured output is unconstrained and the model can emit
        // malformed JSON that only fails at the final parse.
        const schemaOptions = this.extractSchemaOptions(options);
        if (schemaOptions) {
            body['format'] = this.buildFormatParameter(schemaOptions);
        } else if (options?.responseFormat) {
            // Legacy json_object mode - map to Ollama's "json" format
            body['format'] = 'json';
        }

        const start = Date.now();
        this.auditor.record({
            timestamp: start,
            type: 'stream_start',
            provider: 'ollama',
            model,
        });

        const decoderEvents: DecodedEvent[] = [];
        const decoder = new StandardChatDecoder(event => decoderEvents.push(event));
        let lastResponse: OllamaResponse | undefined;
        const streamedToolCalls: import('../interfaces.js').LLMToolCall[] = [];

        // Stream idle timeout: thinking models can pause for minutes between chunks.
        // Ensure at least 5 minutes regardless of the base request timeout.
        const streamTimeout = Math.max(this.options.timeout ?? 300000, 300000);

        // Client-side runaway protection — same contract as the OpenAI
        // provider: feed content, reasoning AND tool-call arguments into the
        // guard; on detection abort the socket so the server stops generating.
        const loopGuard = new StreamLoopGuard();
        const loopAbort = new AbortController();
        const effectiveSignal = options?.signal
            ? AbortSignal.any([options.signal, loopAbort.signal])
            : loopAbort.signal;
        const abortOnLoop = (): boolean => {
            const d = loopGuard.detection;
            if (!d) return false;
            console.warn(
                `[ollama] Stream loop guard triggered (${d.reason}${d.pattern ? `: "${d.pattern}" ×${d.repeats}` : ''}) after ${d.totalChars} chars — aborting generation`,
            );
            loopAbort.abort();
            return true;
        };

        const stream = httpStream(url, {
            method: 'POST',
            headers: buildHeaders(this.options),
            body,
            timeout: streamTimeout,
            // Caller aborts + loop-guard aborts MUST reach the socket;
            // without this the server keeps generating after a cancel.
            signal: effectiveSignal,
        });

        try {
            for await (const chunk of parseNDJSON<OllamaResponse>(stream)) {
                // A quota / session-limit error can arrive mid-stream as a 200 NDJSON
                // line carrying a bare `{"error":"…"}` (no `message`). Throw so the
                // Router fails over, rather than silently dropping it (empty reply)
                // or, worse, letting it surface as content.
                const streamError = extractProviderErrorMessage(chunk);
                if (streamError) {
                    throw new LLMProviderError('ollama', `Ollama error: ${streamError}`);
                }

                lastResponse = chunk;

                if (chunk.message?.thinking) {
                    decoder.pushReasoning(chunk.message.thinking);
                    const pending = decoderEvents.splice(0);
                    for (const event of pending) {
                        yield event;
                    }
                    if (loopGuard.push(chunk.message.thinking) && abortOnLoop()) break;
                }

                if (chunk.message?.content) {
                    decoder.push(chunk.message.content);
                    const pending = decoderEvents.splice(0);
                    for (const event of pending) {
                        yield event;
                    }
                    if (loopGuard.push(chunk.message.content) && abortOnLoop()) break;
                }

                if (chunk.message?.tool_calls?.length) {
                    const normalized = chunk.message.tool_calls.map(tc => this.normalizeToolCall(tc));
                    streamedToolCalls.push(...normalized);
                    yield { type: 'tool_call', calls: normalized };
                    for (const tc of normalized) {
                        if (loopGuard.push(tc.function.arguments) && abortOnLoop()) break;
                    }
                    if (loopGuard.detection) break;
                }
            }
        } catch (error) {
            // Loop-guard abort races the in-flight read — the stream was
            // intentionally killed; salvage what streamed as a clean end.
            if (!loopGuard.detection) throw error;
        }

        decoder.flush();
        const pending = decoderEvents.splice(0);
        for (const event of pending) {
            yield event;
        }

        const usage: TokenUsageInfo | undefined = lastResponse?.prompt_eval_count
            ? {
                inputTokens: lastResponse.prompt_eval_count ?? 0,
                outputTokens: lastResponse.eval_count ?? 0,
                totalTokens: (lastResponse.prompt_eval_count ?? 0) + (lastResponse.eval_count ?? 0),
                durationMs: lastResponse.total_duration ? lastResponse.total_duration / 1e6 : undefined,
                tokensPerSecond: lastResponse.eval_duration && lastResponse.eval_count
                    ? lastResponse.eval_count / (lastResponse.eval_duration / 1e9)
                    : undefined,
            }
            : undefined;

        this.auditor.record({
            timestamp: Date.now(),
            type: 'stream_end',
            provider: 'ollama',
            model,
            duration: Date.now() - start,
            usage,
        });

        const rawReasoning = decoder.getReasoning();
        return {
            message: {
                role: 'assistant',
                // Strip stray gemma channel markers that survive decoding
                // (same leak class as the vLLM reasoning path).
                content: stripGemmaChannelMarkers(decoder.getCleanContent()),
                // A guard-aborted stream was cut mid-generation — never surface
                // its (potentially partial/looping) tool calls for execution.
                tool_calls: !loopGuard.detection && streamedToolCalls.length > 0 ? streamedToolCalls : undefined,
            },
            finishReason: loopGuard.detection ? 'degeneration' : lastResponse?.done_reason,
            reasoning: rawReasoning ? stripGemmaChannelMarkers(rawReasoning) : rawReasoning,
            usage,
            provider: 'ollama',
        };
    }

    private normalizeToolCall(
        toolCall: Partial<LLMToolCall> & { function?: Partial<LLMToolCall['function']> },
    ): LLMToolCall {
        return {
            ...toolCall,
            id: toolCall.id || this.generateToolCallId(),
            type: 'function',
            function: {
                ...toolCall.function,
                name: toolCall.function?.name || '',
                arguments: this.normalizeToolArguments(toolCall.function?.arguments),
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
        const response = await this.requestEmbeddings({ texts: [text], titles: [undefined], truncate: true });
        return response.embeddings[0] ?? [];
    }

    override async embedArray(texts: string[]): Promise<number[][]> {
        if (texts.length === 0) return [];
        const response = await this.requestEmbeddings({ texts, titles: texts.map(() => undefined), truncate: true });
        return response.embeddings;
    }

    /**
     * `POST /api/embed` with the whole batch. An input the model's window
     * cannot hold, when the server refuses instead of truncating, is cut to
     * about two thirds and sent once more. A server without `/api/embed`
     * (before 0.3) gets one legacy `/api/embeddings` call per input.
     */
    protected override async requestEmbeddings(request: EmbeddingBatchRequest): Promise<EmbeddingBatchResponse> {
        try {
            return await this.postEmbed(request, request.texts);
        } catch (error) {
            if (error instanceof LLMHttpError && isContextOverflow(error.body)) {
                const shorter = shortenForOverflowRetry(request.texts);
                if (shorter) return this.postEmbed(request, shorter);
            }
            if (error instanceof LLMHttpError && (error.status === 404 || error.status === 405)) {
                if (!(await this.hasModel())) throw error;
                return this.postLegacyEmbeddings(request);
            }
            throw error;
        }
    }

    protected override embeddingBatchLimit(): number {
        return 32;
    }

    private async postEmbed(request: EmbeddingBatchRequest, texts: string[]): Promise<EmbeddingBatchResponse> {
        const response = await httpRequest<{ model?: string; embeddings?: number[][]; prompt_eval_count?: number }>(
            `${this.options.url}/api/embed`,
            {
                method: 'POST',
                headers: buildHeaders(this.options),
                body: {
                    model: this.options.model,
                    input: texts.length === 1 ? texts[0] : texts,
                    ...(request.truncate ? {} : { truncate: false }),
                    ...(request.dimensions ? { dimensions: request.dimensions } : {}),
                    ...(request.keepAlive !== undefined ? { keep_alive: request.keepAlive } : {}),
                },
                timeout: this.options.timeout ?? 30000,
                signal: request.signal,
            },
        );
        if (!Array.isArray(response.data.embeddings)) {
            throw new LLMProviderError('ollama', 'Ollama /api/embed returned no embeddings array');
        }
        return {
            embeddings: response.data.embeddings,
            ...(response.data.model ? { model: response.data.model } : {}),
            ...(typeof response.data.prompt_eval_count === 'number'
                ? { inputTokens: response.data.prompt_eval_count }
                : {}),
        };
    }

    private async postLegacyEmbeddings(request: EmbeddingBatchRequest): Promise<EmbeddingBatchResponse> {
        const embeddings: number[][] = [];
        for (const prompt of request.texts) {
            const response = await httpRequest<{ embedding?: number[] }>(`${this.options.url}/api/embeddings`, {
                method: 'POST',
                headers: buildHeaders(this.options),
                body: {
                    model: this.options.model,
                    prompt,
                    ...(request.keepAlive !== undefined ? { keep_alive: request.keepAlive } : {}),
                },
                timeout: this.options.timeout ?? 30000,
                signal: request.signal,
            });
            if (!Array.isArray(response.data.embedding)) {
                throw new LLMProviderError('ollama', 'Ollama /api/embeddings returned no embedding');
            }
            embeddings.push(response.data.embedding);
        }
        return { embeddings };
    }

    /** A 404 from `/api/embed` means either an old server or a missing model; only the first falls back. */
    private async hasModel(): Promise<boolean> {
        try {
            await httpRequest(`${this.options.url}/api/show`, {
                method: 'POST',
                headers: buildHeaders(this.options),
                body: { model: this.options.model },
                timeout: 5000,
            });
            return true;
        } catch {
            return false;
        }
    }

    // ========================================================================
    // Decisions
    // ========================================================================

    /**
     * Ask a decision model (`POST /v1/systemone`). Ollama takes the context
     * and batch size from the model, not from the request, and may round the
     * probabilities it returns; those are renormalised.
     */
    override async decide<const Questions extends DecisionQuestions>(
        state: DecisionState,
        questions: Questions,
        options?: DecideOptions,
    ): Promise<DecisionResult<Questions>> {
        assertDecisionQuestions(questions);
        const url = `${this.options.url.replace(/\/+$/, '')}/v1/systemone`;
        const keepAlive = this.options.defaultParameters?.['keep_alive'];
        const images = options?.images?.map(image => decisionImageToBase64(image).base64);
        try {
            const response = await httpRequest<unknown>(url, {
                method: 'POST',
                headers: buildHeaders(this.options),
                body: {
                    model: options?.model ?? this.options.model,
                    state,
                    questions: serializeSystemOneQuestions(questions),
                    ...(images?.length ? { images } : {}),
                    ...(keepAlive !== undefined ? { keep_alive: keepAlive } : {}),
                },
                timeout: options?.timeout ?? this.options.timeout ?? 30000,
                ...(options?.signal ? { signal: options.signal } : {}),
                ...(options?.fetch ? { fetch: options.fetch } : {}),
            });
            return parseDecisionResponse(questions, response.data, this.options.url, { roundedProbabilities: true });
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

    async getModels(): Promise<string[]> {
        const url = `${this.options.url}/api/tags`;
        const response = await httpRequest<{ models: OllamaModelInfo[] }>(url, {
            timeout: 5000,
        });
        return response.data.models.map(m => m.name);
    }

    /**
     * Declared values first, then what `/api/show` and `/api/ps` report, then
     * the conservative default. The endpoint is asked even when both values
     * are declared, since only it knows the architecture and parameter count.
     */
    override async getModelInfo(modelName?: string): Promise<ModelMetadata> {
        return this.withDeclaredModelInfo(await this.endpointModelInfo(modelName), modelName);
    }

    private async endpointModelInfo(modelName?: string): Promise<ModelMetadata> {
        const url = `${this.options.url}/api/show`;
        const assumed: ModelMetadata = { contextLength: ASSUMED_CONTEXT_LENGTH, contextLengthSource: 'assumed' };
        try {
            const targetModel = modelName ?? this.options.model;
            const response = await httpRequest<Record<string, unknown>>(url, {
                method: 'POST',
                body: { name: targetModel },
                timeout: 5000,
            });

            const modelInfo = response.data['model_info'] as Record<string, unknown> | undefined;
            if (!modelInfo) return assumed;

            // Extract architecture-specific context length
            const arch = modelInfo['general.architecture'] as string | undefined;
            let reported: number | undefined;

            if (arch) {
                const ctxKey = `${arch}.context_length`;
                const ctxValue = modelInfo[ctxKey] as number | undefined;
                if (ctxValue) reported = ctxValue;
            }

            // Prefer the live deployment context when available. /api/show reports
            // the trained maximum; /api/ps reports what the daemon has actually loaded.
            try {
                const psResponse = await httpRequest<{ models?: Array<{ name?: string; context_length?: number }> }>(
                    `${this.options.url}/api/ps`,
                    { timeout: 5000 },
                );
                const liveModel = psResponse.data.models?.find(
                    model => model.name?.toLowerCase() === targetModel.toLowerCase(),
                );
                if (liveModel?.context_length && liveModel.context_length > 0) {
                    reported = reported === undefined
                        ? liveModel.context_length
                        : Math.min(reported, liveModel.context_length);
                }
            } catch {
                // Ignore /api/ps failures — /api/show is still a valid fallback
            }

            const paramCountRaw = modelInfo['general.parameter_count'] as number | undefined;
            const capabilities = response.data['capabilities'];

            return {
                model: targetModel,
                contextLength: reported ?? ASSUMED_CONTEXT_LENGTH,
                contextLengthSource: reported !== undefined ? 'endpoint' : 'assumed',
                architecture: arch,
                parameterCount: paramCountRaw,
                ...(Array.isArray(capabilities)
                    ? { capabilities: capabilities as string[], capabilitiesSource: 'endpoint' as const }
                    : {}),
            };
        } catch {
            return assumed;
        }
    }

    // ========================================================================
    // Readiness
    // ========================================================================

    /** Ensure model is available, pull if missing */
    async ensureReady(): Promise<void> {
        try {
            await this.getModelInfo();
        } catch {
            // Try pulling the model
            this.debugLog(`Model not found, attempting pull: ${this.options.model}`);
            await httpRequest(`${this.options.url}/api/pull`, {
                method: 'POST',
                body: { name: this.options.model },
                timeout: 300000, // 5 min for pull
            });
        }
    }

    // ========================================================================
    // Internals
    // ========================================================================

    private convertMessages(messages: LLMChatMessage[]): Record<string, unknown>[] {
        return messages.map(msg => {
            const converted: Record<string, unknown> = { role: msg.role };

            // Handle multimodal content (array of text + image parts)
            if (Array.isArray(msg.content)) {
                const textParts: string[] = [];
                const images: string[] = [];

                for (const part of msg.content) {
                    if (part.type === 'text') {
                        textParts.push(part.text);
                    } else if (part.type === 'audio') {
                        this.debugLog('Ollama: skipping audio content (not supported)');
                    } else if (part.type === 'image_url' && part.image_url?.url) {
                        // Extract base64 data from data URL or use raw base64
                        const url = part.image_url.url;
                        if (url.startsWith('data:')) {
                            // data:image/jpeg;base64,XXXX → extract XXXX
                            const base64Data = url.split(',')[1];
                            if (base64Data) images.push(base64Data);
                        } else if (url.startsWith('http')) {
                            // Ollama doesn't support URLs directly — skip
                            // (caller should download and convert to base64)
                            this.debugLog('Ollama vision: skipping URL image, use base64 instead');
                        } else {
                            // Assume raw base64
                            images.push(url);
                        }
                    }
                }

                converted['content'] = textParts.join('\n');
                if (images.length > 0) {
                    converted['images'] = images;
                }
            } else {
                converted['content'] = msg.content ?? '';
            }

            // Ollama needs tool call arguments as objects, not strings
            if (msg.tool_calls?.length) {
                converted['tool_calls'] = msg.tool_calls.map(tc => ({
                    ...tc,
                    function: {
                        ...tc.function,
                        arguments: typeof tc.function.arguments === 'string'
                            ? (() => { try { return JSON.parse(tc.function.arguments); } catch { return tc.function.arguments; } })()
                            : tc.function.arguments,
                    },
                }));
            }

            // Preserve tool_call_id for tool result messages
            if (msg.tool_call_id) {
                converted['tool_call_id'] = msg.tool_call_id;
            }

            return converted;
        });
    }

    private convertToolsToOllama(tools: LLMToolDefinition[]): unknown[] {
        return tools.map(t => ({
            type: 'function',
            function: {
                name: t.function.name,
                description: t.function.description,
                parameters: t.function.parameters,
            },
        }));
    }

    /**
     * `keep_alive` is a TOP-LEVEL Ollama request field, not a sampling option —
     * left inside `options` it is silently ignored (models unload on the
     * server's default and pinning policies do nothing). Callers configure it
     * via defaultParameters/parameters like everything else; this hoists it out
     * of the built options onto the request body. Numeric strings ("-1", "300")
     * are coerced to numbers: Ollama parses bare numbers as seconds (negative =
     * keep forever) but REJECTS unit-less duration strings.
     */
    private hoistKeepAlive(body: Record<string, unknown>): void {
        const params = body['options'] as Record<string, unknown> | undefined;
        if (!params || params['keep_alive'] === undefined) return;
        const raw = params['keep_alive'];
        delete params['keep_alive'];
        body['keep_alive'] = typeof raw === 'string' && /^-?\d+$/.test(raw.trim()) ? Number(raw.trim()) : raw;
    }

    private buildOllamaOptions(options?: ChatOptions): Record<string, unknown> {
        const params: Record<string, unknown> = {
            ...this.options.defaultParameters,
            ...options?.parameters,
        };
        if (options?.temperature !== undefined) params['temperature'] = options.temperature;
        // Output cap: map the first-class maxTokens option to Ollama's
        // num_predict unless the caller already pinned num_predict via
        // defaultParameters/parameters (explicit params win).
        if (options?.maxTokens !== undefined && params['num_predict'] === undefined) {
            params['num_predict'] = options.maxTokens;
        }
        // Context window: Ollama defaults num_ctx to a small value (typically
        // 4096), silently truncating long agent prompts. Map the first-class
        // contextLength option unless the caller already pinned num_ctx via
        // defaultParameters/parameters (explicit params win).
        const contextLength = options?.contextLength ?? this.options.contextLength;
        if (contextLength !== undefined && params['num_ctx'] === undefined) {
            params['num_ctx'] = contextLength;
        }
        return params;
    }

    // ========================================================================
    // Structured Output Helpers
    // ========================================================================

    /**
     * Build Ollama format parameter from schema options.
     * Ollama accepts:
     * - format: "json" for simple JSON mode
     * - format: { ...schema } for structured output with JSON Schema
     */
    private buildFormatParameter(options: { schemaConfig?: import('../structured-output.js').SchemaConfig<unknown>, jsonSchema?: import('../structured-output.js').JSONSchema }): string | import('../structured-output.js').JSONSchema {
        if (options.jsonSchema) {
            return normalizeJsonSchema(options.jsonSchema);
        }

        if (options.schemaConfig) {
            return getJsonSchemaFromConfig(options.schemaConfig);
        }

        return 'json';
    }
}
