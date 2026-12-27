/**
 * Universal LLM Client v3 — Google Provider
 *
 * Implements BaseLLMClient for Google AI Studio and Vertex AI.
 * Supports Gemini and Gemma models with full tool calling,
 * streaming, embeddings, and system prompt handling.
 */

import { BaseLLMClient } from '../client.js';
import { resolveThinking, geminiThinkingBudget, geminiThinkingLevel, usesGeminiThinkingLevel } from '../thinking.js';
import { httpRequest, httpStream, parseSSE, type HttpRequestOptions } from '../http.js';
import { StandardChatDecoder } from '../stream-decoder.js';
import { classifyTransient, DEFAULT_RETRY_AFTER_CAP_MS, DEFAULT_RETRY_AFTER_MIN_MS, retryAfterFrom, sleep } from '../retry.js';
import {
    normalizeJsonSchema,
    stripUnsupportedFeatures,
    getJsonSchemaFromConfig,
    type JSONSchema,
} from '../structured-output.js';
import type {
    LLMClientOptions,
    LLMChatMessage,
    LLMChatResponse,
    ChatOptions,
    LLMToolDefinition,
    LLMToolCall,
    LLMContentPart,
    LLMTextContent,
    GooglePart,
    GoogleContent,
    GoogleRequest,
    GoogleResponse,
    GoogleFunctionDeclaration,
    TokenUsageInfo,
    AIModelApiType,
    DeepResearchOptions,
    DeepResearchResult,
    DeepResearchStep,
    DeepResearchEvent,
} from '../interfaces.js';
import type { DecodedEvent } from '../stream-decoder.js';
import type { Auditor } from '../auditor.js';
import type { EmbeddingBatchRequest, EmbeddingBatchResponse, EmbeddingTask } from '../embeddings.js';
import { LLMHttpError } from '../errors.js';
import {
    assertDecisionQuestions,
    DecisionContextLimitError,
    DecisionUnsupportedError,
    isDecisionContextLimit,
    type DecideOptions,
    type DecisionQuestions,
    type DecisionResult,
    type DecisionState,
} from '../decision.js';
import {
    GEMINI_DECISIONS_BASE,
    GEMINI_DECISIONS_URL,
    geminiDecisionRequest,
    parseGeminiDecisionResponse,
} from '../decision-protocols.js';

/** Gemini's `taskType` for each embedding task. */
const GEMINI_TASK_TYPES: Record<EmbeddingTask, string> = {
    query: 'RETRIEVAL_QUERY',
    document: 'RETRIEVAL_DOCUMENT',
    similarity: 'SEMANTIC_SIMILARITY',
    classification: 'CLASSIFICATION',
    clustering: 'CLUSTERING',
    code: 'CODE_RETRIEVAL_QUERY',
};

/** Gemini's function-calling mode for each tool choice. */
const GEMINI_TOOL_MODES = { auto: 'AUTO', required: 'ANY', none: 'NONE' } as const;

/** `generationConfig` names for the sampling parameters a caller may pass flat. */
const GENERATION_PARAMETERS: Readonly<Record<string, string>> = {
    temperature: 'temperature',
    maxOutputTokens: 'maxOutputTokens',
    max_output_tokens: 'maxOutputTokens',
    max_tokens: 'maxOutputTokens',
    topP: 'topP',
    top_p: 'topP',
    topK: 'topK',
    top_k: 'topK',
    stopSequences: 'stopSequences',
    stop: 'stopSequences',
    seed: 'seed',
    presencePenalty: 'presencePenalty',
    presence_penalty: 'presencePenalty',
    frequencyPenalty: 'frequencyPenalty',
    frequency_penalty: 'frequencyPenalty',
};

/** Keywords of the `Schema` type behind `FunctionDeclaration.parameters`. Any other one is an HTTP 400. */
const GEMINI_SCHEMA_KEYWORDS: ReadonlySet<string> = new Set([
    'type', 'format', 'title', 'description', 'nullable', 'enum', 'items', 'minItems', 'maxItems',
    'properties', 'required', 'minProperties', 'maxProperties', 'minimum', 'maximum', 'minLength',
    'maxLength', 'pattern', 'example', 'anyOf', 'propertyOrdering', 'default',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** True when `FunctionDeclaration.parameters` accepts this schema as it is. */
function fitsGeminiSchema(schema: unknown): boolean {
    if (!isRecord(schema)) return false;
    if (Object.keys(schema).some(key => !GEMINI_SCHEMA_KEYWORDS.has(key))) return false;
    const { type, format, properties, items, anyOf, enum: values } = schema;
    if (type !== undefined && typeof type !== 'string') return false;
    if (type === 'string' && format !== undefined && format !== 'enum' && format !== 'date-time') return false;
    if (values !== undefined) {
        if (type !== 'string' || !Array.isArray(values)) return false;
        if (values.some(value => typeof value !== 'string' || value === '')) return false;
    }
    if (type === 'array' && items === undefined) return false;
    if (items !== undefined && !fitsGeminiSchema(items)) return false;
    if (type === 'object' && (!isRecord(properties) || Object.keys(properties).length === 0)) return false;
    if (properties !== undefined && (!isRecord(properties) || !Object.values(properties).every(fitsGeminiSchema))) return false;
    return anyOf === undefined || (Array.isArray(anyOf) && anyOf.every(fitsGeminiSchema));
}

export interface GoogleClientOptions extends LLMClientOptions {
    /** Default inference tier; a per-call `serviceTier` wins. Gemini API only, ignored on Vertex AI. */
    serviceTier?: 'flex' | 'priority' | 'standard';
}

/** Gemini reports candidates and thinking separately. Normalize them to the
 * same inclusive output count used by the other transports. Cached prompt
 * tokens are already part of promptTokenCount. */
function googleUsage(meta: GoogleResponse['usageMetadata']): TokenUsageInfo | undefined {
    if (!meta) return undefined;
    const inputTokens = (meta.promptTokenCount ?? 0) + (meta.toolUsePromptTokenCount ?? 0);
    const outputTokens = (meta.candidatesTokenCount ?? 0) + (meta.thoughtsTokenCount ?? 0);
    return {
        inputTokens,
        outputTokens,
        totalTokens: meta.totalTokenCount ?? inputTokens + outputTokens,
        cachedTokens: meta.cachedContentTokenCount,
        reasoningTokens: meta.thoughtsTokenCount,
    };
}

export class GoogleClient extends BaseLLMClient {
    private isVertex: boolean;
    private apiVersion: string;
    private readonly defaultServiceTier: GoogleClientOptions['serviceTier'];

    constructor(options: GoogleClientOptions, auditor?: Auditor) {
        super(options, auditor);
        this.defaultServiceTier = options.serviceTier;
        this.isVertex = options.apiType === ('vertex' as AIModelApiType);
        // Vertex AI has no `v1beta`: its versions are `v1` and `v1beta1`.
        this.apiVersion = this.isVertex
            ? (options.apiVersion === 'v1beta' ? 'v1beta1' : 'v1')
            : (options.apiVersion ?? 'v1beta');
    }

    /**
     * The options of one call. Tool loops that keep the sampling parameters
     * apart call `chat(messages, parameters, options)`: the third argument wins,
     * and the flat parameters Gemini knows join `parameters`.
     */
    private resolveCallOptions(options?: ChatOptions, callOptions?: ChatOptions): ChatOptions | undefined {
        if (!callOptions) return options;
        const flat: Record<string, unknown> = {};
        for (const [key, value] of Object.entries(options ?? {})) {
            const name = Object.hasOwn(GENERATION_PARAMETERS, key) ? GENERATION_PARAMETERS[key] : undefined;
            if (!name || value === undefined) continue;
            flat[name] = name === 'stopSequences' && typeof value === 'string' ? [value] : value;
        }
        const given = Object.fromEntries(Object.entries(callOptions).filter(([, value]) => value !== undefined));
        return {
            ...options,
            ...given,
            parameters: { ...flat, ...options?.parameters, ...callOptions.parameters },
        };
    }

    private serviceTier(options?: ChatOptions): 'flex' | 'priority' | undefined {
        // Vertex AI's request has no tier field and rejects unknown ones.
        if (this.isVertex) return undefined;
        const tier = options?.serviceTier ?? this.defaultServiceTier;
        return tier === 'flex' || tier === 'priority' ? tier : undefined;
    }

    // ========================================================================
    // URL Building
    // ========================================================================

    /** The Vertex AI host of the region; `global` has no region prefix. */
    private vertexHost(): string {
        const region = this.options.region ?? 'us-central1';
        return region === 'global' ? 'https://aiplatform.googleapis.com' : `https://${region}-aiplatform.googleapis.com`;
    }

    /**
     * The model's resource URL. A configured `url` is the API base
     * (`…/v1beta`, or `…/publishers/google` on Vertex AI); one that already
     * names a model (`…/models/<id>`) is used as given.
     */
    private getModelUrl(model: string): string {
        const configured = this.options.url?.replace(/\/+$/, '');
        if (configured) return configured.includes('/models/') ? configured : `${configured}/models/${model}`;
        if (this.isVertex) {
            const region = this.options.region ?? 'us-central1';
            const project = this.options.projectId ?? '-';
            return `${this.vertexHost()}/${this.apiVersion}/projects/${project}/locations/${region}/publishers/google/models/${model}`;
        }
        return `https://generativelanguage.googleapis.com/${this.apiVersion}/models/${model}`;
    }

    private getChatUrl(model: string): string {
        return `${this.getModelUrl(model)}:generateContent`;
    }

    private getStreamUrl(model: string): string {
        return `${this.getModelUrl(model)}:streamGenerateContent?alt=sse`;
    }

    private getHeaders(): Record<string, string> {
        const headers: Record<string, string> = {
            'Content-Type': 'application/json',
        };
        // The key goes in a header, never in the URL, so it cannot surface in errors or logs.
        if (this.options.apiKey) {
            if (this.isVertex) headers['Authorization'] = `Bearer ${this.options.apiKey}`;
            else headers['x-goog-api-key'] = this.options.apiKey;
        }
        return headers;
    }

    // ========================================================================
    // Chat
    // ========================================================================

    async chat(
        messages: LLMChatMessage[],
        options?: ChatOptions,
        callOptions?: ChatOptions,
    ): Promise<LLMChatResponse> {
        // Structured output and tools can be used together: the request carries both, and
        // the Router skips validation when the response contains tool calls.
        const resolved = this.resolveCallOptions(options, callOptions);
        const model = resolved?.model ?? this.options.model;
        const url = this.getChatUrl(model);
        const body = this.buildRequestBody(messages, model, resolved);

        // Flex tier: increase timeout (Google recommends 600s+) and use retry logic
        const tier = this.serviceTier(resolved);
        const effectiveTimeout = tier === 'flex'
            ? Math.max(this.options.timeout ?? 60000, 600_000)
            : (this.options.timeout ?? 60000);

        const start = Date.now();
        this.auditor.record({
            timestamp: start,
            type: 'request',
            provider: this.isVertex ? 'vertex' : 'google',
            model,
        });

        const reqOptions = {
            method: 'POST' as const,
            headers: this.getHeaders(),
            body,
            timeout: effectiveTimeout,
            ...(resolved?.signal ? { signal: resolved.signal } : {}),
        };

        const response = tier === 'flex'
            ? await this.fetchWithFlexRetry<GoogleResponse>(url, reqOptions)
            : await httpRequest<GoogleResponse>(url, reqOptions);

        const result = this.parseGoogleResponse(response.data);

        // Surface the tier that actually served the request
        const resolvedTier = response.headers?.get('x-gemini-service-tier');
        if (resolvedTier) {
            result.serviceTier = resolvedTier.toLowerCase() as 'flex' | 'priority' | 'standard';
        }

        this.auditor.record({
            timestamp: Date.now(),
            type: 'response',
            provider: this.isVertex ? 'vertex' : 'google',
            model,
            duration: Date.now() - start,
            usage: result.usage,
        });

        return result;
    }

    // ========================================================================
    // Streaming
    // ========================================================================

    async *chatStream(
        messages: LLMChatMessage[],
        options?: ChatOptions,
        callOptions?: ChatOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        const resolved = this.resolveCallOptions(options, callOptions);
        const model = resolved?.model ?? this.options.model;
        const url = this.getStreamUrl(model);
        const body = this.buildRequestBody(messages, model, resolved);

        // Flex tier: increase timeout (Google recommends 600s+)
        const tier = this.serviceTier(resolved);
        const effectiveTimeout = tier === 'flex'
            ? Math.max(this.options.timeout ?? 120000, 600_000)
            : (this.options.timeout ?? 120000);

        const start = Date.now();
        this.auditor.record({
            timestamp: start,
            type: 'stream_start',
            provider: this.isVertex ? 'vertex' : 'google',
            model,
        });

        const decoder = new StandardChatDecoder(() => {});
        let metadata: GoogleResponse['usageMetadata'];
        const allToolCalls: LLMToolCall[] = [];

        const stream = httpStream(url, {
            method: 'POST',
            headers: this.getHeaders(),
            body,
            timeout: effectiveTimeout,
            ...(resolved?.signal ? { signal: resolved.signal } : {}),
        });

        // Google streams SSE with one JSON payload per event
        let reasoningBuffer = '';
        for await (const { data: payload } of parseSSE(stream)) {
            if (!payload || payload === '[DONE]') continue;
            let data: GoogleResponse;
            try {
                data = JSON.parse(payload) as GoogleResponse;
            } catch {
                continue; // Skip unparseable JSON
            }

            if (data.usageMetadata) {
                // SSE counts are cumulative snapshots. Keep fields omitted by
                // later frames, but never carry forward a stale request total.
                metadata = { ...metadata, ...data.usageMetadata, totalTokenCount: data.usageMetadata.totalTokenCount };
            }

            for (const part of data.candidates?.[0]?.content?.parts ?? []) {
                if (part.text) {
                    if (part.thought) {
                        reasoningBuffer += part.text;
                        yield { type: 'thinking', content: part.text };
                    } else {
                        decoder.push(part.text);
                        yield { type: 'text', content: part.text };
                    }
                }
                if (part.functionCall) {
                    const toolCall = this.convertFunctionCallToToolCall(
                        part.functionCall,
                        part.thoughtSignature,
                    );
                    allToolCalls.push(toolCall);
                    yield { type: 'tool_call', calls: [toolCall] };
                }
            }
        }

        decoder.flush();
        const usage = googleUsage(metadata);

        this.auditor.record({
            timestamp: Date.now(),
            type: 'stream_end',
            provider: this.isVertex ? 'vertex' : 'google',
            model,
            duration: Date.now() - start,
            usage,
        });

        return {
            message: {
                role: 'assistant',
                content: decoder.getCleanContent(),
                tool_calls: allToolCalls.length > 0 ? allToolCalls : undefined,
            },
            reasoning: reasoningBuffer || decoder.getReasoning(),
            usage,
            provider: this.isVertex ? 'vertex' : 'google',
        };
    }

    // ========================================================================
    // Deep Research (Gemini interactions API)
    // ========================================================================

    /** Deep Research is available via Google AI Studio only (not Vertex AI). */
    supportsDeepResearch(): boolean {
        return !this.isVertex;
    }

    private interactionsBase(): string {
        if (this.isVertex) {
            throw new Error('Deep Research is only available via Google AI Studio, not Vertex AI.');
        }
        return `https://generativelanguage.googleapis.com/${this.apiVersion}/interactions`;
    }

    private deepResearchHeaders(): Record<string, string> {
        return {
            'Content-Type': 'application/json',
            'x-goog-api-key': this.options.apiKey ?? '',
            'Api-Revision': '2026-05-20',
        };
    }

    private buildInteractionBody(input: string, opts: DeepResearchOptions, background: boolean): Record<string, unknown> {
        return {
            input,
            agent: opts.agent ?? 'deep-research-preview-04-2026',
            background,
            agent_config: {
                type: 'deep-research',
                thinking_summaries: opts.thinkingSummaries ?? 'auto',
            },
            ...(opts.tools?.length ? { tools: opts.tools.map(t => ({ type: t })) } : {}),
            ...(opts.previousInteractionId ? { previous_interaction_id: opts.previousInteractionId } : {}),
        };
    }

    private toDeepResearchResult(i: Record<string, unknown> | undefined): DeepResearchResult {
        const obj = i ?? {};
        const steps = obj['steps'] as DeepResearchStep[] | undefined;
        let report = (obj['output_text'] ?? obj['outputText'] ?? obj['output']) as string | undefined;
        // Some responses carry the final report only inside the steps' content
        // blocks (the last step is typically the answer) — concatenate text there.
        if (!report && Array.isArray(steps)) {
            const text = steps
                .flatMap(s => (Array.isArray(s.content) ? s.content : []))
                .map(c => (c && typeof c === 'object' && typeof (c as { text?: unknown }).text === 'string'
                    ? (c as { text: string }).text
                    : ''))
                .filter(Boolean)
                .join('\n\n');
            report = text || undefined;
        }
        return {
            id: (obj['id'] as string) ?? '',
            status: (obj['status'] as string) ?? 'in_progress',
            report,
            steps,
            error: obj['error'],
            raw: obj,
        };
    }

    /** httpRequest with small backoff retries — the preview interactions API is flaky (503s). */
    private async drRequest(
        url: string,
        init: HttpRequestOptions,
        retries = 3,
    ): Promise<Record<string, unknown>> {
        let lastErr: unknown;
        for (let attempt = 0; attempt <= retries; attempt++) {
            try {
                const res = await httpRequest<Record<string, unknown>>(url, init);
                return res.data;
            } catch (e) {
                lastErr = e;
                if (attempt < retries) await this.delay(1500 * (attempt + 1), init.signal);
            }
        }
        throw lastErr;
    }

    /**
     * Run an agentic Deep Research interaction: create it, then poll until it
     * completes/fails or the timeout elapses. Returns the final report + steps.
     */
    async deepResearch(input: string, opts: DeepResearchOptions = {}): Promise<DeepResearchResult> {
        const base = this.interactionsBase();
        const headers = this.deepResearchHeaders();
        const pollInterval = opts.pollIntervalMs ?? 5000;
        const deadline = Date.now() + (opts.timeoutMs ?? 600_000);

        let interaction = await this.drRequest(base, {
            method: 'POST',
            headers,
            body: this.buildInteractionBody(input, opts, true),
            timeout: this.options.timeout ?? 60_000,
            signal: opts.signal,
        });
        const id = interaction?.['id'] as string;
        if (!id) return this.toDeepResearchResult(interaction);

        while ((interaction?.['status'] ?? 'in_progress') === 'in_progress') {
            if (Date.now() > deadline) break;
            await this.delay(pollInterval, opts.signal);
            try {
                interaction = await this.drRequest(
                    `${base}/${id}`,
                    { method: 'GET', headers, timeout: this.options.timeout ?? 60_000, signal: opts.signal },
                    2,
                );
            } catch {
                // Tolerate transient errors during a long poll; keep trying until the deadline.
            }
        }
        return this.toDeepResearchResult(interaction);
    }

    /**
     * Stream a Deep Research interaction's intermediate updates (`step.delta`
     * thought/text/image events) and return the final result. Best-effort:
     * falls back to the created interaction object if the stream ends early.
     */
    async *deepResearchStream(
        input: string,
        opts: DeepResearchOptions = {},
    ): AsyncGenerator<DeepResearchEvent, DeepResearchResult, unknown> {
        const base = this.interactionsBase();
        const headers = this.deepResearchHeaders();
        // Streaming long-running research requires background:true AND stream:true
        // in the create body (per the Deep Research Interactions API docs).
        const stream = httpStream(base, {
            method: 'POST',
            headers,
            body: { ...this.buildInteractionBody(input, opts, true), stream: true },
            timeout: opts.timeoutMs ?? 600_000,
            signal: opts.signal,
        });

        let last: Record<string, unknown> | undefined;
        for await (const { data } of parseSSE(stream)) {
            if (!data || data === '[DONE]') continue;
            let parsed: Record<string, unknown>;
            try { parsed = JSON.parse(data) as Record<string, unknown>; } catch { continue; }
            last = parsed;
            const delta = (parsed['delta'] ?? (parsed['step'] as Record<string, unknown> | undefined)?.['delta']) as
                | Record<string, unknown> | undefined;
            if (delta) {
                const dtype = delta['type'] as string | undefined;
                if (dtype === 'thought') yield { type: 'thought', content: String(delta['text'] ?? delta['content'] ?? '') };
                else if (dtype === 'text') yield { type: 'text', content: String(delta['text'] ?? delta['content'] ?? '') };
                else if (dtype === 'image') yield { type: 'image', content: delta['image'] ?? delta['content'] };
            }
            if (typeof parsed['status'] === 'string') yield { type: 'status', status: parsed['status'] as string };
        }
        return this.toDeepResearchResult(last);
    }

    private delay(ms: number, signal?: AbortSignal): Promise<void> {
        return new Promise((resolve, reject) => {
            if (signal?.aborted) return reject(new Error('aborted'));
            const t = setTimeout(resolve, ms);
            signal?.addEventListener('abort', () => { clearTimeout(t); reject(new Error('aborted')); }, { once: true });
        });
    }

    // ========================================================================
    // Embeddings
    // ========================================================================

    async embed(text: string): Promise<number[]> {
        if (!this.isVertex) {
            const response = await this.requestEmbeddings({ texts: [text], titles: [undefined], truncate: true });
            return response.embeddings[0] ?? [];
        }
        return this.embedContent(text);
    }

    override async embedArray(texts: string[]): Promise<number[][]> {
        if (texts.length === 0) return [];
        if (this.isVertex) return Promise.all(texts.map(text => this.embedContent(text)));
        const response = await this.requestEmbeddings({ texts, titles: texts.map(() => undefined), truncate: true });
        return response.embeddings;
    }

    /**
     * Gemini API: `batchEmbedContents` with the task as `taskType`, the
     * document title as `title` (document task only) and `outputDimensionality`.
     * Vertex keeps one plain `embedContent` call per text.
     */
    protected override async requestEmbeddings(request: EmbeddingBatchRequest): Promise<EmbeddingBatchResponse> {
        if (this.isVertex) {
            return { embeddings: await Promise.all(request.texts.map(text => this.embedContent(text))) };
        }
        const model = `models/${this.options.model}`;
        const taskType = request.task ? GEMINI_TASK_TYPES[request.task] : undefined;
        const url = `https://generativelanguage.googleapis.com/${this.apiVersion}/${model}:batchEmbedContents`;
        const response = await httpRequest<{ embeddings?: Array<{ values?: number[] }> }>(url, {
            method: 'POST',
            headers: this.getHeaders(),
            body: {
                requests: request.texts.map((text, index) => {
                    const title = request.task === 'document' ? request.titles[index]?.trim() : undefined;
                    return {
                        model,
                        content: { parts: [{ text }] },
                        ...(taskType ? { taskType } : {}),
                        ...(title ? { title } : {}),
                        ...(request.dimensions ? { outputDimensionality: request.dimensions } : {}),
                    };
                }),
            },
            timeout: this.options.timeout ?? 30000,
            signal: request.signal,
        });
        const embeddings = response.data.embeddings;
        if (!Array.isArray(embeddings) || embeddings.some(item => !Array.isArray(item?.values))) {
            throw new Error('Gemini batchEmbedContents returned no embeddings');
        }
        return { embeddings: embeddings.map(item => item.values as number[]) };
    }

    protected override embeddingTasksAreNative(): boolean {
        return !this.isVertex;
    }

    /** Gemini accepts up to 100 requests per `batchEmbedContents` call. */
    protected override embeddingBatchLimit(): number {
        return 100;
    }

    private async embedContent(text: string): Promise<number[]> {
        const url = `${this.getModelUrl(this.options.model)}:embedContent`;
        const response = await httpRequest<{
            embedding: { values: number[] };
        }>(url, {
            method: 'POST',
            headers: this.getHeaders(),
            body: {
                content: {
                    parts: [{ text }],
                },
            },
            timeout: this.options.timeout ?? 30000,
        });
        return response.data.embedding.values;
    }

    // ========================================================================
    // Model Discovery
    // ========================================================================

    /**
     * Ask Gemini's decision model (`POST /v1beta/decisions`, e.g.
     * `gemini-decision-1`), translated to and from System One
     * (decision-protocols.ts). Gemini Developer API only: Vertex has no
     * decision endpoint.
     */
    override async decide<const Questions extends DecisionQuestions>(
        state: DecisionState,
        questions: Questions,
        options?: DecideOptions,
    ): Promise<DecisionResult<Questions>> {
        if (this.isVertex) throw new DecisionUnsupportedError('vertex');
        assertDecisionQuestions(questions);
        const model = options?.model ?? this.options.model;
        try {
            const response = await httpRequest<unknown>(GEMINI_DECISIONS_URL, {
                method: 'POST',
                headers: this.getHeaders(),
                body: geminiDecisionRequest(model, state, questions, options?.images ?? []),
                timeout: options?.timeout ?? this.options.timeout ?? 30000,
                ...(options?.signal ? { signal: options.signal } : {}),
                ...(options?.fetch ? { fetch: options.fetch } : {}),
            });
            return parseGeminiDecisionResponse(questions, response.data, GEMINI_DECISIONS_BASE, model);
        } catch (error) {
            if (error instanceof LLMHttpError && isDecisionContextLimit(error)) {
                throw new DecisionContextLimitError(error.status, error.body, error.url);
            }
            throw error;
        }
    }

    /**
     * Vertex AI lists Google's models on one route only,
     * `v1beta1/publishers/google/models`: no project or location in the path, and
     * no `v1`. The project goes in a header.
     */
    async getModels(): Promise<string[]> {
        try {
            if (this.isVertex) {
                const response = await httpRequest<{ publisherModels?: Array<{ name: string }> }>(
                    `${this.vertexHost()}/v1beta1/publishers/google/models?pageSize=300`,
                    {
                        headers: {
                            ...this.getHeaders(),
                            ...(this.options.projectId ? { 'x-goog-user-project': this.options.projectId } : {}),
                        },
                        timeout: 10000,
                    },
                );
                return (response.data.publisherModels ?? []).map(m => m.name.replace(/^publishers\/google\/models\//, ''));
            }
            const response = await httpRequest<{ models?: Array<{ name: string }> }>(
                `https://generativelanguage.googleapis.com/${this.apiVersion}/models?pageSize=1000`,
                { headers: this.getHeaders(), timeout: 10000 },
            );
            return (response.data.models ?? []).map(m => m.name.replace(/^models\//, ''));
        } catch {
            return [];
        }
    }

    // ========================================================================
    // Request Building
    // ========================================================================

    private buildRequestBody(
        messages: LLMChatMessage[],
        model: string,
        options?: ChatOptions,
    ): GoogleRequest {
        const isGemma = model.toLowerCase().includes('gemma');
        const { systemInstruction, contents } = this.convertToGoogleMessages(messages, isGemma);

        const tools = options?.tools ?? (Object.keys(this.toolRegistry).length > 0 ? this.getToolDefinitions() : undefined);

        const body: GoogleRequest = {
            contents,
            generationConfig: this.buildGenerationConfig(model, options),
        };

        // System instruction (Gemini supports it, Gemma doesn't)
        if (systemInstruction && !isGemma) {
            body.systemInstruction = {
                parts: [{ text: systemInstruction }],
            };
        }

        // Tools
        if (tools?.length) {
            body.tools = [{
                functionDeclarations: tools.map(t => this.convertToGoogleTool(t)),
            }];
        }

        if (tools?.length && options?.toolChoice) {
            body.toolConfig = { functionCallingConfig: { mode: GEMINI_TOOL_MODES[options.toolChoice] } };
        }

        // Inference tier (Flex / Priority)
        const tier = this.serviceTier(options);
        if (tier) body.service_tier = tier;

        return body;
    }

    private buildGenerationConfig(model: string, options?: ChatOptions): Record<string, unknown> {
        const config: Record<string, unknown> = {
            ...this.options.defaultParameters,
            ...options?.parameters,
        };
        if (options?.temperature !== undefined) config['temperature'] = options.temperature;
        if (options?.maxTokens !== undefined) config['maxOutputTokens'] = options.maxTokens;
        // Unified thinking flag → Gemini thinkingConfig. Per-call overrides model
        // config. Gemini 3 and later use `thinkingLevel`; 2.5/2.0 use `thinkingBudget`
        // (0 = off, -1 = dynamic). `includeThoughts` surfaces the reasoning text.
        // A user-supplied thinkingConfig (via parameters) is left untouched.
        const thinking = resolveThinking(options?.thinking, this.options.thinking);
        if (thinking && config['thinkingConfig'] === undefined) {
            if (usesGeminiThinkingLevel(model)) {
                const level = geminiThinkingLevel(model, thinking);
                config['thinkingConfig'] = {
                    ...(level ? { thinkingLevel: level } : {}),
                    ...(thinking.enabled ? { includeThoughts: true } : {}),
                };
            } else {
                config['thinkingConfig'] = thinking.enabled
                    ? { thinkingBudget: geminiThinkingBudget(thinking.level), includeThoughts: true }
                    : { thinkingBudget: 0 };
            }
        }

        // Structured output: add responseMimeType and responseSchema
        const schemaOptions = this.extractSchemaOptions(options);
        if (schemaOptions) {
            config['responseMimeType'] = 'application/json';

            // Convert schema to Google-compatible format
            let jsonSchema: JSONSchema;
            if (schemaOptions.jsonSchema) {
                jsonSchema = normalizeJsonSchema(schemaOptions.jsonSchema);
            } else if (schemaOptions.schemaConfig) {
                jsonSchema = getJsonSchemaFromConfig(schemaOptions.schemaConfig);
            } else {
                throw new Error('Either schemaConfig or jsonSchema must be provided');
            }

            // Strip unsupported features for Google
            const googleSchema = stripUnsupportedFeatures(jsonSchema, 'google');
            config['responseSchema'] = googleSchema;
        }

        return config;
    }

    // ========================================================================
    // Message Conversion
    // ========================================================================

    private convertToGoogleMessages(
        messages: LLMChatMessage[],
        isGemma: boolean,
    ): { systemInstruction?: string; contents: GoogleContent[] } {
        let systemInstruction: string | undefined;
        const contents: GoogleContent[] = [];
        // Gemini matches a tool result to its call by function name, not by call id.
        const toolNames = new Map<string, string>();
        // Results of one model turn belong in one content: Gemini rejects a turn whose
        // functionResponse parts do not add up to its functionCall parts.
        let toolResults: GooglePart[] | undefined;

        for (const msg of messages) {
            if (msg.role !== 'tool') toolResults = undefined;
            if (msg.role === 'system') {
                if (isGemma) {
                    // Gemma: prepend system message to first user message
                    systemInstruction = typeof msg.content === 'string'
                        ? msg.content
                        : msg.content.filter((p): p is LLMTextContent => p.type === 'text').map(p => p.text).join('');
                } else {
                    systemInstruction = typeof msg.content === 'string'
                        ? msg.content
                        : msg.content.filter((p): p is LLMTextContent => p.type === 'text').map(p => p.text).join('');
                }
                continue;
            }

            if (msg.role === 'tool') {
                // Convert tool result to Google functionResponse
                let result: unknown = msg.content;
                if (typeof result === 'string') {
                    try {
                        result = JSON.parse(result);
                    } catch {
                        // Plain text stays text
                    }
                }
                const callId = msg.tool_call_id;
                const part: GooglePart = {
                    functionResponse: {
                        name: callId ? toolNames.get(callId) ?? callId : 'unknown',
                        // `response` must be an object: a list, number or string is an HTTP 400.
                        response: isRecord(result) ? result : { result },
                    },
                };
                if (toolResults) {
                    toolResults.push(part);
                } else {
                    toolResults = [part];
                    contents.push({ role: 'user', parts: toolResults });
                }
                continue;
            }

            if (msg.role === 'assistant') {
                const parts: GooglePart[] = [];
                const textContent = typeof msg.content === 'string' ? msg.content : '';
                if (textContent) parts.push({ text: textContent });

                // Convert tool calls to functionCall parts
                if (msg.tool_calls) {
                    for (const tc of msg.tool_calls) {
                        toolNames.set(tc.id, tc.function.name);
                        const part: GooglePart = {
                            functionCall: {
                                name: tc.function.name,
                                args: this.parseToolArguments(tc.function.arguments),
                            },
                        };
                        // Echo thought signature back (required by Gemini 3.x)
                        if (tc.thoughtSignature) {
                            part.thoughtSignature = tc.thoughtSignature;
                        }
                        parts.push(part);
                    }
                }

                contents.push({ role: 'model', parts });
                continue;
            }

            // User messages
            const parts = this.convertContentToGoogleParts(msg.content);

            // Gemma: prepend system instruction to first user message
            if (isGemma && systemInstruction && contents.length === 0) {
                const systemParts = [{ text: `[System Instructions]\n${systemInstruction}\n\n[User Message]\n` }];
                contents.push({
                    role: 'user',
                    parts: [...systemParts, ...parts],
                });
                systemInstruction = undefined; // Consumed
            } else {
                contents.push({ role: 'user', parts });
            }
        }

        return { systemInstruction, contents };
    }

    private convertContentToGoogleParts(content: string | LLMContentPart[]): GooglePart[] {
        if (typeof content === 'string') {
            return [{ text: content }];
        }

        return content.map(part => {
            if (part.type === 'text') {
                return { text: part.text };
            }
            if (part.type === 'audio') {
                return {
                    inlineData: {
                        mimeType: part.audio.mimeType,
                        data: part.audio.data,
                    },
                };
            }
            // Image content
            const url = part.image_url.url;
            if (url.startsWith('data:')) {
                const match = url.match(/^data:([^;]+);base64,(.+)$/);
                if (match) {
                    return {
                        inlineData: {
                            mimeType: match[1]!,
                            data: match[2]!,
                        },
                    };
                }
            }
            // For regular URLs, try inline data format
            return { text: `[Image: ${url}]` };
        });
    }

    // ========================================================================
    // Tool Conversion
    // ========================================================================

    private convertToGoogleTool(tool: LLMToolDefinition): GoogleFunctionDeclaration {
        const { name, description, parameters } = tool.function;
        const properties = parameters?.properties ?? {};
        // A function without arguments declares none: an object schema needs at least one property.
        if (Object.keys(properties).length === 0) return { name, description };
        // One keyword outside Gemini's subset fails the whole request, so such a schema
        // goes through the field that takes standard JSON Schema.
        if (!Object.values(properties).every(fitsGeminiSchema)) {
            return { name, description, parametersJsonSchema: { ...parameters, type: 'object', properties } };
        }
        return { name, description, parameters: { type: 'object', properties, required: parameters.required } };
    }

    private convertFunctionCallToToolCall(
        fc: { name?: string; args?: Record<string, unknown> },
        thoughtSignature?: string,
    ): LLMToolCall {
        const toolCall: LLMToolCall = {
            id: this.generateToolCallId(),
            type: 'function',
            function: {
                name: fc.name || '',
                arguments: JSON.stringify(fc.args ?? {}),
            },
        };
        if (thoughtSignature) {
            toolCall.thoughtSignature = thoughtSignature;
        }
        return toolCall;
    }

    private parseToolArguments(args: string | Record<string, unknown> | undefined): Record<string, unknown> {
        if (typeof args !== 'string') {
            return args ?? {};
        }
        if (args.length === 0) {
            return {};
        }
        try {
            const parsed = JSON.parse(args) as unknown;
            return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
                ? parsed as Record<string, unknown>
                : {};
        } catch {
            return {};
        }
    }

    // ========================================================================
    // Response Parsing
    // ========================================================================

    private parseGoogleResponse(data: GoogleResponse): LLMChatResponse {
        const parts = data.candidates?.[0]?.content?.parts ?? [];
        let textContent = '';
        let reasoningText = '';
        const toolCalls: LLMToolCall[] = [];

        for (const part of parts) {
            if (part.text) {
                // Thought summaries (includeThoughts) carry the reasoning trace;
                // keep them out of `content` and surface them as `reasoning`.
                if (part.thought) reasoningText += part.text;
                else textContent += part.text;
            }
            if (part.functionCall) {
                toolCalls.push(this.convertFunctionCallToToolCall(
                    part.functionCall,
                    part.thoughtSignature,
                ));
            }
        }

        return {
            message: {
                role: 'assistant',
                content: textContent,
                tool_calls: toolCalls.length > 0 ? toolCalls : undefined,
            },
            reasoning: reasoningText || undefined,
            usage: googleUsage(data.usageMetadata),
            provider: this.isVertex ? 'vertex' : 'google',
        };
    }

    // ========================================================================
    // Flex Retry Logic
    // ========================================================================

    /** First Flex retry wait, doubled each time (5s → 10s → 20s, as Google recommends). */
    protected flexRetryBaseMs = 5000;

    /**
     * Retry HTTP requests for the Flex tier on a rate limit or a provider
     * failure, as {@link classifyTransient} decides (429, 408, 500, 502, 503,
     * 504, …). Waits what Google asked for (`Retry-After`, `"retryDelay"`) when
     * it said, up to a minute; otherwise exponential backoff from
     * {@link flexRetryBaseMs}. A longer requested wait is not retried early.
     */
    private async fetchWithFlexRetry<T>(
        url: string,
        reqOptions: { method: 'POST'; headers: Record<string, string>; body: unknown; timeout: number; signal?: AbortSignal },
        maxRetries = 3,
    ): Promise<import('../http.js').HttpResponse<T>> {
        for (let attempt = 0; attempt < maxRetries; attempt++) {
            try {
                return await httpRequest<T>(url, reqOptions);
            } catch (error) {
                const failure = classifyTransient(error);
                const retryable = failure.kind === 'rate_limited' || failure.kind === 'provider_error';
                if (!retryable || attempt >= maxRetries - 1) throw error;
                const asked = retryAfterFrom(error);
                if (asked !== undefined && asked > DEFAULT_RETRY_AFTER_CAP_MS) throw error;
                const delay = asked !== undefined
                    ? Math.max(asked, DEFAULT_RETRY_AFTER_MIN_MS)
                    : this.flexRetryBaseMs * (2 ** attempt);
                await sleep(delay, reqOptions.signal);
            }
        }
        throw new Error('Unreachable');
    }

}
