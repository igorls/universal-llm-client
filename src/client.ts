/**
 * Universal LLM Client v3 — Base LLM Client
 *
 * Abstract base class for all LLM providers.
 * Handles tool registration, execution, and the autonomous
 * multi-turn tool execution loop.
 */

import type {
    LLMClientOptions,
    LLMChatMessage,
    LLMChatResponse,
    LLMToolDefinition,
    LLMToolCall,
    LLMFunction,
    ToolRegistry,
    ToolHandler,
    ToolExecutionResult,
    ChatOptions,
    ModelMetadata,
} from './interfaces.js';
import {
    StructuredOutputError,
    type StructuredOutputOptions,
    type SchemaConfig,
} from './structured-output.js';
import type { DecodedEvent } from './stream-decoder.js';
import type { Auditor } from './auditor.js';
import { NoopAuditor } from './auditor.js';
import { coerceAndValidateToolArgs } from './tool-arg-coercion.js';
import {
    formatEmbeddingInput,
    promptFormatApplies,
    resolveEmbeddingPromptFormat,
    toEmbeddingInputs,
    truncateEmbedding,
    type EmbeddingBatchRequest,
    type EmbeddingBatchResponse,
    type EmbeddingInput,
    type EmbeddingResult,
    type EmbedOptions,
} from './embeddings.js';
import {
    DecisionUnsupportedError,
    type DecideOptions,
    type DecisionQuestions,
    type DecisionResult,
    type DecisionState,
} from './decision.js';

/**
 * Context length reported when neither config nor the endpoint gives one
 * (`contextLengthSource: 'assumed'`). Deliberately small, so a caller that
 * budgets against it trims too much rather than overflowing the window.
 */
export const ASSUMED_CONTEXT_LENGTH = 8192;

// ============================================================================
// Abstract Base Client
// ============================================================================

export abstract class BaseLLMClient {
    protected options: LLMClientOptions;
    protected toolRegistry: ToolRegistry = {};
    protected auditor: Auditor;
    protected debug: boolean;

    constructor(options: LLMClientOptions, auditor?: Auditor) {
        this.options = options;
        this.auditor = auditor ?? new NoopAuditor();
        this.debug = options.debug ?? false;
    }

    // ========================================================================
    // Abstract Methods (implemented by providers)
    // ========================================================================

    /** Send a chat request and get a response */
    abstract chat(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): Promise<LLMChatResponse>;

    /** Stream a chat response as decoded events */
    abstract chatStream(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>;

    /** Get available models */
    abstract getModels(): Promise<string[]>;

    /** Generate embeddings for text */
    abstract embed(text: string): Promise<number[]>;

    /** Generate embeddings for multiple texts */
    async embedArray(texts: string[]): Promise<number[][]> {
        return Promise.all(texts.map(t => this.embed(t)));
    }

    /**
     * Embed many inputs for a task. Applies the prompt format (unless the
     * protocol takes the task natively), splits the inputs into batches, asks
     * for `dimensions` where the server accepts it, and cuts longer vectors to
     * that size. Vectors come back in input order, one per input; a server that
     * returns a different count fails the call.
     */
    async embedMany(
        inputs: readonly (string | EmbeddingInput)[],
        options: EmbedOptions = {},
    ): Promise<EmbeddingResult> {
        return this.collectEmbeddings(inputs, options, vector =>
            Array.isArray(vector) ? vector : Array.from(vector),
        );
    }

    /** As embedMany(), with typed vectors suitable for a vector store. */
    async embedManyFloat32(
        inputs: readonly (string | EmbeddingInput)[],
        options: EmbedOptions = {},
    ): Promise<EmbeddingResult<Float32Array>> {
        return this.collectEmbeddings(inputs, options, vector =>
            vector instanceof Float32Array ? vector : new Float32Array(vector),
        );
    }

    private async collectEmbeddings<Vector extends number[] | Float32Array>(
        inputs: readonly (string | EmbeddingInput)[],
        options: EmbedOptions,
        convert: (vector: number[] | Float32Array) => Vector,
    ): Promise<EmbeddingResult<Vector>> {
        const items = toEmbeddingInputs(inputs);
        const task = options.task;
        const format = resolveEmbeddingPromptFormat(options.promptFormat ?? this.options.embeddingPromptFormat);
        const formatted = !this.embeddingTasksAreNative() && promptFormatApplies(format, task);
        const texts = items.map(item => (formatted ? formatEmbeddingInput(item, task, format) : item.text));
        const titles = items.map(item => item.title);
        const dimensions = options.dimensions ?? this.options.embeddingDimensions;
        const batchSize = Math.max(1, Math.floor(options.batchSize ?? this.embeddingBatchLimit()));

        const embeddings: Vector[] = [];
        let model: string | undefined;
        let inputTokens: number | undefined;
        for (let start = 0; start < texts.length; start += batchSize) {
            const batch = texts.slice(start, start + batchSize);
            const response = await this.requestEmbeddings({
                texts: batch,
                titles: titles.slice(start, start + batchSize),
                task,
                dimensions,
                encodingFormat: options.encodingFormat,
                truncate: options.truncate ?? true,
                keepAlive: options.keepAlive,
                signal: options.signal,
            });
            if (response.embeddings.length !== batch.length) {
                throw new Error(
                    `Embedding server returned ${response.embeddings.length} vectors for ${batch.length} inputs`,
                );
            }
            for (const vector of response.embeddings) {
                const sized = dimensions && vector.length > dimensions ? truncateEmbedding(vector, dimensions) : vector;
                embeddings.push(convert(sized));
            }
            model ??= response.model;
            if (response.inputTokens !== undefined) inputTokens = (inputTokens ?? 0) + response.inputTokens;
        }

        return {
            embeddings,
            model: model ?? this.options.model,
            dimensions: embeddings[0]?.length ?? 0,
            promptFormat: formatted ? format.id : 'none',
            ...(task ? { task } : {}),
            ...(inputTokens !== undefined ? { inputTokens } : {}),
        };
    }

    /**
     * Send one batch of already-formatted texts. Protocols override this with
     * their batched endpoint; the default embeds the texts through `embedArray`
     * and ignores the request options.
     */
    protected async requestEmbeddings(request: EmbeddingBatchRequest): Promise<EmbeddingBatchResponse<number[] | Float32Array>> {
        return { embeddings: await this.embedArray(request.texts) };
    }

    /** True when the protocol takes the task itself, so no prompt format is applied. */
    protected embeddingTasksAreNative(): boolean {
        return false;
    }

    /** Inputs per batch when the caller sets none. */
    protected embeddingBatchLimit(): number {
        return 64;
    }

    /**
     * Answer typed questions about a state (the System One protocol,
     * `POST /v1/systemone`). Implemented by the protocols that have the
     * endpoint; the others reject, and a router moves on to the next provider.
     */
    async decide<const Questions extends DecisionQuestions>(
        _state: DecisionState,
        _questions: Questions,
        _options?: DecideOptions,
    ): Promise<DecisionResult<Questions>> {
        throw new DecisionUnsupportedError(String(this.options.apiType ?? 'configured'));
    }

    /**
     * Get metadata about a model (context length, architecture, etc.)
     * Override per-provider for accurate data.
     *
     * Each value resolves in the order declared, endpoint, inferred, assumed
     * (see `ModelMetadataSource`). This base knows no endpoint, so it reports
     * the declared values or the conservative default.
     */
    async getModelInfo(modelName?: string): Promise<ModelMetadata> {
        return this.withDeclaredModelInfo(
            { contextLength: ASSUMED_CONTEXT_LENGTH, contextLengthSource: 'assumed' },
            modelName,
        );
    }

    /**
     * `info` with the configured `contextLength` and `capabilities` laid over
     * it, each marked `declared`. Config describes the configured model only,
     * so a lookup for another model name gets `info` unchanged.
     */
    protected withDeclaredModelInfo(info: ModelMetadata, modelName?: string): ModelMetadata {
        if (!this.describesConfiguredModel(modelName)) return info;
        const { contextLength, capabilities } = this.options;
        const declared: ModelMetadata = { ...info };
        if (contextLength !== undefined) {
            declared.contextLength = contextLength;
            declared.contextLengthSource = 'declared';
        }
        if (capabilities !== undefined) {
            declared.capabilities = [...capabilities];
            declared.capabilitiesSource = 'declared';
        }
        return declared;
    }

    /** True when config declares both values, so nothing needs to be asked of the endpoint. */
    protected declaresModelInfo(modelName?: string): boolean {
        return this.describesConfiguredModel(modelName)
            && this.options.contextLength !== undefined
            && this.options.capabilities !== undefined;
    }

    private describesConfiguredModel(modelName: string | undefined): boolean {
        return modelName === undefined || modelName === this.options.model;
    }

    // ========================================================================
    // Tool Registration
    // ========================================================================

    /**
     * Sanitize tool name for LLM compatibility.
     * LLM APIs require function names matching [a-zA-Z0-9_-].
     * Module-prefixed names like "@core/computer:list_windows" are cleaned.
     */
    private sanitizeToolName(name: string): string {
        return name
            .replace(/^@[^:]+:/, '')           // Strip module prefix
            .replace(/[^a-zA-Z0-9_-]/g, '_')   // Replace illegal chars
            .replace(/_+/g, '_')               // Collapse
            .replace(/^_|_$/g, '');            // Trim
    }

    /** Register a tool/function callable by the model */
    registerTool(
        name: string,
        description: string,
        parameters: LLMFunction['parameters'],
        handler: ToolHandler,
    ): void {
        const safeName = this.sanitizeToolName(name);
        this.toolRegistry[name] = {
            definition: { name: safeName, description, parameters },
            handler,
        };
        // Index by sanitized name for reverse lookup
        if (safeName !== name && !this.toolRegistry[safeName]) {
            this.toolRegistry[safeName] = this.toolRegistry[name]!;
        }
        this.debugLog(`Registered tool: ${name} (LLM name: ${safeName})`);
    }

    /** Register multiple tools at once */
    registerTools(
        tools: Array<{
            name: string;
            description: string;
            parameters: LLMFunction['parameters'];
            handler: ToolHandler;
        }>,
    ): void {
        for (const tool of tools) {
            this.registerTool(tool.name, tool.description, tool.parameters, tool.handler);
        }
    }

    /** Get all registered tool definitions (deduplicated by sanitized name) */
    getToolDefinitions(): LLMToolDefinition[] {
        const seen = new Set<string>();
        const defs: LLMToolDefinition[] = [];
        for (const { definition } of Object.values(this.toolRegistry)) {
            if (seen.has(definition.name)) continue;
            seen.add(definition.name);
            defs.push({ type: 'function' as const, function: definition });
        }
        return defs;
    }

    // ========================================================================
    // Tool Execution
    // ========================================================================

    /** Execute a single tool call with fuzzy name matching */
    async executeTool(toolCall: LLMToolCall): Promise<ToolExecutionResult> {
        const toolName = toolCall.function.name;
        const start = Date.now();
        let tool = this.toolRegistry[toolName];

        // Fuzzy lookup: try suffix match (LLM stripped module prefix)
        if (!tool) {
            const entries = Object.entries(this.toolRegistry);
            const bySuffix = entries.find(([k]) => k.endsWith(`:${toolName}`));
            if (bySuffix) {
                tool = bySuffix[1];
                this.debugLog(`Fuzzy tool match: "${toolName}" → "${bySuffix[0]}"`);
            }

            // Try prefix match: if only one tool in that module, use it
            if (!tool) {
                const byPrefix = entries.filter(([k]) => k.startsWith(`${toolName}:`));
                if (byPrefix.length === 1) {
                    tool = byPrefix[0]![1];
                    this.debugLog(`Fuzzy tool match (single): "${toolName}" → "${byPrefix[0]![0]}"`);
                }
            }
        }

        if (!tool) {
            const result: ToolExecutionResult = {
                tool_call_id: toolCall.id,
                output: null,
                error: `Unknown tool: ${toolName}`,
                duration: Date.now() - start,
            };
            this.auditor.record({
                timestamp: Date.now(),
                type: 'tool_result',
                toolExecution: result,
                error: result.error,
            });
            return result;
        }

        this.auditor.record({
            timestamp: Date.now(),
            type: 'tool_call',
            metadata: { toolName, arguments: toolCall.function.arguments },
        });

        try {
            // Coerce small-model near-misses (string→number, scalar→array, …)
            // and, on an unrecoverable arg error, hand the model a
            // self-correcting message instead of running the handler blind.
            const coercion = coerceAndValidateToolArgs(
                toolCall.function.arguments,
                tool.definition.parameters,
                tool.definition.name,
            );
            if (coercion.error) {
                const result: ToolExecutionResult = {
                    tool_call_id: toolCall.id,
                    output: null,
                    error: coercion.error,
                    duration: Date.now() - start,
                };
                this.auditor.record({
                    timestamp: Date.now(),
                    type: 'tool_result',
                    toolExecution: result,
                    error: result.error,
                });
                return result;
            }
            const output = await tool.handler(coercion.args);
            const result: ToolExecutionResult = {
                tool_call_id: toolCall.id,
                output,
                duration: Date.now() - start,
            };
            this.auditor.record({
                timestamp: Date.now(),
                type: 'tool_result',
                toolExecution: result,
            });
            return result;
        } catch (error) {
            const result: ToolExecutionResult = {
                tool_call_id: toolCall.id,
                output: null,
                error: error instanceof Error ? error.message : String(error),
                duration: Date.now() - start,
            };
            this.auditor.record({
                timestamp: Date.now(),
                type: 'tool_result',
                toolExecution: result,
                error: result.error,
            });
            return result;
        }
    }

    /** Execute multiple tool calls in parallel */
    async executeTools(toolCalls: LLMToolCall[]): Promise<ToolExecutionResult[]> {
        return Promise.all(toolCalls.map(tc => this.executeTool(tc)));
    }

    // ========================================================================
    // Chat with Tools (multi-turn autonomous loop)
    // ========================================================================

    /**
     * Chat with automatic tool execution.
     * Continues until the model stops calling tools or max iterations reached.
     * Returns the complete execution trace in `toolExecutions`.
     */
    async chatWithTools(
        messages: LLMChatMessage[],
        options?: ChatOptions & { maxIterations?: number },
    ): Promise<LLMChatResponse> {
        const maxIterations = options?.maxIterations ?? 10;
        const conversationMessages = [...messages];
        const allToolExecutions: ToolExecutionResult[] = [];
        let iterations = 0;

        while (iterations < maxIterations) {
            const response = await this.chat(conversationMessages, {
                ...options,
                tools: this.getToolDefinitions(),
            });

            // If no tool calls, return with full trace
            if (!response.message.tool_calls?.length) {
                return {
                    ...response,
                    toolExecutions: allToolExecutions.length > 0 ? allToolExecutions : undefined,
                };
            }

            // Add assistant message with tool calls
            conversationMessages.push(response.message);

            // Execute tools in parallel
            const toolResults = await this.executeTools(response.message.tool_calls);
            allToolExecutions.push(...toolResults);

            // Add tool results as messages. A failed call must feed its ERROR
            // back to the model (not the bare `null` output) — otherwise a small
            // model that malforms a call gets "null" and cannot self-correct.
            for (const result of toolResults) {
                const content = result.error
                    ? (result.output == null
                        ? result.error
                        : `${result.error}\n${typeof result.output === 'string' ? result.output : JSON.stringify(result.output)}`)
                    : typeof result.output === 'string'
                        ? result.output
                        : JSON.stringify(result.output);
                conversationMessages.push({
                    role: 'tool',
                    content,
                    tool_call_id: result.tool_call_id,
                });
            }

            iterations++;
        }

        // Max iterations — final call without tools
        const finalResponse = await this.chat(conversationMessages);
        return {
            ...finalResponse,
            toolExecutions: allToolExecutions,
        };
    }

    // ========================================================================
    // Helpers
    // ========================================================================

    /** Set the model name at runtime */
    setModel(modelName: string): void {
        this.options.model = modelName;
        this.debugLog(`Model switched to: ${modelName}`);
    }

    /** Get the current model name */
    get model(): string {
        return this.options.model;
    }

    /** Get the base URL */
    get url(): string {
        return this.options.url;
    }

    /** Set the auditor instance */
    setAuditor(auditor: Auditor): void {
        this.auditor = auditor;
    }

    protected debugLog(message: string, data?: unknown): void {
        if (this.debug) {
            console.log(`[LLM:${this.options.model}] ${message}`, data ?? '');
        }
    }

    /**
     * Generate a unique ID for tool calls when the provider doesn't provide one.
     */
    protected generateToolCallId(): string {
        return `call_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
    }

    // ========================================================================
    // Structured Output Helpers (shared across all providers)
    // ========================================================================

    /**
     * Extract schema options from ChatOptions.
     * Returns null if no schema is provided.
     * Returns a SchemaConfig if a schema was found.
     */
    protected extractSchemaOptions(options?: ChatOptions): (StructuredOutputOptions<unknown> & { schemaConfig: SchemaConfig<unknown> }) | null {
        if (!options) return null;

        if (options.schema) {
            return {
                schemaConfig: options.schema,
                name: options.schemaName,
                description: options.schemaDescription,
            };
        }

        if (options.jsonSchema) {
            // Raw JSON Schema without validation
            const config: SchemaConfig<unknown> = {
                jsonSchema: options.jsonSchema,
            };
            return {
                schemaConfig: config,
                name: options.schemaName,
                description: options.schemaDescription,
            };
        }

        return null;
    }

    /**
     * Validate structured response using a SchemaConfig.
     * Throws StructuredOutputError on failure.
     */
    protected validateStructuredResponse(content: string, config: SchemaConfig<unknown>): void {
        if (!content) {
            throw new StructuredOutputError(
                'Empty response from LLM',
                { rawOutput: content },
            );
        }

        let parsed: unknown;
        try {
            parsed = JSON.parse(content);
        } catch (error) {
            const syntaxError = error instanceof SyntaxError
                ? error
                : new SyntaxError(String(error));
            throw new StructuredOutputError(
                `Failed to parse JSON: ${syntaxError.message}`,
                { rawOutput: content, cause: syntaxError },
            );
        }

        if (config.validate) {
            try {
                config.validate(parsed);
            } catch (error) {
                const validationError = error instanceof Error ? error : new Error(String(error));
                throw new StructuredOutputError(
                    `Validation failed: ${validationError.message}`,
                    { rawOutput: content, cause: validationError },
                );
            }
        }
    }
}
