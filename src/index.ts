/**
 * Universal LLM Client v3
 *
 * A universal LLM client with transparent provider failover,
 * streaming tool execution, pluggable reasoning, and native observability.
 *
 * @module universal-llm-client
 */

// ============================================================================
// Public API — The Universal Client
// ============================================================================

export { AIModel } from './ai-model.js';
export {
    normalizeOllamaBaseUrl,
    ollamaAuthHeaders,
    ollamaRequestOptions,
    checkOllamaHealth,
    ollamaModelDetails,
} from './providers/ollama-endpoint.js';
export { checkOpenRouterKey, OPENROUTER_BASE_URL, type OpenRouterKeyCheck } from './providers/openrouter.js';
export {
    shouldOmitResponseFormatWire,
    inferOpenAICompatCapabilities,
    isGemmaModelId,
    applyGemmaDualModeRequestDefaults,
    isQwen3ModelId,
    isQwen36PlusModelId,
    isQwen4ModelId,
    isServedModelAlias,
    applyQwenRequestDefaults,
    isMuseGlimmerModelId,
    applyMuseRequestDefaults,
} from './providers/openai.js';

// Responses API transport (ChatGPT backend / api.openai.com /responses).
// Separate from the chat/completions client above — different wire format.
export { ResponsesClient, parseModelVariant } from './providers/openai-responses.js';
export { OPENAI_SERVICE_TIERS, type OpenAIServiceTier, type ServiceTier, type OpenAIResponsesTransport } from './interfaces.js';
export type { ResponsesWebSocketFactory } from './providers/responses-websocket.js';
export type {
    ResponsesAuth,
    ResponsesClientOptions,
    ReasoningEffort,
    ReasoningSummary,
    TextVerbosity,
} from './providers/openai-responses.js';

// Router status/telemetry types (returned by AIModel.getProviderStatus/getPoolStatus)
export type { ProviderStatus, PoolStatus, RouteOptions } from './router.js';
export {
    resetEndpointHealth,
    type ConnectivityProbe,
    type EndpointAvailability,
} from './endpoint-health.js';

// ============================================================================
// Types & Interfaces
// ============================================================================

export {
    // Enums
    AIModelApiType,
    AIModelType,
    // Config
    type AIModelConfig,
    type ProviderConfig,
    type LLMClientOptions,
    // Messages
    type LLMChatMessage,
    type LLMMessageContent,
    type LLMContentPart,
    type LLMTextContent,
    type LLMImageContent,
    type LLMAudioContent,
    // Responses
    type LLMChatResponse,
    type TokenUsageInfo,
    // Tools
    type LLMToolCall,
    type LLMToolDefinition,
    type LLMFunction,
    type ToolHandler,
    type ToolExecutionResult,
    type ToolRegistry,
    type ToolRegistryEntry,
    // Options
    type ChatOptions,
    type ResponseFormat,
    type OutputOptions,
    // Thinking / reasoning
    type ThinkingLevel,
    type PersistentReasoning,
    // Deep Research (Gemini)
    type DeepResearchOptions,
    type DeepResearchResult,
    type DeepResearchStep,
    type DeepResearchEvent,
    // Model info
    type ModelMetadata,
    type ModelMetadataSource,
    // Helpers
    textContent,
    imageContent,
    multimodalMessage,
    extractTextContent,
    hasImages,
    audioContent,
    hasAudio,
} from './interfaces.js';

// ============================================================================
// Embeddings
// ============================================================================

export {
    EMBEDDING_PROMPT_FORMATS,
    formatEmbeddingInput,
    normalizeEmbedding,
    resolveEmbeddingPromptFormat,
    truncateEmbedding,
    type EmbeddingInput,
    type EmbeddingPromptFormat,
    type EmbeddingPromptFormatName,
    type EmbeddingResult,
    type EmbeddingTask,
    type EmbedOptions,
} from './embeddings.js';

// ============================================================================
// Observability
// ============================================================================

export {
    type Auditor,
    type AuditEvent,
    type AuditEventType,
    NoopAuditor,
    ConsoleAuditor,
    BufferedAuditor,
} from './auditor.js';

// ============================================================================
// Stream Decoding
// ============================================================================

export {
    type StreamDecoder,
    type DecodedEvent,
    type DecoderCallback,
    type DecoderType,
    type DecoderOptions,
    type DecoderFactory,
    createDecoder,
    registerDecoder,
    getRegisteredDecoders,
    PassthroughDecoder,
    StandardChatDecoder,
    InterleavedReasoningDecoder,
} from './stream-decoder.js';

export {
    StreamLoopGuard,
    collapseRepeatedRuns,
    collapseRepeatsInToolArguments,
    stripRepeatedTail,
    type StreamLoopGuardOptions,
    type LoopDetection,
} from './stream-guard.js';

// ============================================================================
// Tool Utilities
// ============================================================================

export {
    ToolBuilder,
    ToolExecutor,
    createTimeTool,
    createRandomNumberTool,
} from './tools.js';

export {
    coerceAndValidateToolArgs,
    parseToolArguments,
    type ToolParameterSchema,
    type ToolArgCoercionResult,
} from './tool-arg-coercion.js';

// ============================================================================
// HTTP Utilities (for advanced use cases)
// ============================================================================

export {
    httpRequest,
    httpStream,
    parseNDJSON,
    parseSSE,
    buildHeaders,
    setLlmHttpTap,
    getLlmHttpTap,
    type HttpRequestOptions,
    type HttpResponse,
    type LlmHttpTap,
    type LlmHttpTapEvent,
    type LlmHttpTapPhase,
} from './http.js';

// ============================================================================
// DiffusionGemma Native Protocol (vLLM without server-side parsers)
// ============================================================================

export {
    isGemmaDiffusionModel,
    parseGemmaDiffusionOutput,
    gemmaArgsToJson,
    type GemmaDiffusionParsed,
    type GemmaParsedToolCall,
} from './gemma-diffusion.js';

// ============================================================================
// MCP Integration
// ============================================================================

export {
    MCPToolBridge,
    type MCPBridgeConfig,
    type MCPServerConfig,
    type MCPTool,
} from './mcp.js';

// ============================================================================
// Typed Errors
// ============================================================================

export {
    LLMHttpError,
    LLMProviderError,
    LLMTimeoutError,
    extractProviderErrorMessage,
    looksLikeErrorPayload,
    classifyFailure,
    isConnectivityFailure,
    isEndpointUnreachable,
    retryAfterFromHeaders,
    tagStreamError,
    streamErrorPhase,
    type FailureDisposition,
} from './errors.js';

// ============================================================================
// Transient failures: classification, Retry-After, backoff
// ============================================================================

export {
    classifyTransient,
    parseRetryAfter,
    retryAfterFrom,
    backoffDelay,
    retryDelay,
    sleep,
    DEFAULT_RETRY_BASE_MS,
    DEFAULT_RETRY_CAP_MS,
    DEFAULT_RETRY_AFTER_CAP_MS,
    DEFAULT_RETRY_AFTER_MIN_MS,
    type TransientKind,
    type TransientClassification,
    type BackoffOptions,
    type RetryPolicy,
    type RetryEvent,
    type RetryDelay,
} from './retry.js';

// ============================================================================
// Decisions (the System One protocol)
// ============================================================================

export {
    DecisionError,
    DecisionUnsupportedError,
    DecisionResponseError,
    DecisionContextLimitError,
    assertDecisionQuestions,
    hasBoxQuestions,
    parseDecisionResponse,
    toSystemOneResponse,
    isDecisionContextLimit,
    MAX_DECISION_OPTIONS,
    MAX_DECISION_LEVELS,
    MAX_DECISION_BOX_QUESTIONS,
    type DecisionQuestion,
    type DecisionNoulQuestion,
    type DecisionChoiceQuestion,
    type DecisionScoreQuestion,
    type DecisionBoxQuestion,
    type DecisionQuestions,
    type DecisionState,
    type DecisionAnswer,
    type DecisionAnswers,
    type DecisionChoiceAnswer,
    type DecisionScoreAnswer,
    type DecisionBoxCoordinates,
    type DecisionBoxAnswer,
    type DecisionImageFormat,
    type DecisionImageAsset,
    type DecisionImage,
    type DecisionImageTransport,
    type DecisionReadout,
    type DecisionBoxConfidence,
    type DecisionPolicy,
    type DecisionUsage,
    type DecisionResult,
    type DecideOptions,
    type ParseDecisionOptions,
} from './decision.js';

export {
    GEMINI_DECISIONS_BASE,
    GEMINI_DECISIONS_URL,
    PROMPT_CACHE_KEY_HEADER,
    TYPESAFE_IMAGES_HEADER,
    TYPESAFE_URL,
    base64ImageMime,
    decisionApiFor,
    decisionImageToBase64,
    defaultOpenAIDecisionApi,
    geminiDecisionRequest,
    openAIDecisionRequest,
    parseGeminiDecisionResponse,
    parseOpenAIDecisionResponse,
    serializeSystemOneQuestions,
    systemOneDecisionRequest,
    translateSystemOneRequest,
    typesafeDecisionRequest,
    type DecisionApi,
    type SystemOnePreparedRequest,
    type SystemOneRequestOptions,
    type SystemOneTranslation,
} from './decision-protocols.js';

export { createDecisionClient, type DecisionClient, type DecisionClientOptions } from './decision-client.js';

// ============================================================================
// Structured Output
// ============================================================================

export {
    StructuredOutputError,
    type StructuredOutputErrorOptions,
    type StructuredOutputOptions,
    type StructuredOutputResult,
    type StructuredOutputSuccess,
    type StructuredOutputFailure,
    type JSONSchema,
    type SchemaProvider,
    type ProviderSchema,
    type SchemaConfig,
    isStructuredOutputSuccess,
    isStructuredOutputFailure,
    // Schema conversion utilities
    normalizeJsonSchema,
    convertToProviderSchema,
    stripUnsupportedFeatures,
    getJsonSchema,
    getJsonSchemaFromConfig,
    // Validation functions
    parseStructured,
    tryParseStructured,
    validateStructuredOutput,
    stripJsonFences,
    // Streaming parser
    StreamingJsonParser,
    type StreamingStructuredResult,
} from './structured-output.js';
