/**
 * Universal LLM Client v3 — Provider Barrel Export
 */

export { OllamaClient } from './ollama.js';
export {
    OpenAICompatibleClient,
    type OpenAICompatibleClientOptions,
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
} from './openai.js';
export { GoogleClient, type GoogleClientOptions } from './google.js';
export { AnthropicClient } from './anthropic.js';
