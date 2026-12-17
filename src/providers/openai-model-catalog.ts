interface PublishedModelInfo {
    readonly contextLength: number;
    readonly capabilities: readonly string[];
}

interface CatalogEntry extends PublishedModelInfo {
    /**
     * True when the API rejects reasoning effort `none`: the model reasons on
     * every request, and its lowest effort is `low`.
     */
    readonly alwaysReasons: boolean;
}

const multimodalChat: PublishedModelInfo = {
    contextLength: 1_050_000,
    capabilities: ['completion', 'vision', 'tools'],
};

/** Accepts reasoning effort `none`. */
const optionalReasoning: CatalogEntry = { ...multimodalChat, alwaysReasons: false };
/** Rejects reasoning effort `none`. */
const alwaysReasoning: CatalogEntry = { ...multimodalChat, alwaysReasons: true };

/**
 * Published model cards for exact IDs on the public OpenAI API.
 *
 * Every model listed is a reasoning model. On Chat Completions the public API
 * rejects function tools and a non-default `temperature` for them unless
 * reasoning effort is `none`, so the public API client sends all their
 * requests through the Responses API instead. None of them accepts effort
 * `minimal`.
 *
 * A model that is not listed is treated as a plain Chat Completions model
 * with an assumed window, so a new GPT release needs a line here.
 *
 * The `-healthcare` variants have no published model card. Their route,
 * effort values and capabilities are as the API serves them; their window is
 * the base model's, which the API does not confirm (it rejects a larger input
 * without stating the limit).
 */
const MODEL_CATALOG: ReadonlyMap<string, CatalogEntry> = new Map([
    ['gpt-6.3-astra', alwaysReasoning],
    ['gpt-6.2-astra', alwaysReasoning],
    ['gpt-6.2-sol', alwaysReasoning],
    ['gpt-6.1-sol', alwaysReasoning],
    ['gpt-6.1-terra', optionalReasoning],
    ['gpt-6-astra', alwaysReasoning],
    ['gpt-6-sol', optionalReasoning],
    ['gpt-6-luna', optionalReasoning],
    ['gpt-6.3-astra-healthcare', alwaysReasoning],
    ['gpt-6.2-astra-healthcare', alwaysReasoning],
    ['gpt-6.2-sol-healthcare', alwaysReasoning],
    ['gpt-6.1-sol-healthcare', alwaysReasoning],
    ['gpt-6.1-terra-healthcare', optionalReasoning],
    ['gpt-6-astra-healthcare', alwaysReasoning],
    ['gpt-6-luna-healthcare', optionalReasoning],
]);

export function publishedOpenAIModelInfo(model: string, baseUrl: string): PublishedModelInfo | undefined {
    return isPublicOpenAI(baseUrl) ? MODEL_CATALOG.get(model) : undefined;
}

/**
 * Whether `model` is an exact published OpenAI model ID in {@link MODEL_CATALOG}.
 * On the public API these are the models whose requests use the Responses API.
 */
export function isPublishedOpenAIModel(model: string): boolean {
    return MODEL_CATALOG.has(model.toLowerCase());
}

export function isPublicOpenAI(baseUrl: string | undefined): boolean {
    if (!baseUrl) return false;
    try {
        return new URL(baseUrl).origin === 'https://api.openai.com';
    } catch {
        return false;
    }
}

export function isChatGPTCodex(baseUrl: string): boolean {
    try {
        return new URL(baseUrl).origin === 'https://chatgpt.com';
    } catch {
        return false;
    }
}

/**
 * Whether `model` (an exact ID, without an effort suffix) is a published
 * OpenAI model that reasons on every request: an effort of `none` is sent as
 * `low` for it.
 */
export function isAlwaysReasoningOpenAIModel(model: string): boolean {
    return MODEL_CATALOG.get(model.toLowerCase())?.alwaysReasons === true;
}
