/**
 * Universal LLM Client — one decision client for any decision server
 *
 * Given where a decision model lives (a URL, its key, and optionally the
 * connection's provider kind), returns the client that speaks its API:
 * NInfer's and other System One servers, Ollama's decision models, TypeSafe
 * (Jev), OpenAI's Decisions API or Gemini's. `decide()` on the result takes the
 * same questions and returns the same answer shapes whichever it is.
 *
 * Zero dependencies — pure TypeScript.
 */

import type { BaseLLMClient } from './client.js';
import { decisionApiFor, type DecisionApi } from './decision-protocols.js';
import { AIModelApiType } from './interfaces.js';
import { GoogleClient } from './providers/google.js';
import { OllamaClient } from './providers/ollama.js';
import { OpenAICompatibleClient } from './providers/openai.js';

export interface DecisionClientOptions {
    /** The server's base URL; a trailing `/v1` is fine. Ignored for Gemini, whose endpoint is fixed. */
    readonly url: string;
    readonly model: string;
    readonly apiKey?: string;
    /** The connection's provider kind (`ollama`, `google`, `gemini`, `typesafe`, …); the URL decides otherwise. */
    readonly provider?: string;
    /** Per-call timeout in ms when a call sets none. */
    readonly timeout?: number;
    /** Extra request headers (a gateway's class or routing header). Not sent to Gemini. */
    readonly headers?: Readonly<Record<string, string>>;
}

/** The decision API a client built by {@link createDecisionClient} speaks, and the client. */
export interface DecisionClient {
    readonly api: DecisionApi | 'ollama';
    readonly client: BaseLLMClient;
}

export function createDecisionClient(options: DecisionClientOptions): DecisionClient {
    const base = options.url.trim().replace(/\/+$/, '');
    const auth = options.apiKey ? { apiKey: options.apiKey } : {};
    const timeout = options.timeout !== undefined ? { timeout: options.timeout } : {};
    const extraHeaders = options.headers ? { extraHeaders: { ...options.headers } } : {};
    if (options.provider?.trim().toLowerCase() === 'ollama') {
        return {
            api: 'ollama',
            client: new OllamaClient({
                model: options.model,
                // The Ollama client adds `/v1/systemone` itself.
                url: base.replace(/\/v1$/, ''),
                apiType: AIModelApiType.Ollama,
                ...auth,
                ...timeout,
                ...extraHeaders,
            }),
        };
    }
    const api = decisionApiFor(base, options.provider);
    if (api === 'gemini') {
        return {
            api,
            client: new GoogleClient({ model: options.model, url: '', apiType: AIModelApiType.Google, ...auth, ...timeout }),
        };
    }
    return {
        api,
        client: new OpenAICompatibleClient({
            model: options.model,
            url: base,
            apiType: AIModelApiType.OpenAI,
            decisionApi: api,
            ...auth,
            ...timeout,
            ...extraHeaders,
        }),
    };
}
