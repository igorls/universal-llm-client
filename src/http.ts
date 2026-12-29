/**
 * Universal LLM Client v3 — HTTP Utilities
 *
 * Zero-dependency HTTP layer using native fetch.
 * Works on Node 22+, Bun, Deno, and browsers.
 */

import { OPENROUTER_BASE_URL } from './providers/openrouter.js';
import type { LLMClientOptions } from './interfaces.js';
import { LLMHttpError, LLMTimeoutError } from './errors.js';

// ============================================================================
// Types
// ============================================================================

export interface HttpRequestOptions {
    method?: 'GET' | 'POST';
    /** Refuse redirects when a request must stay on the configured endpoint. */
    redirect?: 'error';
    headers?: Record<string, string>;
    body?: unknown;
    /** Optional body recorded by the HTTP tap when `body` is binary/FormData. */
    tapBody?: unknown;
    timeout?: number;
    signal?: AbortSignal;
    /** Transport for this request instead of the global `fetch` (a test double, a proxy-aware fetch). */
    fetch?: typeof fetch;
}

/**
 * Observer for every HTTP call this module makes (`httpRequest` + `httpStream`).
 * Used by the host (request log) to capture the exact outbound
 * wire payload. Default is unset — zero cost. The tap must never throw.
 */
export type LlmHttpTapPhase = 'start' | 'end' | 'error';

export interface LlmHttpTapEvent {
    readonly id: string;
    readonly at: number;
    readonly phase: LlmHttpTapPhase;
    readonly stream: boolean;
    readonly method: string;
    readonly url: string;
    readonly headers: Readonly<Record<string, string>>;
    readonly body?: unknown;
    readonly status?: number;
    readonly durationMs?: number;
    readonly error?: string;
    /** Parsed JSON response of a non-streaming call; only on `end`. */
    readonly responseBody?: unknown;
    /** Raw accumulated wire text of a streaming call; only on `end`. */
    readonly responseText?: string;
    /** The streamed text exceeded the tap cap and was cut. */
    readonly responseTruncated?: boolean;
}

/**
 * Cap on raw streamed text kept for the tap. A 1k-token SSE reply is ~250 KB;
 * this bounds a runaway stream so observability never becomes the leak.
 */
export const LLM_HTTP_TAP_STREAM_CAP = 4_000_000;

export type LlmHttpTap = (event: LlmHttpTapEvent) => void;

let llmHttpTap: LlmHttpTap | null = null;
let llmHttpTapSeq = 0;

export function setLlmHttpTap(next: LlmHttpTap | null): void {
    llmHttpTap = next;
}

export function getLlmHttpTap(): LlmHttpTap | null {
    return llmHttpTap;
}

const REDACT_HEADER = /^(authorization|api-key|x-api-key|cookie|set-cookie|x-goog-api-key)$/i;
const REDACT_QUERY = /^(api[_-]?key|key|token|access_token|authorization)$/i;

function redactUrl(url: string): string {
    try {
        const parsed = new URL(url);
        for (const name of [...parsed.searchParams.keys()]) {
            if (REDACT_QUERY.test(name)) parsed.searchParams.set(name, '[redacted]');
        }
        return parsed.toString();
    } catch {
        return url;
    }
}

function redactHeaders(headers: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = {};
    for (const [key, value] of Object.entries(headers)) {
        out[key] = REDACT_HEADER.test(key) ? '[redacted]' : value;
    }
    return out;
}

function stripContentType(headers: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = {};
    for (const [key, value] of Object.entries(headers)) {
        if (key.toLowerCase() !== 'content-type') out[key] = value;
    }
    return out;
}

function emitTap(event: LlmHttpTapEvent): void {
    if (!llmHttpTap) return;
    try {
        llmHttpTap(event);
    } catch {
        /* observability must never fail the model call */
    }
}

function newTapId(): string {
    llmHttpTapSeq += 1;
    return `llmhttp_${Date.now().toString(36)}_${llmHttpTapSeq.toString(36)}`;
}

export interface HttpResponse<T = unknown> {
    ok: boolean;
    status: number;
    data: T;
    /** Response headers (when available) */
    headers?: Headers;
}

// ============================================================================
// HTTP Request
// ============================================================================

/**
 * Make an HTTP request with timeout and error handling.
 * Uses native fetch (available in all target runtimes).
 */
export async function httpRequest<T = unknown>(
    url: string,
    options: HttpRequestOptions = {},
): Promise<HttpResponse<T>> {
    const { method = 'GET', headers = {}, body, tapBody, timeout = 30000, signal } = options;
    const transport = options.fetch ?? fetch;
    const isFormData = typeof FormData !== 'undefined' && body instanceof FormData;
    const outboundHeaders = isFormData
        ? stripContentType(headers)
        : {
            'Content-Type': 'application/json',
            ...headers,
        };
    const tapId = newTapId();
    const started = Date.now();
    emitTap({
        id: tapId,
        at: started,
        phase: 'start',
        stream: false,
        method,
        url: redactUrl(url),
        headers: redactHeaders(isFormData ? outboundHeaders : headers),
        body: tapBody !== undefined ? tapBody : body,
    });

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), timeout);

    // Combine external signal with timeout
    const combinedSignal = signal
        ? AbortSignal.any([signal, controller.signal])
        : controller.signal;

    try {
        const response = await transport(url, {
            method,
            headers: outboundHeaders,
            body: body === undefined ? undefined : isFormData ? body : JSON.stringify(body),
            signal: combinedSignal,
            redirect: options.redirect ?? (url.startsWith(OPENROUTER_BASE_URL + '/') ? 'error' : undefined),
        });

        clearTimeout(timeoutId);

        if (!response.ok) {
            const errorText = await response.text().catch(() => 'Unknown error');
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'error',
                stream: false,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                status: response.status,
                durationMs: Date.now() - started,
                error: errorText.slice(0, 2000),
            });
            throw new LLMHttpError(response.status, errorText, redactUrl(url), response.headers);
        }

        const data = (await response.json()) as T;
        emitTap({
            id: tapId,
            at: Date.now(),
            phase: 'end',
            stream: false,
            method,
            url: redactUrl(url),
            headers: redactHeaders(headers),
            status: response.status,
            durationMs: Date.now() - started,
            responseBody: data,
        });

        return {
            ok: response.ok,
            status: response.status,
            data,
            headers: response.headers,
        };
    } catch (error) {
        clearTimeout(timeoutId);

        if (error instanceof Error && error.name === 'AbortError') {
            // A caller abort is the caller's, not a timeout: rethrow it as is.
            if (signal?.aborted) {
                emitTap({
                    id: tapId,
                    at: Date.now(),
                    phase: 'error',
                    stream: false,
                    method,
                    url: redactUrl(url),
                    headers: redactHeaders(headers),
                    durationMs: Date.now() - started,
                    error: 'aborted',
                });
                throw error;
            }
            const timeoutError = new LLMTimeoutError('request', timeout, redactUrl(url));
            const message = timeoutError.message;
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'error',
                stream: false,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                durationMs: Date.now() - started,
                error: message,
            });
            throw timeoutError;
        }
        if (!(error instanceof LLMHttpError)) {
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'error',
                stream: false,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                durationMs: Date.now() - started,
                error: error instanceof Error ? error.message : String(error),
            });
        }
        throw error;
    }
}

// ============================================================================
// Streaming HTTP
// ============================================================================

/**
 * Make a streaming HTTP request.
 * Yields raw string chunks as they arrive.
 */
export async function* httpStream(
    url: string,
    options: HttpRequestOptions = {},
): AsyncGenerator<string, void, unknown> {
    const { method = 'POST', headers = {}, body, timeout = 120000, signal } = options;
    const tapId = newTapId();
    const started = Date.now();
    emitTap({
        id: tapId,
        at: started,
        phase: 'start',
        stream: true,
        method,
        url: redactUrl(url),
        headers: redactHeaders(headers),
        body,
    });

    const controller = new AbortController();

    // Per-chunk IDLE timeout: resets on every received chunk. The old code
    // cleared the timer once headers arrived, so `timeout` only bounded
    // time-to-first-byte — a mid-stream server stall (thinking-model pause,
    // wedged backend) left reader.read() blocking FOREVER with no watchdog.
    let idleTimeoutId: ReturnType<typeof setTimeout> | null = null;
    const resetIdleTimeout = (): void => {
        if (idleTimeoutId) clearTimeout(idleTimeoutId);
        idleTimeoutId = setTimeout(() => controller.abort(), timeout);
    };
    const clearIdleTimeout = (): void => {
        if (idleTimeoutId) clearTimeout(idleTimeoutId);
        idleTimeoutId = null;
    };

    // Covers connection + first chunk
    resetIdleTimeout();

    const combinedSignal = signal
        ? AbortSignal.any([signal, controller.signal])
        : controller.signal;

    try {
        const response = await fetch(url, {
            method,
            headers: {
                'Content-Type': 'application/json',
                ...headers,
            },
            body: body ? JSON.stringify(body) : undefined,
            signal: combinedSignal,
            redirect: options.redirect ?? (url.startsWith(OPENROUTER_BASE_URL + '/') ? 'error' : undefined),
        });

        if (!response.ok) {
            clearIdleTimeout();
            const errorText = await response.text().catch(() => 'Unknown error');
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'error',
                stream: true,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                status: response.status,
                durationMs: Date.now() - started,
                error: errorText.slice(0, 2000),
            });
            throw new LLMHttpError(response.status, errorText, redactUrl(url), response.headers);
        }

        if (!response.body) {
            clearIdleTimeout();
            throw new Error('No response body for streaming');
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        // Only pay for the copy when someone is listening.
        const capture = llmHttpTap ? { text: '', truncated: false } : null;

        try {
            while (true) {
                resetIdleTimeout();
                const { done, value } = await reader.read();
                if (done) break;
                const chunk = decoder.decode(value, { stream: true });
                if (capture && !capture.truncated) {
                    if (capture.text.length + chunk.length > LLM_HTTP_TAP_STREAM_CAP) {
                        capture.text += chunk.slice(0, LLM_HTTP_TAP_STREAM_CAP - capture.text.length);
                        capture.truncated = true;
                    } else {
                        capture.text += chunk;
                    }
                }
                yield chunk;
            }
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'end',
                stream: true,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                status: response.status,
                durationMs: Date.now() - started,
                ...(capture ? { responseText: capture.text, responseTruncated: capture.truncated } : {}),
            });
        } finally {
            clearIdleTimeout();
            reader.releaseLock();
        }
    } catch (error) {
        clearIdleTimeout();

        if (error instanceof Error && error.name === 'AbortError') {
            // Distinguish caller-initiated aborts from the idle watchdog so
            // cancellations don't masquerade as timeouts.
            if (signal?.aborted) {
                emitTap({
                    id: tapId,
                    at: Date.now(),
                    phase: 'error',
                    stream: true,
                    method,
                    url: redactUrl(url),
                    headers: redactHeaders(headers),
                    durationMs: Date.now() - started,
                    error: 'aborted',
                });
                throw error;
            }
            const timeoutError = new LLMTimeoutError('idle', timeout, redactUrl(url));
            const message = timeoutError.message;
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'error',
                stream: true,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                durationMs: Date.now() - started,
                error: message,
            });
            throw timeoutError;
        }
        if (!(error instanceof LLMHttpError)) {
            emitTap({
                id: tapId,
                at: Date.now(),
                phase: 'error',
                stream: true,
                method,
                url: redactUrl(url),
                headers: redactHeaders(headers),
                durationMs: Date.now() - started,
                error: error instanceof Error ? error.message : String(error),
            });
        }
        throw error;
    }
}

// ============================================================================
// Protocol Parsers
// ============================================================================

/**
 * Parse NDJSON (newline-delimited JSON) stream.
 * Used by Ollama's streaming API.
 */
export async function* parseNDJSON<T = unknown>(
    stream: AsyncGenerator<string>,
): AsyncGenerator<T, void, unknown> {
    let buffer = '';

    for await (const chunk of stream) {
        buffer += chunk;
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed) continue;

            try {
                yield JSON.parse(trimmed) as T;
            } catch {
                // Skip invalid JSON lines
            }
        }
    }

    // Handle remaining buffer
    if (buffer.trim()) {
        try {
            yield JSON.parse(buffer) as T;
        } catch {
            // Skip invalid JSON
        }
    }
}

/**
 * Parse Server-Sent Events stream.
 * Used by OpenAI-compatible APIs and LlamaCpp/vLLM.
 */
export async function* parseSSE(
    stream: AsyncGenerator<string>,
): AsyncGenerator<{ event?: string; data: string }, void, unknown> {
    let buffer = '';

    for await (const chunk of stream) {
        buffer += chunk;

        // A blank line ends an event. Lines may end in CRLF: Google's do.
        const events = buffer.split(/\r?\n\r?\n/);
        buffer = events.pop() ?? '';

        for (const event of events) {
            const parsed = parseSSEEvent(event);
            if (parsed) yield parsed;
        }
    }

    // A server may close the stream without a blank line after the last event.
    const last = parseSSEEvent(buffer);
    if (last) yield last;
}

function parseSSEEvent(event: string): { event?: string; data: string } | undefined {
    let eventType: string | undefined;
    const dataLines: string[] = [];

    for (const line of event.split(/\r?\n/)) {
        if (line.startsWith('event:')) {
            eventType = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
            dataLines.push(line.slice(5).trim());
        }
    }

    const data = dataLines.join('\n');
    return data && data !== '[DONE]' ? { event: eventType, data } : undefined;
}

// ============================================================================
// Header Utilities
// ============================================================================

/**
 * Build standard headers for LLM API requests.
 * Merges any provider-specific extraHeaders (from ProviderConfig) on top.
 * Provider clients can still fully override (e.g. Anthropic uses x-api-key).
 *
 * Respects authHeader / authPrefix from config for Azure-style or gateway auth.
 */
export function buildHeaders(options: LLMClientOptions): Record<string, string> {
    const headers: Record<string, string> = {
        'Content-Type': 'application/json',
    };

    if (options.apiKey) {
        const headerName = options.authHeader || 'Authorization';
        // Sensible default prefix: Bearer for Authorization, nothing for api-key / x-api-key etc.
        const defaultPrefix = headerName.toLowerCase() === 'authorization' ? 'Bearer ' : '';
        const prefix = options.authPrefix !== undefined ? options.authPrefix : defaultPrefix;
        headers[headerName] = `${prefix}${options.apiKey}`.trim();
    }

    // Merge provider-specific extras (e.g. Azure 'api-key', custom gateway headers).
    // Later entries win on conflicts, allowing complete override of auth.
    if (options.extraHeaders) {
        Object.assign(headers, options.extraHeaders);
    }

    return headers;
}
