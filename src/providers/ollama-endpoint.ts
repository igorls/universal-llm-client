import { httpRequest } from '../http.js';

/** Accept OLLAMA_HOST and hosted URLs with an optional /api suffix. Retain proxy path prefixes. */
export function normalizeOllamaBaseUrl(url: string): string {
    const raw = (url ?? '').trim();
    if (!raw || raw.startsWith('/')) return '';
    const explicit = /^[a-z][a-z0-9+.-]*:\/\//i.test(raw);
    try {
        const parsed = new URL(explicit ? raw : `http://${raw}`);
        if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password ||
            parsed.search || parsed.hash) return '';
        if (!explicit && !/:\d+(?:\/|$)/.test(raw)) parsed.port = '11434';
        if (parsed.hostname === '0.0.0.0' || parsed.hostname === '[::]') parsed.hostname = '127.0.0.1';
        const path = parsed.pathname.replace(/\/+$/, '').replace(/\/api$/i, '').replace(/\/+$/, '');
        return parsed.origin + path;
    } catch {
        return '';
    }
}

/** Local daemons normally run without an Authorization header. */
export function ollamaAuthHeaders(apiKey?: string): Record<string, string> {
    const key = apiKey?.trim();
    return key ? { Authorization: `Bearer ${key}` } : {};
}

/** Request options for hosts using their own JSON/NDJSON decoder. */
export function ollamaRequestOptions(apiKey?: string) {
    return { headers: ollamaAuthHeaders(apiKey), redirect: 'error' as const };
}

export async function checkOllamaHealth(config: { readonly url: string; readonly apiKey?: string }): Promise<boolean> {
    const base = normalizeOllamaBaseUrl(config.url);
    if (!base) return false;
    try {
        const result = await fetch(`${base}/api/tags`, {
            ...ollamaRequestOptions(config.apiKey),
            signal: AbortSignal.timeout(5000),
        });
        await result.body?.cancel();
        return result.ok;
    } catch {
        return false;
    }
}

interface OllamaShow {
    readonly model_info?: Record<string, unknown>;
    readonly parameters?: string;
    readonly remote_model?: string;
    readonly capabilities?: string[];
}

/** Read the configured daemon only. A model's remote_host is data, never an authentication target. */
export async function ollamaModelDetails(
    base: string,
    model: string,
    headers: Record<string, string>,
    timeout = 5000,
): Promise<OllamaShow & { readonly liveContextLength?: number }> {
    const { data } = await httpRequest<OllamaShow>(`${base}/api/show`, {
        method: 'POST', headers, redirect: 'error', body: { name: model }, timeout,
    });
    try {
        const ps = await httpRequest<{ models?: { name?: string; context_length?: number }[] }>(
            `${base}/api/ps`, { headers, redirect: 'error', timeout: 5000 },
        );
        const live = ps.data.models?.find(row => row.name?.toLowerCase() === model.toLowerCase())?.context_length;
        if (typeof live === 'number' && Number.isFinite(live) && live > 0) return { ...data, liveContextLength: live };
    } catch {
        // The optional process list may be unavailable on hosted deployments.
    }
    return data;
}
