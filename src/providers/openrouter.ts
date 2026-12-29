/** OpenRouter inference uses the OpenAI-compatible client. Its catalog is public. */
export const OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1';

export type OpenRouterKeyCheck =
    | { readonly ok: true }
    | { readonly ok: false; readonly reason: 'missing' | 'rejected' | 'unavailable'; readonly status?: number };

/** Check one explicit credential without persisting it or returning any account information. */
export async function checkOpenRouterKey(apiKey: string, timeoutMs = 5000): Promise<OpenRouterKeyCheck> {
    const key = apiKey.trim();
    if (!key) return { ok: false, reason: 'missing' };
    try {
        const response = await fetch(`${OPENROUTER_BASE_URL}/key`, {
            headers: { Authorization: `Bearer ${key}` },
            redirect: 'error',
            signal: AbortSignal.timeout(timeoutMs),
        });
        if (!response.ok) {
            const status = response.status;
            await response.body?.cancel();
            return { ok: false, status, reason: status === 401 || status === 403 ? 'rejected' : 'unavailable' };
        }
        const payload = await response.json() as { data?: { label?: unknown } };
        return typeof payload?.data?.label === 'string' ? { ok: true } : { ok: false, reason: 'unavailable' };
    } catch {
        return { ok: false, reason: 'unavailable' };
    }
}
