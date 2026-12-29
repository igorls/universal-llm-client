import { afterEach, expect, test } from 'bun:test';
import { AIModelApiType } from '../interfaces.js';
import { buildHeaders, httpRequest, httpStream, setLlmHttpTap, type HttpRequestOptions, type LlmHttpTapEvent } from '../http.js';
import { OpenAICompatibleClient } from '../providers/openai.js';

const originalFetch = globalThis.fetch;
afterEach(() => {
    globalThis.fetch = originalFetch;
    setLlmHttpTap(null);
});

async function readStream(url: string, options: HttpRequestOptions): Promise<string> {
    let text = '';
    for await (const chunk of httpStream(url, options)) text += chunk;
    return text;
}

test('a 307 cannot forward credentials, uploads or chat to a second path on the same server', async () => {
    const hits: string[] = [];
    const server = Bun.serve({
        hostname: '127.0.0.1', port: 0,
        async fetch(req) {
            const { pathname } = new URL(req.url);
            await req.arrayBuffer();
            hits.push(pathname);
            if (pathname === '/start') return new Response(null, { status: 307, headers: { Location: '/other' } });
            return Response.json({ ok: true });
        },
    });
    try {
        const url = new URL('/start', server.url).href;
        const options = { headers: { aUtHoRiZation: 'Bearer fixture' }, body: { input: 'fixture' } };
        await expect(httpRequest(url, { ...options, method: 'POST' })).rejects.toThrow();
        await expect(readStream(url, options)).rejects.toThrow();
        const events: LlmHttpTapEvent[] = [];
        setLlmHttpTap(event => events.push(event));
        for (const send of [httpRequest, readStream]) {
            const failure = await send(url + '?%61pi_key=private-query', {}).catch((error: unknown) => error);
            expect(failure).toMatchObject({ code: 'UnexpectedRedirect' });
            expect(String(failure)).not.toContain('private-query');
        }
        expect(JSON.stringify(events)).not.toContain('private-query');
        setLlmHttpTap(null);
        const form = new FormData();
        form.set('payload', 'fixture');
        const headers = buildHeaders({
            apiType: AIModelApiType.OpenAI, model: 'fixture', authHeader: 'X-Private-Gateway', apiKey: 'sample-token',
        });
        await expect(httpRequest(url, { headers, method: 'POST', body: form })).rejects.toThrow();
        expect(hits).toEqual(Array(5).fill('/start'));
        const response = await httpRequest(url, { headers: { 'X-Prompt-Cache-Key': 'cache' } });
        expect(response.data).toEqual({ ok: true });
        expect(hits.slice(5)).toEqual(['/start', '/other']);
    } finally {
        server.stop(true);
    }
});

test('both transports protect credential headers, redact them in the tap and keep anonymous defaults', async () => {
    const redirects: Array<RequestRedirect | undefined> = [];
    const events: LlmHttpTapEvent[] = [];
    setLlmHttpTap(event => events.push(event));
    const send = (async (_input: unknown, init?: RequestInit) => {
        redirects.push(init?.redirect);
        return Response.json({ ok: true });
    }) as typeof fetch;
    globalThis.fetch = (() => { throw new Error('expected the supplied transport'); }) as unknown as typeof fetch;
    const url = 'https://provider.invalid/v1/chat';
    for (const name of ['Authorization', 'proxy-Authorization', 'X-Api-Key', 'x-GOOG-api-key', 'API-Key',
        'Cookie', 'Set-Cookie', 'x-auth-token', 'xi-api-key', 'apikey', 'X-Company-Pass']) {
        const options = {
            headers: { [name]: 'sample-token' }, authHeader: 'x-company-pass', fetch: send,
            // A JS caller cannot opt out of the credential boundary.
            redirect: 'follow' as never,
        };
        await httpRequest(url, options);
        await readStream(url, options);
        expect(redirects.splice(0)).toEqual(['error', 'error']);
    }
    for (const name of ['key', 'apiKey', 'access_token', 'TOKEN', 'api-key']) {
        await readStream(url + '?' + name + '=sample-token', { fetch: send });
        expect(redirects.pop()).toBe('error');
    }
    await httpRequest('/models?access_token=sample-token', { fetch: send });
    expect(redirects.pop()).toBe('error');
    expect(JSON.stringify(events)).not.toContain('sample-token');
    await readStream(url + '?api-version=1', { fetch: send, headers: { 'X-Prompt-Cache-Key': 'cache' } });
    await httpRequest(url, { fetch: send, redirect: 'error' });
    await readStream('https://openrouter.ai/api/v1/chat/completions', { fetch: send });
    expect(redirects).toEqual([undefined, 'error', 'error']);
});

test('configured gateway credentials stay protected in model lookup and copied decision headers', async () => {
    const events: LlmHttpTapEvent[] = [];
    setLlmHttpTap(event => events.push(event));
    const calls: Array<[string | null, RequestRedirect | undefined]> = [];
    globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
        calls.push([new Headers(init?.headers).get('x-gateway-pass'), init?.redirect]);
        if (String(url).endsWith('/models')) return Response.json({ data: [{ id: 'fixture' }] });
        return Response.json({ model: 'fixture', answers: { confirmed: { type: 'noul', noul: 0.8 } } });
    }) as typeof fetch;
    const client = new OpenAICompatibleClient({
        apiType: AIModelApiType.OpenAI, model: 'fixture', url: 'https://gateway.invalid/v1',
        authResolver: async () => ({ accessToken: 'sample-token' }), authHeader: 'X-Gateway-Pass',
    });
    expect(await client.getModels()).toEqual(['fixture']);
    await client.decide('example', { confirmed: { type: 'noul', instructions: 'Was the order confirmed?' } });
    expect(calls).toEqual([['sample-token', 'error'], ['sample-token', 'error']]);
    expect(JSON.stringify(events)).not.toContain('sample-token');
});
