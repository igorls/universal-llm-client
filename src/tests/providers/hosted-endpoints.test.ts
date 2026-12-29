import { afterEach, expect, test } from 'bun:test';
import { AIModelApiType } from '../../interfaces.js';
import { OllamaClient } from '../../providers/ollama.js';
import { httpRequest } from '../../http.js';
import { checkOllamaHealth, normalizeOllamaBaseUrl, ollamaAuthHeaders } from '../../providers/ollama-endpoint.js';
import { checkOpenRouterKey } from '../../providers/openrouter.js';

const original = globalThis.fetch;
afterEach(() => { globalThis.fetch = original; });

function hosted(url = 'https://host.invalid/tenant/api/') {
    return new OllamaClient({ url, model: 'fixture:1b', apiKey: 'fixture-key', apiType: AIModelApiType.Ollama });
}

test('hosted discovery authenticates every request at one normalized base and uses live context', async () => {
    const requests: [string, string | null, string | undefined][] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        const auth = new Headers(init?.headers).get('authorization');
        requests.push([url, auth, init?.redirect]);
        if (auth !== 'Bearer fixture-key') return new Response('unauthorized', { status: 401 });
        if (url.endsWith('/api/tags')) return Response.json({ models: [{ name: 'fixture:1b' }] });
        if (url.endsWith('/api/show')) return Response.json({
            model_info: { 'general.architecture': 'fixture', 'fixture.context_length': 32768 },
            remote_host: 'https://other.invalid', remote_model: 'other', capabilities: ['vision']
        });
        return Response.json({ models: [{ name: 'fixture:1b', context_length: 16384 }] });
    }) as typeof fetch;
    const client = hosted();
    expect(await client.getModels()).toEqual(['fixture:1b']);
    expect(await client.getModelInfo()).toMatchObject({
        contextLength: 16384, contextLengthSource: 'endpoint', capabilities: ['vision']
    });
    expect(requests).toEqual(['tags', 'show', 'ps'].map(endpoint =>
        ['https://host.invalid/tenant/api/' + endpoint, 'Bearer fixture-key', 'error']));
});

test('readiness pulls only a missing model and preserves authorization errors', async () => {
    const calls: string[] = [];
    let status = 401;
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        calls.push(url);
        expect(new Headers(init?.headers).get('authorization')).toBe('Bearer fixture-key');
        if (url.endsWith('/api/show')) return new Response('status', { status });
        expect(JSON.parse(String(init?.body))).toMatchObject({ model: 'fixture:1b', stream: false });
        return Response.json({ status: 'success' });
    }) as typeof fetch;
    const client = hosted();
    await expect(client.ensureReady()).rejects.toMatchObject({ status: 401 });
    status = 404;
    await client.ensureReady();
    expect(calls).toEqual(['show', 'show', 'pull'].map(name => 'https://host.invalid/tenant/api/' + name));
});

test('credentialed HTTP and streamed requests refuse a real redirect before sending a second request', async () => {
    let arrivals = 0;
    const server = Bun.serve({
        hostname: '127.0.0.1', port: 0,
        fetch(request) {
            if (new URL(request.url).pathname === '/destination') {
                arrivals++;
                return Response.json({ ok: true });
            }
            return new Response(null, { status: 307, headers: { location: '/destination' } });
        }
    });
    try {
        const url = new URL('/start', server.url).href;
        const client = hosted(server.url.origin);
        await expect(client.getModels()).rejects.toThrow();
        await expect(client.chatStream([{ role: 'user', content: 'hello' }]).next()).rejects.toThrow();
        expect(arrivals).toBe(0);
        expect((await httpRequest(url)).status).toBe(200);
        expect(arrivals).toBe(1);
    } finally {
        server.stop(true);
    }
});

test('health handles local addresses and never turns malformed endpoints into credential destinations', async () => {
    expect(normalizeOllamaBaseUrl('0.0.0.0')).toBe('http://127.0.0.1:11434');
    expect(normalizeOllamaBaseUrl('[::1]:11434')).toBe('http://[::1]:11434');
    expect(normalizeOllamaBaseUrl('https://p.invalid:443/t/api/')).toBe('https://p.invalid/t');
    expect(ollamaAuthHeaders('   ')).toEqual({});
    expect(() => hosted('')).toThrow('Invalid Ollama endpoint');
    const calls: [string, string | null][] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        expect(init?.redirect).toBe('error');
        expect(init?.signal).toBeDefined();
        calls.push([String(input), new Headers(init?.headers).get('authorization')]);
        return Response.json({ models: [] });
    }) as typeof fetch;
    for (const url of ['', 'data://bad', '/api', 'https://bad:pass@example.invalid', 'https://bad.invalid?a=1']) {
        expect(await checkOllamaHealth({ url, apiKey: 'unused' })).toBe(false);
    }
    expect(await checkOllamaHealth({ url: 'localhost' })).toBe(true);
    expect(await checkOllamaHealth({ url: 'https://p.invalid/t/api/', apiKey: 'key' })).toBe(true);
    expect(calls).toEqual([['http://localhost:11434/api/tags', null], ['https://p.invalid/t/api/tags', 'Bearer key']]);
});

test('metadata never follows a host from the response, falls back when ps is unavailable and honors custom auth', async () => {
    const calls: string[] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        calls.push(String(input));
        expect(new Headers(init?.headers).get('x-api-key')).toBe('fixture-key');
        if (String(input).endsWith('/api/ps')) return new Response('n/a', { status: 403 });
        return Response.json({
            model_info: {}, capabilities: ['vision'], remote_host: 'https://other.invalid', remote_model: 'alt',
        });
    }) as typeof fetch;
    const client = new OllamaClient({ model: 'f', apiType: AIModelApiType.Ollama, url: 'https://p.invalid',
        authHeader: 'x-api-key', apiKey: 'fixture-key' });
    expect(await client.getModelInfo()).toMatchObject({ contextLengthSource: 'assumed', capabilities: ['vision'] });
    expect(calls).toEqual(['https://p.invalid/api/show', 'https://p.invalid/api/ps']);
});

test('OpenRouter validation checks key data, treats failures distinctly and never falls back to the public catalog', async () => {
    const requests: string[] = [];
    const replies = [
        Response.json({ data: { label: 'fixture' } }),
        Response.json({ data: [{ id: 'public' }] }),
        new Response('broken'),
        new Response('denied', { status: 401 }),
        new Response('busy', { status: 429 }),
    ];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        requests.push(String(input));
        expect(init?.signal).toBeDefined();
        expect(init?.redirect).toBe('error');
        expect(new Headers(init?.headers).get('authorization')).toBe('Bearer key');
        return replies.shift()!;
    }) as typeof fetch;
    expect(await checkOpenRouterKey(' ')).toEqual({ ok: false, reason: 'missing' });
    expect(await checkOpenRouterKey('key')).toEqual({ ok: true });
    expect(await checkOpenRouterKey('key')).toEqual({ ok: false, reason: 'unavailable' });
    expect(await checkOpenRouterKey('key')).toEqual({ ok: false, reason: 'unavailable' });
    expect(await checkOpenRouterKey('key')).toEqual({ ok: false, reason: 'rejected', status: 401 });
    expect(await checkOpenRouterKey('key')).toEqual({ ok: false, reason: 'unavailable', status: 429 });
    expect(requests).toEqual(Array(5).fill('https://openrouter.ai/api/v1/key'));
});

test('OpenRouter chat requests stay at the configured gateway', async () => {
    const attempts: [string, string | undefined][] = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
        attempts.push([String(input), init?.redirect]);
        if (String(input).endsWith('/models')) return Response.json({ data: [] });
        return Response.json({ id: 'test', choices: [{ message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }] });
    }) as typeof fetch;
    const { OpenAICompatibleClient } = await import('../../providers/openai.js');
    const client = new OpenAICompatibleClient({
        model: 'fixture/chat', apiType: AIModelApiType.OpenAI, url: 'https://openrouter.ai/api/v1', apiKey: 'key',
    });
    await client.chat([{ role: 'user', content: 'hello' }]);
    expect(attempts).toContainEqual(['https://openrouter.ai/api/v1/chat/completions', 'error']);
    expect(attempts.every(([, redirect]) => redirect === 'error')).toBe(true);
});
