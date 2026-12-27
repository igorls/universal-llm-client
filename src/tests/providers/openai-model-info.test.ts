/**
 * OpenAI-Compatible Provider Model Info Tests
 *
 * Each value resolves declared, then endpoint, then name inference, then the
 * conservative default, and the `*Source` fields say which one answered.
 *
 * The endpoint's real window beats the 8192 default whenever the /models
 * listing carries metadata: vLLM exposes `max_model_len`; llama.cpp exposes
 * `meta.n_ctx_train`. Capabilities are almost never on `/v1/models`, so name
 * inference is the last resort before the `completion` baseline.
 */

import { describe, test, expect, mock, beforeEach, afterEach } from 'bun:test';
import {
    OpenAICompatibleClient,
    type OpenAICompatibleClientOptions,
    inferOpenAICompatCapabilities,
} from '../../providers/openai.js';
import { ResponsesClient } from '../../providers/openai-responses.js';
import { AIModelApiType } from '../../interfaces.js';

function createClient(overrides?: Partial<OpenAICompatibleClientOptions>): OpenAICompatibleClient {
    return new OpenAICompatibleClient({
        model: 'gemma-4-26b-a4b-nvfp4',
        url: 'http://localhost:8010/v1',
        apiType: AIModelApiType.OpenAI,
        ...overrides,
    });
}

describe('inferOpenAICompatCapabilities', () => {
    test('tags gemma-4 (vLLM served id) as vision + tools', () => {
        expect(inferOpenAICompatCapabilities('gemma-4-26b-a4b-nvfp4')).toEqual(
            expect.arrayContaining(['completion', 'vision', 'tools']),
        );
    });

    test('tags gemma4 ollama-style ids as vision', () => {
        expect(inferOpenAICompatCapabilities('gemma4:26b-a4b-it-qat')).toContain('vision');
    });

    test('does not invent vision for plain text chat models', () => {
        expect(inferOpenAICompatCapabilities('minimax-m3')).not.toContain('vision');
        expect(inferOpenAICompatCapabilities('deepseek-v3')).not.toContain('vision');
    });

    test('tags Qwen 3.5+ (natively multimodal) as vision; original Qwen3 stays text-only', () => {
        // qwen3.8 on vLLM answers image_url with no -VL suffix (probed live);
        // without this tag the capability list omits vision and callers strip
        // images before the request ever reaches the server.
        expect(inferOpenAICompatCapabilities('qwen3.8-27b-nvfp4')).toContain('vision');
        expect(inferOpenAICompatCapabilities('Qwen/Qwen3.8-27B-NVFP4')).toContain('vision');
        expect(inferOpenAICompatCapabilities('qwen3.6-32b')).toContain('vision');
        expect(inferOpenAICompatCapabilities('qwen3:4b')).not.toContain('vision');
        expect(inferOpenAICompatCapabilities('Qwen/Qwen3-32B')).not.toContain('vision');
    });
});

describe('OpenAICompatibleClient getModelInfo', () => {
    let originalFetch: typeof globalThis.fetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    function mockModels(data: unknown, status = 200): { calls: () => number } {
        let calls = 0;
        globalThis.fetch = mock(async () => {
            calls++;
            return new Response(JSON.stringify({ object: 'list', data }), {
                status,
                headers: { 'content-type': 'application/json' },
            });
        }) as unknown as typeof globalThis.fetch;
        return { calls: () => calls };
    }

    test('uses only exact catalog IDs at compatible endpoints without a capability list', async () => {
        mockModels([]);
        const client = createClient({
            model: 'fixture-chat',
            capabilitiesByModel: new Map([['fixture-chat', ['completion', 'vision', 'tools']]]),
        });
        expect(await client.getModelInfo()).toMatchObject({
            capabilities: ['completion', 'vision', 'tools'], capabilitiesSource: 'inferred',
            contextLength: 8192, contextLengthSource: 'assumed',
        });
        for (const other of ['fixture-chat-embedding', 'other/fixture-chat', 'fixture-chat:custom', 'fixture-chat-20261210']) {
            expect(await client.getModelInfo(other)).toMatchObject({
                capabilities: ['completion'], capabilitiesSource: 'assumed',
            });
        }
    });

    test('the served card wins over the catalog even with no window or no capabilities', async () => {
        const seen = mockModels([
            { id: 'unrelated', capabilities: ['vision'], max_model_len: 65536 },
            { id: 'fixture-chat', capabilities: ['completion'] },
            { id: 'fixture-off', capabilities: [], max_model_len: 4096 },
        ]);
        const client = createClient({
            model: 'fixture-chat',
            capabilitiesByModel: new Map([
                ['fixture-chat', ['completion', 'tools']],
                ['fixture-off', ['completion', 'vision']],
            ]),
        });
        expect(await client.getModelInfo()).toMatchObject({
            capabilities: ['completion'], capabilitiesSource: 'endpoint', contextLengthSource: 'assumed',
        });
        expect(await client.getModelInfo('fixture-off')).toMatchObject({
            capabilities: [], capabilitiesSource: 'endpoint', contextLength: 4096, contextLengthSource: 'endpoint',
        });
        expect(await client.getModelInfo('missing')).toMatchObject({
            capabilities: ['completion'], capabilitiesSource: 'assumed', contextLengthSource: 'assumed',
        });
        await client.getModelInfo();
        expect(seen.calls()).toBe(3);
    });

    test('rejects malformed card capabilities and preserves explicit choices, including none', async () => {
        mockModels([{ id: 'fixture', capabilities: ['vision', false], max_model_len: 16384 }]);
        const opts = { model: 'fixture', capabilitiesByModel: new Map([['fixture', ['completion', 'tools']]]) };
        expect(await createClient(opts).getModelInfo()).toMatchObject({
            capabilities: ['completion', 'tools'], capabilitiesSource: 'inferred', contextLength: 16384,
        });
        expect(await createClient({ ...opts, capabilities: [] }).getModelInfo()).toMatchObject({
            capabilities: [], capabilitiesSource: 'declared', contextLength: 16384,
        });
    });

    test('catalog capabilities may restrict a name guess and never leak onto another model', async () => {
        mockModels([]);
        const client = createClient({ model: 'qwen4-compact', capabilitiesByModel: new Map([['qwen4-compact', []]]) });
        expect(await client.getModelInfo()).toMatchObject({ capabilities: [], capabilitiesSource: 'inferred' });
        expect((await client.getModelInfo('qwen4-32b')).capabilities).toContain('vision');
    });

    test('reads vLLM max_model_len for the served model', async () => {
        mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 32768 }]);
        const client = createClient();
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(32768);
        expect(info.contextLengthSource).toBe('endpoint');
    });

    test('attaches vision capability for gemma-4 even when /models has no modalities', async () => {
        mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 131072 }]);
        const client = createClient();
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(131072);
        expect(info.capabilities).toContain('vision');
        expect(info.capabilities).toContain('tools');
        expect(info.capabilitiesSource).toBe('inferred');
    });

    test('reads llama.cpp meta.n_ctx_train when max_model_len is absent', async () => {
        mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', meta: { n_ctx_train: 131072 } }]);
        const client = createClient();
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(131072);
        expect(info.capabilities).toContain('vision');
    });

    test('reads xAI-style context_length when max_model_len is absent', async () => {
        // SuperGrok / api.x.ai advertise context_length (500k–1M). Missing this
        // field left every Grok model at the 8192 fallback in the Canvas meter.
        mockModels([{ id: 'grok-4.5', object: 'model', context_length: 500_000 }]);
        const client = createClient({ model: 'grok-4.5', url: 'https://api.x.ai/v1' });
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(500_000);
    });

    test('uses the published GPT-6.2 Sol window and capabilities when /models omits them', async () => {
        mockModels([{ id: 'gpt-6.2-sol', object: 'model' }]);
        const client = createClient({ model: 'gpt-6.2-sol', url: 'https://api.openai.com/v1' });
        expect(await client.getModelInfo()).toMatchObject({
            contextLength: 1_050_000,
            contextLengthSource: 'inferred',
            capabilities: ['completion', 'vision', 'tools'],
            capabilitiesSource: 'inferred',
        });
    });

    test('every published GPT-6 model reports its window and capabilities', async () => {
        const published = [
            'gpt-6.3-astra', 'gpt-6.2-astra', 'gpt-6.2-sol', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6-astra', 'gpt-6-sol', 'gpt-6-luna',
            // The healthcare variants take their base model's card.
            'gpt-6.3-astra-healthcare', 'gpt-6.2-astra-healthcare', 'gpt-6.2-sol-healthcare', 'gpt-6.1-sol-healthcare',
            'gpt-6.1-terra-healthcare', 'gpt-6-astra-healthcare', 'gpt-6-luna-healthcare',
        ];
        for (const model of published) {
            mockModels([{ id: model, object: 'model' }]);
            const client = createClient({ model, url: 'https://api.openai.com/v1' });
            expect(await client.getModelInfo()).toMatchObject({
                contextLength: 1_050_000,
                contextLengthSource: 'inferred',
                capabilities: ['completion', 'vision', 'tools'],
                capabilitiesSource: 'inferred',
            });
        }
    });

    test('uses public capabilities for Responses variants while respecting explicit config and other endpoints', async () => {
        const options = { model: 'gpt-6.2-sol:medium', url: 'https://api.openai.com/v1', apiType: AIModelApiType.OpenAI };
        expect(await new ResponsesClient(options).getModelInfo()).toMatchObject({
            model: 'gpt-6.2-sol',
            capabilities: ['completion', 'vision', 'tools'],
        });
        expect(await new ResponsesClient({ ...options, capabilities: ['completion'] }).getModelInfo()).toMatchObject({
            capabilities: ['completion'],
            capabilitiesSource: 'declared',
        });
        expect((await new ResponsesClient({ ...options, url: 'https://compatible.example/v1' }).getModelInfo()).capabilities)
            .toBeUndefined();
    });

    test('keeps endpoint and configured windows ahead of the public catalog', async () => {
        mockModels([{ id: 'gpt-6.2-sol', context_length: 128_000 }]);
        const options = { model: 'gpt-6.2-sol', url: 'https://api.openai.com/v1' };
        expect(await createClient(options).getModelInfo()).toMatchObject({
            contextLength: 128_000, contextLengthSource: 'endpoint',
        });
        expect(await createClient({ ...options, contextLength: 64_000 }).getModelInfo()).toMatchObject({
            contextLength: 64_000, contextLengthSource: 'declared',
        });
    });

    test('does not apply the public catalog to a compatible server or an unknown model', async () => {
        mockModels([{ id: 'gpt-6.2-sol' }, { id: 'gpt-6.9-fixture' }]);
        const local = createClient({ model: 'gpt-6.2-sol' });
        const unknown = createClient({ model: 'gpt-6.9-fixture', url: 'https://api.openai.com/v1' });
        for (const client of [local, unknown]) {
            expect(await client.getModelInfo()).toMatchObject({
                contextLength: 8192,
                contextLengthSource: 'assumed',
                capabilities: ['completion'],
                capabilitiesSource: 'assumed',
            });
        }
    });

    test('caches the probe per model id', async () => {
        const probe = mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 32768 }]);
        const client = createClient();
        await client.getModelInfo();
        await client.getModelInfo();
        expect(probe.calls()).toBe(1);
    });

    test('falls back to the conservative default when the endpoint has no metadata', async () => {
        mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model' }]);
        const client = createClient();
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(8192);
        expect(info.contextLengthSource).toBe('assumed');
        expect(info.capabilities).toContain('vision');
        expect(info.capabilitiesSource).toBe('inferred');
    });

    test('falls back to the conservative default when the probe fails', async () => {
        globalThis.fetch = mock(async () => {
            throw new Error('connection refused');
        }) as unknown as typeof globalThis.fetch;
        const client = createClient();
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(8192);
        expect(info.contextLengthSource).toBe('assumed');
        expect(info.capabilities).toContain('vision');
    });

    test('marks the completion-only baseline as assumed when no name rule matches', async () => {
        mockModels([{ id: 'house-model', object: 'model', max_model_len: 16384 }]);
        const info = await createClient({ model: 'house-model' }).getModelInfo();
        expect(info.capabilities).toEqual(['completion']);
        expect(info.capabilitiesSource).toBe('assumed');
        expect(info.contextLengthSource).toBe('endpoint');
    });

    test('a declared contextLength wins over the endpoint window', async () => {
        mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 131072 }]);
        const info = await createClient({ contextLength: 32768 }).getModelInfo();
        expect(info.contextLength).toBe(32768);
        expect(info.contextLengthSource).toBe('declared');
        // Capabilities were not declared, so inference still answers them.
        expect(info.capabilitiesSource).toBe('inferred');
    });

    test('declared capabilities replace the name inference', async () => {
        mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 131072 }]);
        const info = await createClient({ capabilities: ['tools'] }).getModelInfo();
        expect(info.capabilities).toEqual(['tools']);
        expect(info.capabilitiesSource).toBe('declared');
        expect(info.contextLength).toBe(131072);
        expect(info.contextLengthSource).toBe('endpoint');
    });

    test('declared values describe a model no name rule knows', async () => {
        mockModels([{ id: 'house-model', object: 'model' }]);
        const info = await createClient({
            model: 'house-model',
            contextLength: 65536,
            capabilities: ['completion', 'vision', 'tools'],
        }).getModelInfo();
        expect(info).toMatchObject({
            model: 'house-model',
            contextLength: 65536,
            contextLengthSource: 'declared',
            capabilities: ['completion', 'vision', 'tools'],
            capabilitiesSource: 'declared',
        });
    });

    test('does not probe /models when both values are declared', async () => {
        const probe = mockModels([{ id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 131072 }]);
        const info = await createClient({ contextLength: 4096, capabilities: [] }).getModelInfo();
        expect(probe.calls()).toBe(0);
        expect(info.contextLength).toBe(4096);
        expect(info.capabilities).toEqual([]);
        expect(info.capabilitiesSource).toBe('declared');
    });

    test('declared values describe the configured model only', async () => {
        mockModels([
            { id: 'gemma-4-26b-a4b-nvfp4', object: 'model', max_model_len: 131072 },
            { id: 'other-model', object: 'model', max_model_len: 16384 },
        ]);
        const client = createClient({ contextLength: 32768, capabilities: ['tools'] });
        const other = await client.getModelInfo('other-model');
        expect(other.contextLength).toBe(16384);
        expect(other.contextLengthSource).toBe('endpoint');
        expect(other.capabilitiesSource).not.toBe('declared');
        const own = await client.getModelInfo('gemma-4-26b-a4b-nvfp4');
        expect(own.contextLengthSource).toBe('declared');
    });

    test('the endpoint probe is shared with output bounding (one /models call)', async () => {
        let modelsCalls = 0;
        globalThis.fetch = mock(async (input: string | URL | Request) => {
            const url = String(input instanceof Request ? input.url : input);
            if (url.endsWith('/models')) {
                modelsCalls++;
                return new Response(
                    JSON.stringify({ object: 'list', data: [{ id: 'gemma-4-26b-a4b-nvfp4', max_model_len: 32768 }] }),
                    { status: 200, headers: { 'content-type': 'application/json' } },
                );
            }
            return new Response(
                JSON.stringify({
                    id: 'c1',
                    object: 'chat.completion',
                    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
                }),
                { status: 200, headers: { 'content-type': 'application/json' } },
            );
        }) as unknown as typeof globalThis.fetch;
        const client = createClient({ thinking: false });
        await client.chat([{ role: 'user', content: 'hi' }]);
        const info = await client.getModelInfo();
        expect(info.contextLength).toBe(32768);
        expect(modelsCalls).toBe(1);
    });
});

describe('OpenAICompatibleClient getModels', () => {
    let originalFetch: typeof globalThis.fetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    test('returns the ids the endpoint lists', async () => {
        globalThis.fetch = mock(async () =>
            new Response(JSON.stringify({ object: 'list', data: [{ id: 'served-a' }, { id: 'served-b' }] }), {
                status: 200,
                headers: { 'content-type': 'application/json' },
            }),
        ) as unknown as typeof globalThis.fetch;
        expect(await createClient().getModels()).toEqual(['served-a', 'served-b']);
    });

    test('an HTTP error rejects instead of reading as an empty list', async () => {
        globalThis.fetch = mock(async () =>
            new Response(JSON.stringify({ error: { message: 'unauthorized' } }), {
                status: 401,
                headers: { 'content-type': 'application/json' },
            }),
        ) as unknown as typeof globalThis.fetch;
        await expect(createClient().getModels()).rejects.toThrow();
    });

    test('a network failure rejects', async () => {
        globalThis.fetch = mock(async () => {
            throw new Error('connection refused');
        }) as unknown as typeof globalThis.fetch;
        await expect(createClient().getModels()).rejects.toThrow('connection refused');
    });
});
