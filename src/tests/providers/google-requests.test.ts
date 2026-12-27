/**
 * What GoogleClient puts on the wire for the Gemini API and Vertex AI: routes,
 * keys, call options, tools and tool results. The accepted shapes were checked
 * against Google's published API schemas and by sending request bodies to the
 * live endpoints, which validate the body before the key.
 */

import { afterEach, beforeEach, describe, expect, test } from 'bun:test';
import { GoogleClient, type GoogleClientOptions } from '../../providers/google.js';
import { geminiThinkingLevel, usesGeminiThinkingLevel } from '../../thinking.js';
import {
    AIModelApiType,
    type ChatOptions,
    type LLMChatMessage,
    type LLMToolDefinition,
} from '../../interfaces.js';

interface Sent {
    url: string;
    headers: Record<string, string>;
    body: Record<string, any>;
    signal?: AbortSignal | null;
}

const originalFetch = globalThis.fetch;
let sent: Sent[] = [];
let reply: () => Response;

const OK = { candidates: [{ content: { role: 'model', parts: [{ text: 'ok' }] }, index: 0 }] };
const json = (data: unknown) => () =>
    new Response(JSON.stringify(data), { headers: { 'Content-Type': 'application/json' } });
const stream = (...chunks: string[]) => () =>
    new Response(new ReadableStream({
        start(controller) {
            for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk));
            controller.close();
        },
    }), { headers: { 'Content-Type': 'text/event-stream' } });

beforeEach(() => {
    sent = [];
    reply = json(OK);
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
        sent.push({
            url: String(input),
            headers: { ...(init?.headers as Record<string, string>) },
            body: init?.body ? JSON.parse(init.body as string) : {},
            signal: init?.signal,
        });
        init?.signal?.throwIfAborted();
        return reply();
    }) as typeof fetch;
});
afterEach(() => {
    globalThis.fetch = originalFetch;
});

const gemini = (options: Partial<GoogleClientOptions> = {}) =>
    new GoogleClient({ model: 'gemini-3.8-flash', url: '', apiKey: 'secret-key', apiType: AIModelApiType.Google, ...options });
const vertex = (options: Partial<GoogleClientOptions> = {}) =>
    gemini({ apiType: AIModelApiType.Vertex, apiKey: 'access-token', ...options });
const HI: LLMChatMessage[] = [{ role: 'user', content: 'hi' }];

async function drain(client: GoogleClient, messages = HI, options?: ChatOptions, callOptions?: ChatOptions) {
    const events: unknown[] = [];
    const generator = client.chatStream(messages, options, callOptions);
    let next = await generator.next();
    while (!next.done) {
        events.push(next.value);
        next = await generator.next();
    }
    return { events, result: next.value };
}

const tool = (parameters: Record<string, unknown>, name = 'lookup'): LLMToolDefinition =>
    ({ type: 'function', function: { name, description: 'Look up', parameters } }) as unknown as LLMToolDefinition;
const LOOKUP = tool({ type: 'object', properties: { id: { type: 'string' } }, required: ['id'] });

describe('Vertex AI routes', () => {
    const PROJECT = 'https://europe-west4-aiplatform.googleapis.com/v1/projects/acme/locations/europe-west4/publishers/google/models/gemini-3.8-flash';

    test('chat, stream and embed go to the configured project and region on v1', async () => {
        const client = vertex({ projectId: 'acme', region: 'europe-west4' });
        await client.chat(HI);
        reply = stream();
        await drain(client);
        reply = json({ embedding: { values: [1] } });
        await client.embed('text');
        expect(sent.map(s => s.url)).toEqual([
            `${PROJECT}:generateContent`,
            `${PROJECT}:streamGenerateContent?alt=sse`,
            `${PROJECT}:embedContent`,
        ]);
        expect(sent.every(s => s.headers['Authorization'] === 'Bearer access-token')).toBe(true);
    });

    test('a configured url is the base that the model is added to', async () => {
        await vertex({ url: 'https://proxy.test/v1/projects/p/locations/l/publishers/google/' }).chat(HI);
        expect(sent[0]!.url).toBe('https://proxy.test/v1/projects/p/locations/l/publishers/google/models/gemini-3.8-flash:generateContent');
    });

    test('v1beta selects v1beta1, and the global region has no host prefix', async () => {
        await vertex({ projectId: 'acme', region: 'global', apiVersion: 'v1beta' }).chat(HI);
        expect(sent[0]!.url).toStartWith('https://aiplatform.googleapis.com/v1beta1/projects/acme/locations/global/');
    });

    test('models are listed on the publisher route, with the project in a header', async () => {
        reply = json({ publisherModels: [{ name: 'publishers/google/models/gemini-3.8-flash' }] });
        const models = await vertex({ projectId: 'acme', region: 'europe-west4' }).getModels();
        expect(models).toEqual(['gemini-3.8-flash']);
        expect(sent[0]!.url).toStartWith('https://europe-west4-aiplatform.googleapis.com/v1beta1/publishers/google/models?');
        expect(sent[0]!.headers['x-goog-user-project']).toBe('acme');
    });

    test('no service tier is sent: the Vertex AI request has no such field', async () => {
        await vertex({ projectId: 'acme', serviceTier: 'flex' }).chat(HI);
        expect(sent[0]!.body).not.toHaveProperty('service_tier');
    });
});

describe('Gemini API routes', () => {
    test('the key goes in a header and never in a URL', async () => {
        const client = gemini();
        await client.chat(HI);
        reply = stream();
        await drain(client);
        reply = json({ models: [{ name: 'models/gemini-3.8-flash' }] });
        expect(await client.getModels()).toEqual(['gemini-3.8-flash']);
        expect(sent).toHaveLength(3);
        for (const request of sent) {
            expect(request.url).not.toContain('secret-key');
            expect(request.headers['x-goog-api-key']).toBe('secret-key');
        }
    });

    test('a configured url may be the API base or the full model URL', async () => {
        await gemini({ url: 'https://proxy.test/v1beta' }).chat(HI);
        await gemini({ url: 'https://proxy.test/v1beta/models/pinned' }).chat(HI);
        expect(sent.map(s => s.url)).toEqual([
            'https://proxy.test/v1beta/models/gemini-3.8-flash:generateContent',
            'https://proxy.test/v1beta/models/pinned:generateContent',
        ]);
    });

    test('a per-call model picks the URL and the thinking field', async () => {
        await gemini().chat(HI, { model: 'gemini-2.5-flash', thinking: 'low' });
        expect(sent[0]!.url).toContain('/models/gemini-2.5-flash:');
        expect(sent[0]!.body['generationConfig'].thinkingConfig).toEqual({ thinkingBudget: 2048, includeThoughts: true });
    });

    test('tiers are sent in lower case, and a call overrides the default', async () => {
        const client = gemini({ serviceTier: 'priority' });
        await client.chat(HI);
        await client.chat(HI, { serviceTier: 'flex' });
        await client.chat(HI, { serviceTier: 'standard' });
        expect(sent.map(s => s.body['service_tier'])).toEqual(['priority', 'flex', undefined]);
    });
});

describe('call options', () => {
    test('chat and chatStream keep both the parameters and the options of a three-argument call', async () => {
        const parameters = { temperature: 0.2, top_p: 0.9, stop: 'END', num_ctx: 8192 } as ChatOptions;
        const options: ChatOptions = { tools: [LOOKUP], toolChoice: 'required', maxTokens: 50, thinking: undefined };
        const client = gemini();
        await client.chat(HI, parameters, options);
        reply = stream();
        await drain(client, HI, parameters, options);
        expect(sent).toHaveLength(2);
        for (const { body } of sent) {
            // `num_ctx` is another server's knob: Gemini answers an unknown field with HTTP 400.
            expect(body['generationConfig']).toEqual({ temperature: 0.2, topP: 0.9, stopSequences: ['END'], maxOutputTokens: 50 });
            expect(body['tools'][0].functionDeclarations[0].name).toBe('lookup');
            expect(body['toolConfig']).toEqual({ functionCallingConfig: { mode: 'ANY' } });
        }
    });

    test('an abort signal stops chat and chatStream', async () => {
        const client = gemini();
        const signal = AbortSignal.abort();
        await expect(client.chat(HI, { signal })).rejects.toThrow();
        await expect(drain(client, HI, undefined, { signal })).rejects.toThrow();
    });

    test('an abort during a stream ends it', async () => {
        const controller = new AbortController();
        // As fetch does: an abort fails the body that is being read.
        reply = () => new Response(new ReadableStream({
            start(c) {
                c.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(OK)}\n\n`));
                sent.at(-1)!.signal!.addEventListener('abort', () => c.error(new DOMException('Aborted', 'AbortError')));
            },
        }));
        const generator = gemini().chatStream(HI, undefined, { signal: controller.signal });
        expect((await generator.next()).value).toEqual({ type: 'text', content: 'ok' });
        controller.abort();
        await expect(generator.next()).rejects.toThrow();
    });

    test('tool choice maps to the function-calling mode, and is left out without tools', async () => {
        const client = gemini();
        for (const toolChoice of ['auto', 'required', 'none'] as const) await client.chat(HI, { tools: [LOOKUP], toolChoice });
        await client.chat(HI, { tools: [], toolChoice: 'none' });
        expect(sent.map(s => s.body['toolConfig']?.functionCallingConfig.mode)).toEqual(['AUTO', 'ANY', 'NONE', undefined]);
    });
});

describe('tools', () => {
    const declare = async (definition: LLMToolDefinition) => {
        await gemini().chat(HI, { tools: [definition] });
        return sent.at(-1)!.body['tools'][0].functionDeclarations[0];
    };

    test('a schema within the Gemini subset is sent as parameters', async () => {
        expect(await declare(LOOKUP)).toEqual({
            name: 'lookup',
            description: 'Look up',
            parameters: { type: 'object', properties: { id: { type: 'string' } }, required: ['id'] },
        });
    });

    test.each([
        ['additionalProperties', { type: 'object', properties: { a: { type: 'string' } }, additionalProperties: false }],
        ['a list of types', { type: ['string', 'null'] }],
        ['a numeric enum', { type: 'integer', enum: [1, 2] }],
        ['const', { const: 'x' }],
        ['a free-form object', { type: 'object' }],
        ['an untyped array', { type: 'array' }],
        ['a format Gemini does not know', { type: 'string', format: 'uri' }],
        ['a nested keyword', { type: 'array', items: { type: 'object', properties: { b: { oneOf: [{ type: 'string' }] } } } }],
    ])('%s goes through parametersJsonSchema unchanged', async (_name, property) => {
        const schema = { type: 'object', properties: { value: property }, required: ['value'] };
        expect(await declare(tool(schema))).toEqual({ name: 'lookup', description: 'Look up', parametersJsonSchema: schema });
    });

    test('a tool without arguments declares no parameters', async () => {
        expect(await declare(tool({ type: 'object', properties: {} }))).toEqual({ name: 'lookup', description: 'Look up' });
    });

    test('results carry the function name, share one turn, and are always objects', async () => {
        const call = (id: string, name: string) => ({ id, type: 'function' as const, function: { name, arguments: '{}' } });
        await gemini().chat([
            ...HI,
            { role: 'assistant', content: '', tool_calls: [call('call_1', 'list'), call('call_2', 'count'), call('call_3', 'read')] },
            { role: 'tool', content: '[1,2]', tool_call_id: 'call_1' },
            { role: 'tool', content: '{"n":2}', tool_call_id: 'call_2' },
            { role: 'tool', content: 'plain text', tool_call_id: 'call_3' },
            { role: 'assistant', content: 'done' },
            { role: 'tool', content: '7', tool_call_id: 'call_2' },
        ]);
        const contents = sent[0]!.body['contents'];
        expect(contents.map((c: { role: string }) => c.role)).toEqual(['user', 'model', 'user', 'model', 'user']);
        expect(contents[2].parts).toEqual([
            { functionResponse: { name: 'list', response: { result: [1, 2] } } },
            { functionResponse: { name: 'count', response: { n: 2 } } },
            { functionResponse: { name: 'read', response: { result: 'plain text' } } },
        ]);
        expect(contents[4].parts).toEqual([{ functionResponse: { name: 'count', response: { result: 7 } } }]);
    });
});

describe('Gemini usage accounting', () => {
    for (const [name, create] of [
        ['AI Studio', () => gemini()],
        ['Vertex AI', () => vertex({ projectId: 'acme', region: 'global' })],
    ] as const) {
        test(`${name} includes thinking in output and tool prompts in input exactly once`, async () => {
            reply = json({
                ...OK,
                usageMetadata: {
                    promptTokenCount: 100, cachedContentTokenCount: 60, toolUsePromptTokenCount: 7,
                    candidatesTokenCount: 8, thoughtsTokenCount: 85, totalTokenCount: 200,
                },
            });
            const response = await create().chat(HI);
            expect(response.message.content).toBe('ok');
            expect(response.usage).toEqual({
                inputTokens: 107, outputTokens: 93, totalTokens: 200, reasoningTokens: 85, cachedTokens: 60,
            });
        });

        test(`${name} uses the latest cumulative streaming counts, including a usage-only frame`, async () => {
            const frame = (data: unknown) => `data: ${JSON.stringify(data)}\n\n`;
            reply = stream(
                frame({ ...OK, usageMetadata: { promptTokenCount: 40, cachedContentTokenCount: 10,
                    candidatesTokenCount: 1, thoughtsTokenCount: 19, totalTokenCount: 60 } }),
                frame({ usageMetadata: { candidatesTokenCount: 4, thoughtsTokenCount: 26, totalTokenCount: 70 } }),
            );
            const { result } = await drain(create());
            expect(result).toMatchObject({
                message: { content: 'ok' },
                usage: { inputTokens: 40, outputTokens: 30, totalTokens: 70, reasoningTokens: 26, cachedTokens: 10 },
            });
        });

        test(`${name} counts a thinking-only response when the candidate count and total are omitted`, async () => {
            reply = json({
                candidates: [{ finishReason: 'MAX_TOKENS', index: 0 }],
                usageMetadata: { promptTokenCount: 20, thoughtsTokenCount: 12 },
            });
            expect((await create().chat(HI)).usage).toMatchObject({
                inputTokens: 20, outputTokens: 12, totalTokens: 32, reasoningTokens: 12,
            });
        });
    }

    test('a partial final update replaces the totals without losing earlier input counts', async () => {
        reply = stream(
            'data: {"usageMetadata":{"promptTokenCount":18,"thoughtsTokenCount":2,"totalTokenCount":20}}\n\n',
            'data: {"usageMetadata":{"thoughtsTokenCount":9}}\n\n',
        );
        expect((await drain(gemini())).result).toMatchObject({
            usage: { inputTokens: 18, outputTokens: 9, totalTokens: 27, reasoningTokens: 9 },
        });
    });

    test('no thinking breakdown leaves output unchanged and no usage stays absent', async () => {
        reply = json({ ...OK, usageMetadata: { promptTokenCount: 12, candidatesTokenCount: 3, totalTokenCount: 15 } });
        const usage = (await gemini().chat(HI)).usage;
        expect(usage).toMatchObject({ inputTokens: 12, outputTokens: 3, totalTokens: 15 });
        expect(usage?.reasoningTokens).toBeUndefined();
        reply = json(OK);
        expect((await gemini().chat(HI)).usage).toBeUndefined();
    });
});

describe('streaming', () => {
    test('events split across chunks and a last event without a line end all arrive', async () => {
        const event = (parts: unknown[], extra = {}) => `data: ${JSON.stringify({ candidates: [{ content: { parts } }], ...extra })}`;
        const first = `${event([{ text: 'plan', thought: true }, { text: 'Hel' }])}\r\n\r\n`;
        const last = event([{ text: 'lo' }, { functionCall: { name: 'lookup', args: { id: '1' } } }], {
            usageMetadata: { promptTokenCount: 3, candidatesTokenCount: 2, totalTokenCount: 5 },
        });
        reply = stream(first.slice(0, 25), first.slice(25) + last.slice(0, 40), last.slice(40));
        const { events, result } = await drain(gemini());
        expect(events).toMatchObject([
            { type: 'thinking', content: 'plan' },
            { type: 'text', content: 'Hel' },
            { type: 'text', content: 'lo' },
            { type: 'tool_call', calls: [{ function: { name: 'lookup', arguments: '{"id":"1"}' } }] },
        ]);
        expect(result).toMatchObject({ message: { content: 'Hello' }, reasoning: 'plan', usage: { totalTokens: 5 } });
    });
});

describe('thinking levels', () => {
    test.each([
        // Off is the lowest level the model accepts.
        ['gemini-3.8-flash', { enabled: false }, 'LOW'],
        ['gemini-4-neon', { enabled: false }, 'LOW'],
        ['gemini-helium', { enabled: false }, 'MINIMAL'],
        ['gemini-3.5-flash-lite', { enabled: false }, 'MINIMAL'],
        ['gemini-4-neon', { enabled: true, level: 'max' }, 'XHIGH'],
        ['gemini-3.8-flash', { enabled: true, level: 'xhigh' }, 'HIGH'],
        ['gemini-4-carbon', { enabled: true, level: 'xhigh' }, 'HIGH'],
        ['gemini-3-pro-preview', { enabled: true, level: 'medium' }, 'HIGH'],
        ['gemini-3.8-flash', { enabled: true }, undefined],
    ] as const)('%s with %o', (model, thinking, level) => {
        expect(geminiThinkingLevel(model, thinking)).toBe(level);
    });

    test('Gemini 2.x and Gemma keep the budget', () => {
        const models = ['gemini-helium', 'gemini-4-neon', 'gemini-3-pro', 'gemini-2.5-flash', 'gemini-1.5-pro', 'gemma-4-31b-it'];
        expect(models.map(usesGeminiThinkingLevel)).toEqual([true, true, true, false, false, false]);
    });
});
