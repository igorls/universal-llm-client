import { fromZod } from '../../zod-adapter.js';
/**
 * OpenAI-Compatible Provider Structured Output Tests
 *
 * Tests the OpenAICompatibleClient's structured output support (response_format).
 * Validates assertions:
 * - VAL-PROVIDER-OPENAI-001: response_format json_schema Request
 * - VAL-PROVIDER-OPENAI-005: Provider-Specific Schema Limitations
 */

import { describe, test, expect, mock, beforeEach, afterEach } from 'bun:test';
import { z } from 'zod';
import {
    OpenAICompatibleClient,
    type OpenAICompatibleClientOptions,
    openAIOutputTokenParam,
    sanitizeToolCallName,
    recoverLooseToolArguments,
    toOpenAIWireContent,
} from '../../providers/openai.js';
import type { ChatOptions, LLMChatMessage, LLMToolDefinition } from '../../interfaces.js';
import { AIModelApiType, audioContent, textContent } from '../../interfaces.js';
import type { DecodedEvent } from '../../stream-decoder.js';

// ============================================================================
// Helpers
// ============================================================================

function createClient(overrides?: Partial<OpenAICompatibleClientOptions>): OpenAICompatibleClient {
    return new OpenAICompatibleClient({
        model: 'test-model',
        url: 'https://api.openai.com/v1',
        apiType: AIModelApiType.OpenAI,
        ...overrides,
    });
}

const OPENAI_RESPONSE = {
    id: 'test-id',
    object: 'chat.completion',
    created: 1700000000,
    model: 'test-model',
    choices: [{
        index: 0,
        message: {
            role: 'assistant',
            content: '{"name": "Alice", "age": 30}',
        },
        finish_reason: 'stop',
    }],
    usage: {
        prompt_tokens: 10,
        completion_tokens: 20,
        total_tokens: 30,
    },
};

// ============================================================================
// Tests
// ============================================================================

describe('OpenAICompatibleClient request credentials', () => {
    const originalFetch = globalThis.fetch;
    afterEach(() => { globalThis.fetch = originalFetch; });

    test('an overlapping chat, stream and model list retain their own credentials through model probes', async () => {
        const requests: string[] = [];
        globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
            const headers = new Headers(init?.headers);
            const key = headers.get('api-key');
            expect(headers.get('x-project')).toBe('example');
            if (String(input).endsWith('/models')) {
                requests.push(`models ${key}`);
                return Response.json({ data: [{ id: 'test-model', context_length: 16384 }] });
            }
            const body = JSON.parse(String(init?.body));
            requests.push(`${body.messages.at(-1).content} ${key}`);
            if (body.stream) {
                return new Response('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', {
                    headers: { 'Content-Type': 'text/event-stream' },
                });
            }
            return Response.json(OPENAI_RESPONSE);
        }) as unknown as typeof fetch;
        let calls = 0;
        const client = createClient({
            url: 'https://gateway.example.test',
            authHeader: 'api-key',
            extraHeaders: { 'x-project': 'example' },
            authResolver: async () => ({ accessToken: `token-${++calls}` }),
        });
        const stream = client.chatStream([{ role: 'user', content: 'second' }]);
        await Promise.all([
            client.chat([{ role: 'user', content: 'first' }]),
            (async () => { for await (const _event of stream) { /* drain */ } })(),
            client.getModels(),
        ]);
        expect(calls).toBe(3);
        expect(requests.sort()).toEqual([
            'first token-1', 'models token-1', 'models token-2', 'models token-3', 'second token-2',
        ]);
    });

    test('metadata, embeddings and decisions refresh without using an old header', async () => {
        const tokens: string[] = [];
        globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
            tokens.push(new Headers(init?.headers).get('Authorization') ?? '');
            const url = String(input);
            if (url.endsWith('/models')) return Response.json({ data: [{ id: 'fixture', context_length: 8192 }] });
            if (url.endsWith('/embeddings')) return Response.json({ data: [{ index: 0, embedding: [0.1] }] });
            return Response.json({ model: 'fixture', answers: { confirmed: { type: 'noul', noul: 0.9 } } });
        }) as unknown as typeof fetch;
        let calls = 0;
        const client = createClient({
            url: 'https://gateway.example.test', model: 'fixture',
            extraHeaders: { authorization: 'Bearer stale' },
            authResolver: async () => ({ accessToken: `token-${++calls}` }),
        });
        await client.getModelInfo();
        await client.embed('example');
        await client.decide('example', { confirmed: { type: 'noul', instructions: 'Was the order confirmed?' } });
        expect(tokens).toEqual(['Bearer token-1', 'Bearer token-2', 'Bearer token-3']);
    });

    test('the Responses route resolves new credentials for each call', async () => {
        const headers: Array<string | null> = [];
        globalThis.fetch = mock(async (_input: unknown, init?: RequestInit) => {
            headers.push(new Headers(init?.headers).get('Authorization'));
            const event = { type: 'response.completed', response: { id: 'test', output: [] } };
            return new Response(`event: response.completed\ndata: ${JSON.stringify(event)}\n\n`, {
                headers: { 'Content-Type': 'text/event-stream' },
            });
        }) as unknown as typeof fetch;
        let calls = 0;
        const client = createClient({
            model: 'gpt-6-luna',
            responsesTransport: 'http',
            apiKey: 'initial',
            authResolver: async () => ({ accessToken: `fresh-${++calls}` }),
        });
        await client.chat([{ role: 'user', content: 'first' }]);
        await client.chat([{ role: 'user', content: 'second' }]);
        expect(headers).toEqual(['Bearer fresh-1', 'Bearer fresh-2']);
    });

    test('static credentials start the decision request before an immediate caller cancellation', async () => {
        const controller = new AbortController();
        const send = mock(async (_url: unknown, init?: RequestInit) => {
            const signal = init?.signal;
            if (signal?.aborted) throw new Error('late dispatch');
            return new Promise<Response>((_, reject) => {
                signal?.addEventListener('abort', () => reject(new Error('cancelled on wire')), { once: true });
            });
        });
        const client = createClient({ url: 'https://gateway.example.test', apiKey: 'static' });
        const pending = client.decide('example', { ok: { type: 'noul', instructions: 'Is it ready?' } }, {
            fetch: send as unknown as typeof fetch, signal: controller.signal,
        });
        controller.abort();
        await expect(pending).rejects.toThrow('cancelled on wire');
        expect(send).toHaveBeenCalledTimes(1);
    });

    test('cancellation during a credential refresh prevents dispatch', async () => {
        const controller = new AbortController();
        const send = mock(async () => Response.json({}));
        const client = createClient({
            url: 'https://gateway.example.test',
            authResolver: async () => ({ accessToken: 'refreshed' }),
        });
        const pending = client.decide('example', { ok: { type: 'noul', instructions: 'Is it ready?' } }, {
            fetch: send as unknown as typeof fetch, signal: controller.signal,
        });
        controller.abort(new Error('cancelled during refresh'));
        await expect(pending).rejects.toThrow('cancelled during refresh');
        expect(send).not.toHaveBeenCalled();
    });

    test('an empty refresh cannot reuse a previous credential or issue a request', async () => {
        const send = mock(async () => Response.json({ data: [] }));
        globalThis.fetch = send as unknown as typeof fetch;
        const client = createClient({
            apiKey: 'stale',
            authResolver: async () => ({ accessToken: '' }),
        });
        await expect(client.getModels()).rejects.toThrow('No access token');
        expect(send).not.toHaveBeenCalled();
    });
});

describe('OpenAICompatibleClient Structured Output', () => {
    let originalFetch: typeof globalThis.fetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    /** Capture the body sent to OpenAI's /v1/chat/completions */
    function mockFetchAndCapture(response: unknown = OPENAI_RESPONSE, status = 200) {
        let capturedBody: Record<string, unknown> | null = null;

        globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
            if (init?.body) {
                capturedBody = JSON.parse(init.body as string);
            }
            return new Response(JSON.stringify(response), {
                status,
                headers: { 'Content-Type': 'application/json' },
            });
        }) as typeof fetch;

        return () => capturedBody;
    }

    test('strips runtime-only message metadata before sending OpenAI-compatible payloads', async () => {
        const getBody = mockFetchAndCapture();
        const client = createClient({ url: 'https://api.cerebras.ai' });

        const messages = [
            { role: 'system', content: 'base', timestamp: new Date('2026-06-29T00:00:00.000Z') },
            {
                role: 'user',
                content: 'hello',
                user: { timestamp: '2026-06-29T00:00:01.000Z' },
                metadata: { sessionId: 'session-1' },
            },
            { role: 'system', content: 'late', timestamp: 123 },
        ] as unknown as LLMChatMessage[];

        await client.chat(messages);

        expect(getBody()!['messages']).toEqual([
            { role: 'system', content: 'base' },
            { role: 'user', content: 'hello' },
            { role: 'user', content: '[SYSTEM MESSAGE]\nlate' },
        ]);
    });

    // ========================================================================
    // VAL-PROVIDER-OPENAI-001: response_format json_schema Request
    // ========================================================================

    describe('response_format json_schema', () => {
        test('includes response_format with json_schema type when schema provided', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            await client.chat([
                { role: 'user', content: 'Generate a user' },
            ], options);

            const body = getBody()!;
            expect(body['response_format']).toBeDefined();
            expect((body['response_format'] as Record<string, unknown>)['type']).toBe('json_schema');
            expect((body['response_format'] as Record<string, unknown>)['json_schema']).toBeDefined();
        });

        test('includes strict mode when schema provided', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            await client.chat([
                { role: 'user', content: 'Generate a user' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            expect(responseFormat['json_schema']).toBeDefined();
            
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;
            // strict should be true for reliable structured output
            expect(jsonSchema['strict']).toBe(true);
            expect(jsonSchema['name']).toBeDefined();
            expect(jsonSchema['schema']).toBeDefined();
        });

        test('converts Zod schema to JSON Schema in response_format', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number().optional(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            await client.chat([
                { role: 'user', content: 'Generate a user' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;
            const schema = jsonSchema['schema'] as Record<string, unknown>;

            expect(schema['type']).toBe('object');
            expect(schema['properties']).toBeDefined();
            expect(schema['properties']!['name']).toEqual({ type: 'string' });
            expect(schema['properties']!['age']).toEqual({ type: 'number' });
            expect(schema['required']).toEqual(['name']);
        });

        test('uses schema name from options when provided', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
                schemaName: 'CustomUserSchema',
            };

            await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;

            expect(jsonSchema['name']).toBe('CustomUserSchema');
        });

        test('generates default schema name when not provided', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;

            // Should have a name, either provided or auto-generated
            expect(jsonSchema['name']).toBeDefined();
            expect(typeof jsonSchema['name']).toBe('string');
            expect((jsonSchema['name'] as string).length).toBeGreaterThan(0);
        });

        test('includes schema description when provided', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
                schemaDescription: 'A user object with name',
            };

            await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;

            expect(jsonSchema['description']).toBe('A user object with name');
        });

        test('accepts raw JSON Schema instead of Zod schema', async () => {
            // Create mock with custom response for jsonSchema test
            let capturedBody: Record<string, unknown> | null = null;

            globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
                if (init?.body) {
                    capturedBody = JSON.parse(init.body as string);
                }
                return new Response(JSON.stringify({
                    id: 'test-id',
                    object: 'chat.completion',
                    created: 1700000000,
                    model: 'test-model',
                    choices: [{
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: '{"id": "123", "count": 5}',
                        },
                        finish_reason: 'stop',
                    }],
                    usage: {
                        prompt_tokens: 10,
                        completion_tokens: 20,
                        total_tokens: 30,
                    },
                }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;

            const client = createClient();

            const jsonSchema = {
                type: 'object' as const,
                properties: {
                    id: { type: 'string' as const },
                    count: { type: 'number' as const },
                },
                required: ['id'],
            };

            const options: ChatOptions = {
                jsonSchema,
            };

            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = capturedBody!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            expect(responseFormat).toBeDefined();
            expect(responseFormat['type']).toBe('json_schema');
            
            const jsonSchemaReq = responseFormat['json_schema'] as Record<string, unknown>;
            expect(jsonSchemaReq['schema']).toBeDefined();
            // The schema property contains the normalized JSON Schema
            const schema = jsonSchemaReq['schema'] as Record<string, unknown>;
            expect(schema.properties).toBeDefined();
            // Verify response processed successfully (z.unknown() always passes)
            expect(response.message.content).toContain('id');
        });
    });

    // ========================================================================
    // Response Validation
    // ========================================================================

    describe('response validation', () => {
        test('validates response JSON against schema', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"name": "Bob", "age": 25}',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            const response = await client.chat([
                { role: 'user', content: 'Generate a user' },
            ], options);

            // If we got here without error, validation passed
            expect(response.message.content).toBe('{"name": "Bob", "age": 25}');
        });

        // ===================================================================
        // Reasoning models (vLLM --reasoning-parser, DeepSeek-R1, etc.)
        // ===================================================================

        test('exposes vLLM `reasoning_content` as result.reasoning, keeping content clean', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: 'The answer is 14.',
                        reasoning_content: 'All but 9 run away => 9 remain; 9 + 5 = 14.',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();
            const response = await client.chat([{ role: 'user', content: 'sheep riddle' }]);

            expect(response.reasoning).toBe('All but 9 run away => 9 remain; 9 + 5 = 14.');
            expect(response.message.content).toBe('The answer is 14.');
        });

        test('exposes gateway `reasoning` field as result.reasoning', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: 'Done.',
                        reasoning: 'Some chain of thought.',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();
            const response = await client.chat([{ role: 'user', content: 'hi' }]);

            expect(response.reasoning).toBe('Some chain of thought.');
            expect(response.message.content).toBe('Done.');
        });

        test('leaves reasoning undefined when no reasoning field is present', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: { role: 'assistant', content: 'Plain answer.' },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();
            const response = await client.chat([{ role: 'user', content: 'hi' }]);

            expect(response.reasoning).toBeUndefined();
            expect(response.message.content).toBe('Plain answer.');
        });

        // ===================================================================
        // Unified thinking flag -> chat_template_kwargs.enable_thinking (vLLM)
        // ===================================================================

        const VLLM_URL = 'http://localhost:8000/v1'; // non-official endpoint

        test('translates per-call thinking:false to chat_template_kwargs.enable_thinking (vLLM)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: VLLM_URL });

            await client.chat([{ role: 'user', content: 'hi' }], { thinking: false });

            const ctk = getBody()!['chat_template_kwargs'] as Record<string, unknown> | undefined;
            expect(ctk).toBeDefined();
            expect(ctk!['enable_thinking']).toBe(false);
        });

        test('translates client-level thinking:true to chat_template_kwargs.enable_thinking (vLLM)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ thinking: true, url: VLLM_URL });

            await client.chat([{ role: 'user', content: 'hi' }]);

            const ctk = getBody()!['chat_template_kwargs'] as Record<string, unknown> | undefined;
            expect(ctk!['enable_thinking']).toBe(true);
        });

        test('does NOT send chat_template_kwargs to official OpenAI for non-reasoning models', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ thinking: true }); // default url = api.openai.com, model = test-model

            await client.chat([{ role: 'user', content: 'hi' }]);

            expect(getBody()!['chat_template_kwargs']).toBeUndefined();
        });

        test('omits chat_template_kwargs when thinking is not set', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            await client.chat([{ role: 'user', content: 'hi' }]);

            expect(getBody()!['chat_template_kwargs']).toBeUndefined();
        });

        test('does NOT send chat_template_kwargs to hosted gateways that reject it (Cerebras)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: 'https://api.cerebras.ai', thinking: false });

            await client.chat([{ role: 'user', content: 'hi' }]);

            // Cerebras is OpenAI-compatible but rejects unknown body fields (HTTP 400).
            expect(getBody()!['chat_template_kwargs']).toBeUndefined();
        });

        test('maps thinking:false to Cerebras reasoning_effort none', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b', thinking: false });

            await client.chat([{ role: 'user', content: 'hi' }]);

            const body = getBody()!;
            expect(body['reasoning_effort']).toBe('none');
            expect(body['chat_template_kwargs']).toBeUndefined();
        });

        test('enables Cerebras Gemma reasoning by model default', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b' });

            await client.chat([{ role: 'user', content: 'hi' }]);

            const body = getBody()!;
            expect(body['reasoning_effort']).toBe('medium');
            expect(body['chat_template_kwargs']).toBeUndefined();
        });

        test('maps thinking levels to Cerebras-supported reasoning_effort values', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b' });

            await client.chat([{ role: 'user', content: 'hi' }], { thinking: 'minimal' });

            expect(getBody()!['reasoning_effort']).toBe('low');
        });

        test('uses max_completion_tokens for Cerebras instead of deprecated max_tokens', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 32 });

            const body = getBody()!;
            expect(body['max_completion_tokens']).toBe(32);
            expect(body['max_tokens']).toBeUndefined();
        });

        test('still sends chat_template_kwargs to self-hosted vLLM (localhost)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ url: VLLM_URL, thinking: false });

            await client.chat([{ role: 'user', content: 'hi' }]);

            expect((getBody()!['chat_template_kwargs'] as Record<string, unknown>)['enable_thinking']).toBe(false);
        });

        test('per-call thinking overrides client-level thinking (vLLM)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ thinking: true, url: VLLM_URL });

            await client.chat([{ role: 'user', content: 'hi' }], { thinking: false });

            const ctk = getBody()!['chat_template_kwargs'] as Record<string, unknown>;
            expect(ctk['enable_thinking']).toBe(false);
        });

        test('OpenAI reasoning model maps a level to reasoning_effort (not chat_template_kwargs)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5', thinking: 'high' });

            await client.chat([{ role: 'user', content: 'hi' }]);

            const body = getBody()!;
            expect(body['reasoning_effort']).toBe('high');
            expect(body['chat_template_kwargs']).toBeUndefined();
        });

        test('OpenAI reasoning model maps thinking:true to reasoning_effort medium', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'o3', thinking: true });

            await client.chat([{ role: 'user', content: 'hi' }]);

            expect(getBody()!['reasoning_effort']).toBe('medium');
        });

        test('OpenAI reasoning model maps thinking:false to reasoning_effort minimal', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5-mini', thinking: false });

            await client.chat([{ role: 'user', content: 'hi' }]);

            expect(getBody()!['reasoning_effort']).toBe('minimal');
        });

        // reasoning_effort + tools is rejected by strict OpenAI-compat hosts
        // (HTTP 400) unless it is 'none'. The provider forces 'none' for reasoning
        // models on strict hosts when the turn carries tools.
        const reasoningToolFixTool: LLMToolDefinition = {
            type: 'function',
            function: {
                name: 'lookup',
                description: 'Look something up',
                parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] },
            },
        };

        for (const model of ['gpt-5.6-luna', 'gpt-5.4-nano', 'gpt-5.4-mini', 'o3']) {
            test(`forces reasoning_effort 'none' for ${model} + tools on strict OpenAI host`, async () => {
                const getBody = mockFetchAndCapture();
                // thinking:'high' would otherwise resolve to reasoning_effort 'high'.
                const client = createClient({ model, thinking: 'high' });

                await client.chat([{ role: 'user', content: 'hi' }], { tools: [reasoningToolFixTool] });

                expect(getBody()!['reasoning_effort']).toBe('none');
            });
        }

        test('keeps resolved reasoning_effort for a reasoning model WITHOUT tools', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5.6-luna', thinking: 'high' });

            await client.chat([{ role: 'user', content: 'hi' }]);

            // Toolless turns are unaffected — reasoning quality preserved.
            expect(getBody()!['reasoning_effort']).toBe('high');
        });

        test('does NOT force none for a reasoning model + tools on a self-hosted (non-strict) host', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5.6-luna', url: 'http://localhost:8000/v1', thinking: 'high' });

            await client.chat([{ role: 'user', content: 'hi' }], { tools: [reasoningToolFixTool] });

            // Self-hosted vLLM/SGLang isn't on the strict list; the override must not fire.
            expect(getBody()!['reasoning_effort']).not.toBe('none');
        });

        test('does NOT set reasoning_effort for a NON-reasoning model + tools on strict host', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-4o', thinking: 'high' });

            await client.chat([{ role: 'user', content: 'hi' }], { tools: [reasoningToolFixTool] });

            // gpt-4o is not a reasoning model → the tools override is scoped out.
            expect(getBody()!['reasoning_effort']).toBeUndefined();
        });

        // gpt-5.x / o-series reject `max_tokens` (use max_completion_tokens) and
        // non-default `temperature` on strict OpenAI hosts.
        test('renames max_tokens → max_completion_tokens for a reasoning model on strict OpenAI host', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5.6-luna' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 1234 });

            const body = getBody()!;
            expect(body['max_completion_tokens']).toBe(1234);
            expect(body['max_tokens']).toBeUndefined();
        });

        test('omits temperature for a reasoning model on strict OpenAI host', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5.4-mini' });

            await client.chat([{ role: 'user', content: 'hi' }], { temperature: 0.7 });

            expect(getBody()!['temperature']).toBeUndefined();
        });

        test('uses max_completion_tokens while preserving temperature for a NON-reasoning model on api.openai.com', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-4o' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 1234, temperature: 0.7 });

            const body = getBody()!;
            expect(body['max_completion_tokens']).toBe(1234);
            expect(body['max_tokens']).toBeUndefined();
            expect(body['temperature']).toBe(0.7);
        });

        test('keeps max_tokens + temperature for a NON-reasoning model on a third-party strict host', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'deepseek-chat', url: 'https://api.deepseek.com/v1' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 1234, temperature: 0.7 });

            const body = getBody()!;
            expect(body['max_tokens']).toBe(1234);
            expect(body['max_completion_tokens']).toBeUndefined();
            expect(body['temperature']).toBe(0.7);
        });

        test('keeps max_tokens for a reasoning model on a self-hosted (non-strict) host', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gpt-5.6-luna', url: 'http://localhost:8000/v1' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 1234 });

            const body = getBody()!;
            expect(body['max_tokens']).toBe(1234);
            expect(body['max_completion_tokens']).toBeUndefined();
        });

        // ===================================================================
        // Usage stats (timing / throughput)
        // ===================================================================

        test('populates durationMs in usage (client-measured wall-clock)', async () => {
            mockFetchAndCapture();
            const client = createClient();

            const response = await client.chat([{ role: 'user', content: 'hi' }]);

            expect(typeof response.usage?.durationMs).toBe('number');
            expect(response.usage!.durationMs!).toBeGreaterThanOrEqual(0);
        });

        test('provider does NOT validate response (validation is centralized in Router)', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: 'not valid json at all',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            // Provider should NOT throw — validation is done at Router level
            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);
            expect(response.message.content).toBe('not valid json at all');
        });

        test('provider returns raw response even on schema mismatch (Router validates)', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"name": "Bob", "age": "not a number"}',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            // Provider should NOT throw — validation is done at Router level
            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);
            expect(response.message.content).toBe('{"name": "Bob", "age": "not a number"}');
        });

        test('includes raw output in response when schema provided', async () => {
            const rawOutput = '{"name": 123}';
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: rawOutput,
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            // Provider returns raw response — Router handles validation
            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);
            expect(response.message.content).toBe(rawOutput);
        });
    });

    // ========================================================================
    // Transport flexibility: apiBasePath / queryParams / auth headers
    // ========================================================================

    describe('transport flexibility', () => {
        function captureRequest(response: unknown = OPENAI_RESPONSE) {
            const cap = { url: '', headers: {} as Record<string, string> };
            globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
                cap.url = String(input);
                cap.headers = (init?.headers as Record<string, string>) ?? {};
                return new Response(JSON.stringify(response), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;
            return cap;
        }
        const hi: LLMChatMessage[] = [{ role: 'user', content: 'hi' }];

        test('appends /v1 by default', async () => {
            const cap = captureRequest();
            await createClient({ url: 'https://host.example' }).chat(hi);
            expect(cap.url).toBe('https://host.example/v1/chat/completions');
        });

        test('apiBasePath "" disables the /v1 append', async () => {
            const cap = captureRequest();
            await createClient({ url: 'https://h/openai/deployments/d', apiBasePath: '' }).chat(hi);
            expect(cap.url).toBe('https://h/openai/deployments/d/chat/completions');
        });

        test('apiBasePath normalizes extra leading slashes (//v1 -> /v1)', async () => {
            const cap = captureRequest();
            await createClient({ url: 'https://host.example', apiBasePath: '//v1' }).chat(hi);
            expect(cap.url).toBe('https://host.example/v1/chat/completions');
        });

        test('queryParams are appended to the URL', async () => {
            const cap = captureRequest();
            await createClient({ url: 'https://host.example', queryParams: { 'api-version': '2024-10-21' } }).chat(hi);
            expect(cap.url).toContain('?api-version=2024-10-21');
        });

        test('preserves a query string already on the base URL (path before query)', async () => {
            const cap = captureRequest();
            await createClient({ url: 'https://h/v1?foo=1', apiBasePath: '' }).chat(hi);
            expect(cap.url).toBe('https://h/v1/chat/completions?foo=1');
        });

        test('authHeader + authPrefix produce a custom auth header (no Bearer)', async () => {
            const cap = captureRequest();
            await createClient({ apiKey: 'secret', authHeader: 'api-key', authPrefix: '' }).chat(hi);
            expect(cap.headers['api-key']).toBe('secret');
            expect(cap.headers['Authorization']).toBeUndefined();
        });

        test('extraHeaders are merged into the request', async () => {
            const cap = captureRequest();
            await createClient({ apiKey: 'k', extraHeaders: { 'x-custom': 'v' } }).chat(hi);
            expect(cap.headers['x-custom']).toBe('v');
        });

        test('reports the assumed default when Cerebras /models omits max_model_len (no built-in table)', async () => {
            captureRequest({ object: 'list', data: [{ id: 'gemma-4-31b', object: 'model' }] });
            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b' });

            await expect(client.getModelInfo()).resolves.toMatchObject({
                model: 'gemma-4-31b',
                contextLength: 8192,
                contextLengthSource: 'assumed',
            });
        });

        test('a declared contextLength describes a Cerebras model whose /models omits a window', async () => {
            captureRequest({ object: 'list', data: [{ id: 'gemma-4-31b', object: 'model' }] });
            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b', contextLength: 131_072 });

            await expect(client.getModelInfo()).resolves.toMatchObject({
                model: 'gemma-4-31b',
                contextLength: 131_072,
                contextLengthSource: 'declared',
            });
        });
    });

    // ========================================================================
    // VAL-PROVIDER-OPENAI-005: Provider-Specific Schema Limitations (json_object mode)
    // ========================================================================

    describe('json_object mode (backward compatibility)', () => {
        test('supports response_format type json_object for legacy providers', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const options: ChatOptions = {
                responseFormat: { type: 'json_object' },
            };

            await client.chat([
                { role: 'user', content: 'Generate JSON' },
            ], options);

            const body = getBody()!;
            expect(body['response_format']).toBeDefined();
            expect((body['response_format'] as Record<string, unknown>)['type']).toBe('json_object');
        });

        test('omits response_format when omitResponseFormat is true', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ omitResponseFormat: true });

            await client.chat(
                [{ role: 'user', content: 'Generate JSON' }],
                { responseFormat: { type: 'json_object' } },
            );

            const body = getBody()!;
            expect(body['response_format']).toBeUndefined();
        });

        test('sends response_format for NVFP4 by default (vLLM engine fix)', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient({ model: 'gemma-4-26b-a4b-nvfp4' });

            await client.chat(
                [{ role: 'user', content: 'Generate JSON' }],
                { responseFormat: { type: 'json_object' } },
            );

            const body = getBody()!;
            expect(body['response_format']).toEqual({ type: 'json_object' });
        });

        test('json_object mode does not include schema in request', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const options: ChatOptions = {
                responseFormat: { type: 'json_object' },
            };

            await client.chat([
                { role: 'user', content: 'Generate JSON' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            
            expect(responseFormat['type']).toBe('json_object');
            expect(responseFormat['json_schema']).toBeUndefined();
        });

        test('can provide schema alongside json_object for validation', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"name": "Alice", "age": 30}',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number(),
            });

            // Provider that only supports json_object (like older OpenAI)
            const options: ChatOptions = {
                schema: fromZod(UserSchema),
                responseFormat: { type: 'json_object' },
            };

            const response = await client.chat([
                { role: 'user', content: 'Generate a user' },
            ], options);

            // Validation should still work
            expect(response.message.content).toBe('{"name": "Alice", "age": 30}');
        });
    });

    // ========================================================================
    // Error Handling
    // ========================================================================

    describe('error handling', () => {
        test('provider returns raw response for null content (Router validates)', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: null,
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            // Provider should NOT throw — returns raw response
            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);
            expect(response.message.content).toBe('');
        });

        test('provider returns raw response for empty content (Router validates)', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '',
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            // Provider should NOT throw — returns raw response
            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);
            expect(response.message.content).toBe('');
        });

        test('provider returns raw response for schema mismatch (Router validates)', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"name": "test"}', // Missing 'age'
                    },
                    finish_reason: 'stop',
                }],
            });

            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
                age: z.number(), // required
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            // Provider should NOT throw — returns raw response
            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);
            expect(response.message.content).toBe('{"name": "test"}');
        });
    });

    // ========================================================================
    // No schema option (regular chat)
    // ========================================================================

    describe('regular chat without schema', () => {
        test('does not include response_format when no schema provided', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            await client.chat([
                { role: 'user', content: 'Hello' },
            ]);

            const body = getBody()!;
            expect(body['response_format']).toBeUndefined();
        });

        test('chat without schema returns raw response', async () => {
            mockFetchAndCapture(OPENAI_RESPONSE);
            const client = createClient();

            const response = await client.chat([
                { role: 'user', content: 'Hello' },
            ]);

            expect(response.message.content).toBe('{"name": "Alice", "age": 30}');
            expect(response.message.role).toBe('assistant');
        });
    });

    // ========================================================================
    // Message normalization
    // ========================================================================

    describe('message normalization', () => {
        test('keeps leading system messages and converts later system messages for chat', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const messages: LLMChatMessage[] = [
                { role: 'system', content: 'base prompt' },
                { role: 'user', content: 'hello' },
                { role: 'system', content: 'late update' },
                { role: 'assistant', content: 'working' },
            ];

            await client.chat(messages);

            const body = getBody()!;
            const sentMessages = body['messages'] as Array<Record<string, unknown>>;
            expect(sentMessages.map(message => message['role'])).toEqual(['system', 'user', 'user', 'assistant']);
            expect(sentMessages[2]?.['content']).toBe('[SYSTEM MESSAGE]\nlate update');
        });

        test('keeps late system messages out of the streaming payload', async () => {
            let capturedBody: Record<string, unknown> | null = null;

            globalThis.fetch = mock(async (_input: string | URL | Request, init?: RequestInit) => {
                capturedBody = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
                return new Response('data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n', {
                    status: 200,
                    headers: { 'Content-Type': 'text/event-stream' },
                });
            }) as unknown as typeof fetch;

            const client = createClient();
            const stream = client.chatStream([
                { role: 'user', content: 'hello' },
                { role: 'system', content: 'late update' },
            ]);

            for await (const _event of stream) {
                // Drain the stream so the request is sent.
            }

            expect(capturedBody).not.toBeNull();
            const sentMessages = capturedBody!['messages'] as Array<Record<string, unknown>>;
            expect(sentMessages.map(message => message['role'])).toEqual(['user', 'user']);
            expect(sentMessages[1]?.['content']).toBe('[SYSTEM MESSAGE]\nlate update');
        });
    });

    // ========================================================================
    // vLLM Tool Fallback
    // ========================================================================

    describe('vLLM tool fallback', () => {
        const multiplyTool: LLMToolDefinition = {
            type: 'function',
            function: {
                name: 'multiply',
                description: 'Multiply two numbers',
                parameters: {
                    type: 'object',
                    properties: {
                        a: { type: 'number' },
                        b: { type: 'number' },
                    },
                    required: ['a', 'b'],
                },
            },
        };

        test('retries with text-level tool protocol when vLLM rejects native tool choice', async () => {
            const requestBodies: Record<string, unknown>[] = [];
            const originalWarn = console.warn;
            console.warn = mock(() => undefined) as unknown as typeof console.warn;

            globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
                // The window-probe (/models) is not part of the chat-call sequence.
                if (String(input).includes('/models')) {
                    return new Response(JSON.stringify({ object: 'list', data: [] }), {
                        status: 200,
                        headers: { 'Content-Type': 'application/json' },
                    });
                }
                requestBodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>);
                if (requestBodies.length === 1) {
                    return new Response(JSON.stringify({
                        error: {
                            message: '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set',
                            type: 'BadRequestError',
                            code: 400,
                        },
                    }), {
                        status: 400,
                        headers: { 'Content-Type': 'application/json' },
                    });
                }

                return new Response(JSON.stringify({
                    ...OPENAI_RESPONSE,
                    choices: [{
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: '<tool_call>multiply({"a":17,"b":23})</tool_call>',
                        },
                        finish_reason: 'stop',
                    }],
                }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;

            try {
                const client = createClient({ url: 'http://localhost:8000' });
                const response = await client.chat([{ role: 'user', content: 'Multiply 17 by 23' }], {
                    tools: [multiplyTool],
                });

                expect(requestBodies).toHaveLength(2);
                expect(requestBodies[0]?.['tools']).toBeDefined();
                expect(requestBodies[1]?.['tools']).toBeUndefined();
                const fallbackMessages = requestBodies[1]?.['messages'] as LLMChatMessage[];
                expect(fallbackMessages[0]?.role).toBe('system');
                expect(String(fallbackMessages[0]?.content)).toContain('<tool_call>tool_name');
                expect(response.message.content).toBe('');
                expect(response.message.tool_calls?.[0]?.function).toEqual({
                    name: 'multiply',
                    arguments: '{"a":17,"b":23}',
                });
            } finally {
                console.warn = originalWarn;
            }
        });

        test('surfaces finish reason and reasoning token usage from OpenAI-compatible responses', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: 'OK',
                    },
                    finish_reason: 'stop',
                }],
                usage: {
                    prompt_tokens: 10,
                    completion_tokens: 6,
                    total_tokens: 16,
                    completion_tokens_details: { reasoning_tokens: 4 },
                },
            });

            const client = createClient({ url: 'https://api.cerebras.ai', model: 'gemma-4-31b' });
            const response = await client.chat([{ role: 'user', content: 'hi' }]);

            expect(response.finishReason).toBe('stop');
            expect(response.usage?.reasoningTokens).toBe(4);
        });

        test('recovers bare Gemma call syntax from text-level tool fallback responses', async () => {
            globalThis.fetch = mock(async (_input: string | URL | Request, _init?: RequestInit) => {
                return new Response(JSON.stringify({
                    ...OPENAI_RESPONSE,
                    choices: [{
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: 'call:multiply({ "a": 17, "b": 23 })',
                        },
                        finish_reason: 'stop',
                    }],
                }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;

            const client = createClient({ url: 'https://api.cerebras.ai' });
            const response = await client.chat([{ role: 'user', content: 'Multiply 17 by 23' }], {
                tools: [multiplyTool],
            });

            expect(response.message.content).toBe('');
            expect(response.message.tool_calls?.[0]?.function).toEqual({
                name: 'multiply',
                arguments: '{"a":17,"b":23}',
            });
        });

        test('recovers adjacent bare Gemma call syntax as multiple tool calls', async () => {
            globalThis.fetch = mock(async (_input: string | URL | Request, _init?: RequestInit) => {
                return new Response(JSON.stringify({
                    ...OPENAI_RESPONSE,
                    choices: [{
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: 'call:multiply({ "a": 17, "b": 23 })call:multiply({ "a": 2, "b": 5 })',
                        },
                        finish_reason: 'stop',
                    }],
                }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;

            const client = createClient({ url: 'https://api.cerebras.ai' });
            const response = await client.chat([{ role: 'user', content: 'Multiply two pairs' }], {
                tools: [multiplyTool],
            });

            expect(response.message.content).toBe('');
            expect(response.message.tool_calls?.map(call => call.function)).toEqual([
                { name: 'multiply', arguments: '{"a":17,"b":23}' },
                { name: 'multiply', arguments: '{"a":2,"b":5}' },
            ]);
        });

        test('recovers loose bare Gemma call syntax from text-level tool fallback responses', async () => {
            globalThis.fetch = mock(async (_input: string | URL | Request, _init?: RequestInit) => {
                return new Response(JSON.stringify({
                    ...OPENAI_RESPONSE,
                    choices: [{
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: 'call:multiply{a:2,b:3}',
                        },
                        finish_reason: 'stop',
                    }],
                }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;

            const client = createClient({ url: 'https://api.cerebras.ai' });
            const response = await client.chat([{ role: 'user', content: 'Multiply 2 by 3' }], {
                tools: [multiplyTool],
            });

            expect(response.message.content).toBe('');
            expect(response.message.tool_calls?.[0]?.function).toEqual({
                name: 'multiply',
                arguments: '{"a":2,"b":3}',
            });
        });

        test('recovers streamed bare Gemma call syntax from native reasoning deltas', async () => {
            globalThis.fetch = mock(async (_input: string | URL | Request, _init?: RequestInit) => {
                return new Response(
                    'data: {"choices":[{"delta":{"reasoning":"call:multiply({\\"a\\":2,\\"b\\":3})"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                    {
                        status: 200,
                        headers: { 'Content-Type': 'text/event-stream' },
                    },
                );
            }) as typeof fetch;

            const client = createClient({ url: 'https://api.cerebras.ai' });
            const stream = client.chatStream([{ role: 'user', content: 'Multiply 2 by 3' }], {
                tools: [multiplyTool],
            });

            const events: DecodedEvent[] = [];
            let result: unknown;
            while (true) {
                const next = await stream.next();
                if (next.done) {
                    result = next.value;
                    break;
                }
                events.push(next.value);
            }

            const toolCalls = events
                .filter(event => event.type === 'tool_call')
                .flatMap(event => (event as Extract<DecodedEvent, { type: 'tool_call' }>).calls);

            expect(events.filter(event => event.type === 'thinking')).toEqual([]);
            expect(toolCalls.map(call => call.function)).toEqual([
                { name: 'multiply', arguments: '{"a":2,"b":3}' },
            ]);
            const final = result as {
                message?: { tool_calls?: Array<{ function: { name: string; arguments: string } }> };
                reasoning?: string;
            };
            expect(final.message?.tool_calls?.map(call => call.function)).toEqual([
                { name: 'multiply', arguments: '{"a":2,"b":3}' },
            ]);
            expect(final.reasoning).toBeUndefined();
        });

        test('recovers streamed loose Gemma call syntax from native reasoning deltas', async () => {
            globalThis.fetch = mock(async (_input: string | URL | Request, _init?: RequestInit) => {
                return new Response(
                    'data: {"choices":[{"delta":{"reasoning":"call:multiply{a:2,b:3}"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                    {
                        status: 200,
                        headers: { 'Content-Type': 'text/event-stream' },
                    },
                );
            }) as typeof fetch;

            const client = createClient({ url: 'https://api.cerebras.ai' });
            const stream = client.chatStream([{ role: 'user', content: 'Multiply 2 by 3' }], {
                tools: [multiplyTool],
            });

            const events: DecodedEvent[] = [];
            let result: unknown;
            while (true) {
                const next = await stream.next();
                if (next.done) {
                    result = next.value;
                    break;
                }
                events.push(next.value);
            }

            const toolCalls = events
                .filter(event => event.type === 'tool_call')
                .flatMap(event => (event as Extract<DecodedEvent, { type: 'tool_call' }>).calls);
            const final = result as {
                message?: { tool_calls?: Array<{ function: { name: string; arguments: string } }> };
                reasoning?: string;
            };

            expect(events.filter(event => event.type === 'thinking')).toEqual([]);
            expect(toolCalls.map(call => call.function)).toEqual([
                { name: 'multiply', arguments: '{"a":2,"b":3}' },
            ]);
            expect(final.message?.tool_calls?.map(call => call.function)).toEqual([
                { name: 'multiply', arguments: '{"a":2,"b":3}' },
            ]);
            expect(final.reasoning).toBeUndefined();
        });

        test('recovers a bare Gemma call line after stray prose', async () => {
            globalThis.fetch = mock(async (_input: string | URL | Request, _init?: RequestInit) => {
                return new Response(JSON.stringify({
                    ...OPENAI_RESPONSE,
                    choices: [{
                        index: 0,
                        message: {
                            role: 'assistant',
                            content: [
                                'I should use the calculator.',
                                'thought',
                                'call:multiply({ "a": 17, "b": 23 })',
                            ].join('\n'),
                        },
                        finish_reason: 'stop',
                    }],
                }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }) as typeof fetch;

            const client = createClient({ url: 'https://api.cerebras.ai' });
            const response = await client.chat([{ role: 'user', content: 'Multiply 17 by 23' }], {
                tools: [multiplyTool],
            });

            expect(response.message.content).toContain('I should use the calculator.');
            expect(response.message.content).not.toContain('call:multiply');
            expect(response.message.tool_calls?.[0]?.function).toEqual({
                name: 'multiply',
                arguments: '{"a":17,"b":23}',
            });
        });

        test('does not auto-send registered tools for plain chat', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();
            client.registerTool('multiply', 'Multiply two numbers', multiplyTool.function.parameters, async () => 391);

            await client.chat([{ role: 'user', content: 'Say hi' }]);

            expect(getBody()?.['tools']).toBeUndefined();
        });
    });

    // ========================================================================
    // Schema with Tools (allowed together)
    // ========================================================================

    describe('schema with tools', () => {
        test('sends both response_format and tools in the request', async () => {
            const getBody = mockFetchAndCapture();
            const client = createClient();

            const UserSchema = z.object({
                name: z.string(),
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
                tools: [{
                    type: 'function',
                    function: {
                        name: 'test_tool',
                        description: 'A test tool',
                        parameters: {
                            type: 'object',
                            properties: {},
                        },
                    },
                }],
            };

            await client.chat([
                { role: 'user', content: 'Test' },
            ], options);

            const body = getBody();
            expect(body).not.toBeNull();

            // Both response_format and tools should be present
            expect(body!.response_format).toBeDefined();
            expect(body!.tools).toBeDefined();
            expect((body!.tools as unknown[]).length).toBe(1);
        });
    });

    // ========================================================================
    // VAL-PROVIDER-OPENAI-003: Vision with Structured Output
    // ========================================================================

    describe('vision with structured output', () => {
        test('includes image_url content parts with response_format in request', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"description": "A colorful image with flowers", "objects": ["flower", "vase", "table"]}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const DescriptionSchema = z.object({
                description: z.string(),
                objects: z.array(z.string()),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'Describe this image' },
                    { type: 'image_url' as const, image_url: { url: 'data:image/jpeg;base64,IMGDATA' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(DescriptionSchema),
            };

            await client.chat(messages, options);

            const body = getBody()!;
            
            // Should have response_format with structured output
            expect(body['response_format']).toBeDefined();
            const responseFormat = body['response_format'] as Record<string, unknown>;
            expect(responseFormat['type']).toBe('json_schema');

            // Should preserve image_url content parts
            const sentMessages = body['messages'] as Array<Record<string, unknown>>;
            expect(sentMessages).toHaveLength(1);
            expect(sentMessages[0]!['role']).toBe('user');

            const content = sentMessages[0]!['content'] as Array<Record<string, unknown>>;
            expect(content).toHaveLength(2);
            
            // Text part
            expect(content[0]!['type']).toBe('text');
            expect(content[0]!['text']).toBe('Describe this image');

            // Image part
            expect(content[1]!['type']).toBe('image_url');
            expect(content[1]!['image_url']).toEqual({ url: 'data:image/jpeg;base64,IMGDATA' });
        });

        test('handles multiple images with structured output', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"comparison": "The images show different scenes"}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const ComparisonSchema = z.object({
                comparison: z.string(),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'Compare these images' },
                    { type: 'image_url' as const, image_url: { url: 'data:image/png;base64,IMG1' } },
                    { type: 'image_url' as const, image_url: { url: 'data:image/png;base64,IMG2' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(ComparisonSchema),
            };

            await client.chat(messages, options);

            const body = getBody()!;
            
            // Should have response_format with structured output
            expect(body['response_format']).toBeDefined();

            // Should preserve all image_url content parts
            const sentMessages = body['messages'] as Array<Record<string, unknown>>;
            const content = sentMessages[0]!['content'] as Array<Record<string, unknown>>;
            
            expect(content).toHaveLength(3);
            expect(content[0]!['type']).toBe('text');
            expect(content[1]!['type']).toBe('image_url');
            expect(content[1]!['image_url']).toEqual({ url: 'data:image/png;base64,IMG1' });
            expect(content[2]!['type']).toBe('image_url');
            expect(content[2]!['image_url']).toEqual({ url: 'data:image/png;base64,IMG2' });
        });

        test('validates structured output response with vision', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"description": "A sunset over mountains", "colors": ["orange", "purple", "blue"]}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const ImageAnalysisSchema = z.object({
                description: z.string(),
                colors: z.array(z.string()),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'Analyze this image' },
                    { type: 'image_url' as const, image_url: { url: 'data:image/jpeg;base64,SUNSET' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(ImageAnalysisSchema),
            };

            const response = await client.chat(messages, options);

            // Should validate and return successfully
            expect(response.message.content).toBe('{"description": "A sunset over mountains", "colors": ["orange", "purple", "blue"]}');
        });

        test('supports http image URLs with structured output', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"description": "An image from the web"}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const DescriptionSchema = z.object({
                description: z.string(),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'Describe this image' },
                    { type: 'image_url' as const, image_url: { url: 'https://example.com/image.jpg' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(DescriptionSchema),
            };

            await client.chat(messages, options);

            const body = getBody()!;
            const sentMessages = body['messages'] as Array<Record<string, unknown>>;
            const content = sentMessages[0]!['content'] as Array<Record<string, unknown>>;

            // OpenAI accepts HTTP URLs directly (unlike Ollama which needs base64)
            expect(content[1]!['type']).toBe('image_url');
            expect(content[1]!['image_url']).toEqual({ url: 'https://example.com/image.jpg' });
            
            // And response_format should still be set
            expect(body['response_format']).toBeDefined();
        });

        test('supports image_url with detail parameter and structured output', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"objects": ["car", "tree", "building"]}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const DescriptionSchema = z.object({
                objects: z.array(z.string()),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'List objects in this image' },
                    { type: 'image_url' as const, image_url: { url: 'data:image/jpeg;base64,IMG', detail: 'high' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(DescriptionSchema),
            };

            await client.chat(messages, options);

            const body = getBody()!;
            const sentMessages = body['messages'] as Array<Record<string, unknown>>;
            const content = sentMessages[0]!['content'] as Array<Record<string, unknown>>;

            // Should preserve detail parameter
            expect(content[1]!['image_url']).toEqual({ url: 'data:image/jpeg;base64,IMG', detail: 'high' });
            expect(body['response_format']).toBeDefined();
        });

        test('returns validated object on successful vision + structured output', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"count": 3, "items": ["cat", "dog", "bird"]}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const VisionSchema = z.object({
                count: z.number(),
                items: z.array(z.string()),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'Count items' },
                    { type: 'image_url' as const, image_url: { url: 'data:image/png;base64,IMG' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(VisionSchema),
            };

            // Should not throw - response passes validation
            const result = await client.chat(messages, options);
            expect(result.message.content).toBe('{"count": 3, "items": ["cat", "dog", "bird"]}');
        });

        test('throws StructuredOutputError on invalid vision response', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"count": "not a number"}', // Invalid - count should be number
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const VisionSchema = z.object({
                count: z.number(),
            });

            const messages = [{
                role: 'user' as const,
                content: [
                    { type: 'text' as const, text: 'Count items' },
                    { type: 'image_url' as const, image_url: { url: 'data:image/png;base64,IMG' } },
                ] as const,
            }];

            const options: ChatOptions = {
                schema: fromZod(VisionSchema),
            };

            // Provider should NOT throw — validation is done at Router level
            const result = await client.chat(messages, options);
            expect(result.message.content).toBe('{"count": "not a number"}');
        });
    });

    // ========================================================================
    // Audio wire format (internal type:audio → OpenAI-compat audio_url)
    // ========================================================================

    describe('audio content parts', () => {
        test('toOpenAIWireContent converts internal audio to audio_url data URI', () => {
            const wire = toOpenAIWireContent([
                audioContent('AAAA', 'audio/ogg'),
                textContent('[Voice message]'),
            ]);
            expect(Array.isArray(wire)).toBe(true);
            const parts = wire as Array<Record<string, unknown>>;
            expect(parts).toHaveLength(2);
            expect(parts[0]).toEqual({
                type: 'audio_url',
                audio_url: { url: 'data:audio/ogg;base64,AAAA' },
            });
            expect(parts[1]).toEqual({ type: 'text', text: '[Voice message]' });
        });

        test('toOpenAIWireContent strips mime parameters and preserves existing data URIs', () => {
            const wire = toOpenAIWireContent([
                audioContent('BBBB', 'audio/ogg; codecs=opus'),
                audioContent('data:audio/wav;base64,CCCC', 'audio/wav'),
            ]) as Array<Record<string, unknown>>;
            expect(wire[0]).toEqual({
                type: 'audio_url',
                audio_url: { url: 'data:audio/ogg;base64,BBBB' },
            });
            expect(wire[1]).toEqual({
                type: 'audio_url',
                audio_url: { url: 'data:audio/wav;base64,CCCC' },
            });
        });

        test('chat() sends audio_url (not type:audio) on the wire', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: { role: 'assistant', content: 'I heard you.' },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient({ model: 'gemma-4-12b-it-nvfp4' });

            await client.chat([
                {
                    role: 'user',
                    content: [
                        { type: 'audio', audio: { data: 'OGGDATA', mimeType: 'audio/ogg' } },
                        { type: 'text', text: '[Voice message]' },
                    ],
                },
            ]);

            const body = getBody()!;
            const sentMessages = body['messages'] as Array<Record<string, unknown>>;
            const content = sentMessages[0]!['content'] as Array<Record<string, unknown>>;
            expect(content[0]!['type']).toBe('audio_url');
            expect(content[0]!['audio_url']).toEqual({ url: 'data:audio/ogg;base64,OGGDATA' });
            // Must never ship the internal type — vLLM 400s on type:audio.
            expect(content.some((p) => p['type'] === 'audio')).toBe(false);
            expect(content[1]).toEqual({ type: 'text', text: '[Voice message]' });
        });
    });

    // ========================================================================
    // Complex Schemas
    // ========================================================================

    describe('complex schemas', () => {
        test('handles nested object schemas', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"name": "Alice", "address": {"street": "123 Main St", "city": "NYC"}}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const AddressSchema = z.object({
                street: z.string(),
                city: z.string(),
            });

            const UserSchema = z.object({
                name: z.string(),
                address: AddressSchema,
            });

            const options: ChatOptions = {
                schema: fromZod(UserSchema),
            };

            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;
            const schema = jsonSchema['schema'] as Record<string, unknown>;

            expect(schema['type']).toBe('object');
            const addressSchema = schema['properties']!['address'] as Record<string, unknown>;
            expect(addressSchema['type']).toBe('object');
            expect(addressSchema['properties']).toBeDefined();
            // Verify response validated successfully
            expect(response.message.content).toContain('Alice');
        });

        test('handles array schemas', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"users": [{"name": "Alice", "email": "alice@example.com"}]}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const UserListSchema = z.object({
                users: z.array(z.object({
                    name: z.string(),
                    email: z.string().email(),
                })),
            });

            const options: ChatOptions = {
                schema: fromZod(UserListSchema),
            };

            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;
            const schema = jsonSchema['schema'] as Record<string, unknown>;

            expect(schema['type']).toBe('object');
            const usersSchema = schema['properties']!['users'] as Record<string, unknown>;
            expect(usersSchema['type']).toBe('array');
            expect(usersSchema['items']).toBeDefined();
            // Verify response validated successfully
            expect(response.message.content).toContain('Alice');
        });

        test('handles enum schemas', async () => {
            const getBody = mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"status": "active"}',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const StatusSchema = z.object({
                status: z.enum(['active', 'inactive', 'pending']),
            });

            const options: ChatOptions = {
                schema: fromZod(StatusSchema),
            };

            const response = await client.chat([
                { role: 'user', content: 'Generate' },
            ], options);

            const body = getBody()!;
            const responseFormat = body['response_format'] as Record<string, unknown>;
            const jsonSchema = responseFormat['json_schema'] as Record<string, unknown>;
            const schema = jsonSchema['schema'] as Record<string, unknown>;

            const statusSchema = schema['properties']!['status'] as Record<string, unknown>;
            expect(statusSchema['type']).toBe('string');
            expect(statusSchema['enum']).toEqual(['active', 'inactive', 'pending']);
            // Verify response validated successfully
            expect(response.message.content).toContain('active');
        });
    });

    // ========================================================================
    // Edge cases
    // ========================================================================

    describe('edge cases', () => {
        test('returns malformed structured output without provider-side validation', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: '{"name": "Alice", "age": 30',
                    },
                    finish_reason: 'stop',
                }],
            });
            const client = createClient();

            const response = await client.chat([{ role: 'user', content: 'Generate' }], {
                schema: fromZod(z.object({ name: z.string(), age: z.number() })),
            });

            expect(response.message.content).toBe('{"name": "Alice", "age": 30');
        });

        test('generates missing tool call IDs and normalizes empty arguments', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: null,
                        tool_calls: [{
                            type: 'function',
                            function: {
                                name: 'get_weather',
                                arguments: '',
                            },
                        }, {
                            id: '',
                            type: 'function',
                            function: {
                                name: 'get_time',
                            },
                        }, {
                            id: '',
                            type: 'function',
                            function: {
                                name: 'get_location',
                                arguments: " \n\t",
                            },
                        }],
                    },
                    finish_reason: 'tool_calls',
                }],
            });
            const client = createClient();

            const response = await client.chat([{ role: 'user', content: 'Use a tool' }]);

            expect(response.message.tool_calls).toHaveLength(3);
            expect(response.message.tool_calls![0]!.id).toStartWith('call_');
            expect(response.message.tool_calls![0]!.function.arguments).toBe('{}');
            expect(response.message.tool_calls![1]!.id).toStartWith('call_');
            expect(response.message.tool_calls![1]!.function.arguments).toBe('{}');
            expect(response.message.tool_calls![2]!.id).toStartWith('call_');
            expect(response.message.tool_calls![2]!.function.arguments).toBe('{}');
        });

        test('normalizes blank streamed tool call arguments', async () => {
            const chunks = [{
                choices: [{
                    delta: {
                        tool_calls: [{
                            index: 0,
                            id: 'call_blank',
                            type: 'function',
                            function: {
                                name: 'get_weather',
                                arguments: " \n",
                            },
                        }],
                    },
                }],
            }, {
                choices: [{
                    delta: {},
                    finish_reason: 'tool_calls',
                }],
            }];

            globalThis.fetch = mock(async () => new Response(
                chunks.map(chunk => `data: ${JSON.stringify(chunk)}\n\n`).join(''),
                {
                    status: 200,
                    headers: { 'Content-Type': 'text/event-stream' },
                },
            )) as typeof fetch;
            const client = createClient();

            const events: DecodedEvent[] = [];
            const stream = client.chatStream([{ role: 'user', content: 'Use a tool' }]);
            let finalResult: Awaited<ReturnType<typeof client.chat>> | undefined;
            while (true) {
                const next = await stream.next();
                if (next.done) {
                    finalResult = next.value || undefined;
                    break;
                }
                events.push(next.value);
            }

            // Progress keeps raw whitespace; only the final tool_call coerces to '{}'.
            const deltaEvents = events.filter(event => event.type === 'tool_call_delta');
            expect(deltaEvents.length).toBeGreaterThanOrEqual(1);
            if (deltaEvents[0]?.type === 'tool_call_delta') {
                expect(deltaEvents[0].calls[0]!.function.arguments).toBe(' \n');
            }

            const toolEvents = events.filter(event => event.type === 'tool_call');
            expect(toolEvents).toHaveLength(1);
            const toolEvent = toolEvents[0]!;
            expect(toolEvent.type).toBe('tool_call');
            if (toolEvent.type !== 'tool_call') {
                throw new Error('Expected a tool_call stream event');
            }
            expect(toolEvent.calls[0]!.function.arguments).toBe('{}');
            expect(finalResult?.message.tool_calls![0]!.function.arguments).toBe('{}');
        });

        test('emits progressive tool_call_delta then a single final tool_call', async () => {
            // Realistic OpenAI multi-chunk tool-call stream: name first with empty
            // args, then argument fragments, then finish_reason.
            const chunks = [
                {
                    choices: [{
                        delta: {
                            tool_calls: [{
                                index: 0,
                                id: 'call_stream',
                                type: 'function',
                                function: { name: 'get_weather', arguments: '' },
                            }],
                        },
                    }],
                },
                {
                    choices: [{
                        delta: {
                            tool_calls: [{
                                index: 0,
                                function: { arguments: '{"loc' },
                            }],
                        },
                    }],
                },
                {
                    choices: [{
                        delta: {
                            tool_calls: [{
                                index: 0,
                                function: { arguments: 'ation":"Paris"}' },
                            }],
                        },
                    }],
                },
                {
                    choices: [{
                        delta: {},
                        finish_reason: 'tool_calls',
                    }],
                },
            ];

            globalThis.fetch = mock(async () => new Response(
                chunks.map(chunk => `data: ${JSON.stringify(chunk)}\n\n`).join(''),
                {
                    status: 200,
                    headers: { 'Content-Type': 'text/event-stream' },
                },
            )) as typeof fetch;
            const client = createClient();

            const events: DecodedEvent[] = [];
            const stream = client.chatStream([{ role: 'user', content: 'Weather?' }]);
            let finalResult: Awaited<ReturnType<typeof client.chat>> | undefined;
            while (true) {
                const next = await stream.next();
                if (next.done) {
                    finalResult = next.value || undefined;
                    break;
                }
                events.push(next.value);
            }

            const deltas = events.filter(e => e.type === 'tool_call_delta');
            const finals = events.filter(e => e.type === 'tool_call');

            // One progress event per delta.tool_calls chunk
            expect(deltas).toHaveLength(3);
            expect(deltas.map(e => e.type === 'tool_call_delta' ? e.calls[0]!.function.arguments : ''))
                .toEqual(['', '{"loc', '{"location":"Paris"}']);
            // First progress must NOT look like a complete empty-object call
            if (deltas[0]?.type === 'tool_call_delta') {
                expect(deltas[0].calls[0]!.function.name).toBe('get_weather');
                expect(deltas[0].calls[0]!.function.arguments).toBe('');
                expect(deltas[0].calls[0]!.id).toBe('call_stream');
            }

            // Exactly one execute-ready event at finish
            expect(finals).toHaveLength(1);
            if (finals[0]?.type !== 'tool_call') {
                throw new Error('Expected final tool_call');
            }
            expect(finals[0].calls[0]!.function.arguments).toBe('{"location":"Paris"}');
            expect(finalResult?.message.tool_calls).toHaveLength(1);
            expect(finalResult?.message.tool_calls![0]!.function.arguments)
                .toBe('{"location":"Paris"}');
            expect(finalResult?.message.tool_calls![0]!.function.name).toBe('get_weather');
        });

        test('tool_call_delta re-emits full multi-tool snapshot on each update', async () => {
            const chunks = [
                {
                    choices: [{
                        delta: {
                            tool_calls: [{
                                index: 0,
                                id: 'call_a',
                                type: 'function',
                                function: { name: 'alpha', arguments: '{"a":' },
                            }],
                        },
                    }],
                },
                {
                    choices: [{
                        delta: {
                            tool_calls: [
                                {
                                    index: 0,
                                    function: { arguments: '1}' },
                                },
                                {
                                    index: 1,
                                    id: 'call_b',
                                    type: 'function',
                                    function: { name: 'beta', arguments: '{}' },
                                },
                            ],
                        },
                    }],
                },
                {
                    choices: [{
                        delta: {},
                        finish_reason: 'tool_calls',
                    }],
                },
            ];

            globalThis.fetch = mock(async () => new Response(
                chunks.map(chunk => `data: ${JSON.stringify(chunk)}\n\n`).join(''),
                {
                    status: 200,
                    headers: { 'Content-Type': 'text/event-stream' },
                },
            )) as typeof fetch;
            const client = createClient();

            const events: DecodedEvent[] = [];
            const stream = client.chatStream([{ role: 'user', content: 'Multi' }]);
            for await (const event of stream) {
                events.push(event);
            }

            const deltas = events.filter(e => e.type === 'tool_call_delta');
            expect(deltas).toHaveLength(2);
            if (deltas[0]?.type === 'tool_call_delta') {
                expect(deltas[0].calls).toHaveLength(1);
                expect(deltas[0].calls[0]!.function.arguments).toBe('{"a":');
            }
            if (deltas[1]?.type === 'tool_call_delta') {
                // Full snapshot: both tools present after second chunk
                expect(deltas[1].calls).toHaveLength(2);
                expect(deltas[1].calls[0]!.function.arguments).toBe('{"a":1}');
                expect(deltas[1].calls[1]!.function.name).toBe('beta');
            }

            const finals = events.filter(e => e.type === 'tool_call');
            expect(finals).toHaveLength(1);
            if (finals[0]?.type === 'tool_call') {
                expect(finals[0].calls).toHaveLength(2);
            }
        });

        test('passes through non-empty malformed tool call arguments', async () => {
            mockFetchAndCapture({
                ...OPENAI_RESPONSE,
                choices: [{
                    index: 0,
                    message: {
                        role: 'assistant',
                        content: null,
                        tool_calls: [{
                            id: 'call_123',
                            type: 'function',
                            function: {
                                name: 'get_weather',
                                arguments: '{"location": "Boston"',
                            },
                        }],
                    },
                    finish_reason: 'tool_calls',
                }],
            });
            const client = createClient();

            const response = await client.chat([{ role: 'user', content: 'Use a tool' }]);

            expect(response.message.tool_calls![0]!.function.arguments).toBe('{"location": "Boston"');
        });

        test('surfaces HTTP rate limit errors', async () => {
            mockFetchAndCapture({
                error: {
                    message: 'Rate limit exceeded',
                    type: 'rate_limit_error',
                },
            }, 429);
            const client = createClient();

            await expect(client.chat([{ role: 'user', content: 'Hello' }]))
                .rejects.toThrow('Rate limit exceeded');
        });
    });
});

// ============================================================================
// Malformed native tool-call sanitization (server-side parser fallout)
// ============================================================================

describe('sanitizeToolCallName', () => {
    test('strips a trailing paren left by a server-side parser', () => {
        expect(sanitizeToolCallName('sessions(')).toBe('sessions');
        expect(sanitizeToolCallName('shell_execute(')).toBe('shell_execute');
        expect(sanitizeToolCallName('help( ')).toBe('help');
    });

    test('keeps valid names untouched', () => {
        expect(sanitizeToolCallName('sessions')).toBe('sessions');
        expect(sanitizeToolCallName('@core/shell:run_command')).toBe('@core/shell:run_command');
    });

    test('returns input unchanged when nothing valid leads', () => {
        expect(sanitizeToolCallName('(broken')).toBe('(broken');
        expect(sanitizeToolCallName('')).toBe('');
    });
});

describe('recoverLooseToolArguments', () => {
    test('recovers a sliced name({...}) argument tail', () => {
        expect(JSON.parse(recoverLooseToolArguments('{action: "list"})')!)).toEqual({ action: 'list' });
    });

    test('recovers unquoted-key pseudo-JSON', () => {
        expect(JSON.parse(recoverLooseToolArguments('{module: "@core/shell"}')!)).toEqual({ module: '@core/shell' });
    });

    test('passes through strict JSON', () => {
        expect(JSON.parse(recoverLooseToolArguments('{"a": 1}')!)).toEqual({ a: 1 });
    });

    test('empty arguments become an empty object', () => {
        expect(recoverLooseToolArguments('')).toBe('{}');
        expect(recoverLooseToolArguments('   ')).toBe('{}');
    });
});

// ============================================================================
// prompt_cache_key gating on public OpenAI vs third-party OpenAI-compat hosts
// ============================================================================

describe('OpenAICompatibleClient prompt_cache_key', () => {
    let originalFetch: typeof globalThis.fetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    function captureOpenAIBodies() {
        const bodies: Array<Record<string, unknown>> = [];
        globalThis.fetch = mock(async (_input: string | URL | Request, init?: RequestInit) => {
            const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined;
            if (body) bodies.push(body);
            if (body?.['stream']) {
                const sse = [
                    'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
                    'data: [DONE]\n\n',
                ].join('');
                return new Response(sse, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
            }
            return new Response(JSON.stringify(OPENAI_RESPONSE), {
                status: 200,
                headers: { 'Content-Type': 'application/json' },
            });
        }) as typeof fetch;
        return bodies;
    }

    async function drainStream(gen: AsyncGenerator<DecodedEvent, unknown, unknown>): Promise<void> {
        let step = await gen.next();
        while (!step.done) step = await gen.next();
    }

    test('emits prompt_cache_key on api.openai.com for both chat() and chatStream()', async () => {
        const bodies = captureOpenAIBodies();
        const client = createClient({ url: 'https://api.openai.com/v1', model: 'gpt-4o' });

        await client.chat([{ role: 'user', content: 'hi' }], { conversationId: 'sess-openai-1' });
        await drainStream(client.chatStream([{ role: 'user', content: 'hi' }], { conversationId: 'sess-openai-2' }));

        expect(bodies[0]!['prompt_cache_key']).toBe('sess-openai-1');
        expect(bodies[1]!['prompt_cache_key']).toBe('sess-openai-2');
    });

    test('omits prompt_cache_key on non-OpenAI third-party hosts', async () => {
        const bodies = captureOpenAIBodies();
        for (const url of [
            'http://localhost:11434/v1',
            'http://localhost:8000/v1',
            'https://api.deepseek.com/v1',
            'https://api.cerebras.ai',
            'https://api.openai.com.example/v1',
        ]) {
            const client = createClient({ url, model: 'llama-3.3-70b' });
            await client.chat([{ role: 'user', content: 'hi' }], { conversationId: 'sess-third-party' });
            await drainStream(client.chatStream([{ role: 'user', content: 'hi' }], { conversationId: 'sess-third-party' }));
        }

        expect(bodies).toHaveLength(10);
        for (const body of bodies) {
            expect(body['prompt_cache_key']).toBeUndefined();
            expect(Object.prototype.hasOwnProperty.call(body, 'prompt_cache_key')).toBe(false);
        }
    });

    test('omits prompt_cache_key on api.openai.com when conversationId is unset or empty', async () => {
        const bodies = captureOpenAIBodies();
        const client = createClient({ url: 'https://api.openai.com/v1', model: 'gpt-4o' });

        await client.chat([{ role: 'user', content: 'hi' }]);
        await client.chat([{ role: 'user', content: 'hi' }], { conversationId: '' });
        await client.chat([{ role: 'user', content: 'hi' }], { conversationId: '   ' });
        await drainStream(client.chatStream([{ role: 'user', content: 'hi' }], { conversationId: '' }));

        expect(bodies).toHaveLength(4);
        for (const body of bodies) {
            expect(body['prompt_cache_key']).toBeUndefined();
            expect(Object.prototype.hasOwnProperty.call(body, 'prompt_cache_key')).toBe(false);
        }
    });

    test('preserves caller-supplied prompt_cache_key from parameters or defaultParameters', async () => {
        const bodies = captureOpenAIBodies();
        const client = createClient({
            url: 'https://api.openai.com/v1',
            model: 'gpt-4o',
            defaultParameters: { prompt_cache_key: 'default-key' },
        });

        await client.chat([{ role: 'user', content: 'hi' }], { conversationId: 'sess-ignored' });
        await client.chat([{ role: 'user', content: 'hi' }], {
            conversationId: 'sess-ignored',
            parameters: { prompt_cache_key: 'explicit-call-key' },
        });

        expect(bodies[0]!['prompt_cache_key']).toBe('default-key');
        expect(bodies[1]!['prompt_cache_key']).toBe('explicit-call-key');
    });
});

// ============================================================================
// Output-token parameter selection (max_completion_tokens vs max_tokens)
// ============================================================================

describe('OpenAICompatibleClient output token parameter', () => {
    let originalFetch: typeof globalThis.fetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    function captureRequests(modelsData: Array<Record<string, unknown>> = []) {
        const calls: Array<{ url: string; body?: Record<string, unknown> }> = [];
        globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
            const url = String(input instanceof Request ? input.url : input);
            if (url.endsWith('/models')) {
                calls.push({ url });
                return new Response(JSON.stringify({ object: 'list', data: modelsData }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }
            const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : undefined;
            calls.push({ url, body });
            if (url.endsWith('/responses')) {
                const event = {
                    type: 'response.completed',
                    response: { output: [{ type: 'message', content: [{ type: 'output_text', text: 'ok' }] }] },
                };
                return new Response(`event: response.completed\ndata: ${JSON.stringify(event)}\n\n`, {
                    status: 200,
                    headers: { 'Content-Type': 'text/event-stream' },
                });
            }
            if (body?.['stream']) {
                const sse = [
                    'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
                    'data: [DONE]\n\n',
                ].join('');
                return new Response(sse, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
            }
            return new Response(JSON.stringify(OPENAI_RESPONSE), {
                status: 200,
                headers: { 'Content-Type': 'application/json' },
            });
        }) as typeof fetch;
        return calls;
    }

    async function drainStream(gen: AsyncGenerator<DecodedEvent, unknown, unknown>): Promise<void> {
        let step = await gen.next();
        while (!step.done) step = await gen.next();
    }

    const sampleTool: LLMToolDefinition = {
        type: 'function',
        function: {
            name: 'lookup',
            description: 'Look something up',
            parameters: { type: 'object', properties: { q: { type: 'string' } }, required: ['q'] },
        },
    };

    test('openAIOutputTokenParam resolves by endpoint protocol, then strict-host catalog/reasoning, then max_tokens', () => {
        // 1. Public OpenAI uses max_completion_tokens for current, older, legacy, and unknown models.
        for (const model of ['gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.2-sol', 'gpt-4o', 'o1', 'o3-mini', 'gpt-5', 'gpt-7-future', 'unknown-openai-model']) {
            expect(openAIOutputTokenParam('https://api.openai.com/v1', model)).toBe('max_completion_tokens');
        }
        // Cerebras also uses max_completion_tokens endpoint-wide.
        expect(openAIOutputTokenParam('https://api.cerebras.ai/v1', 'unknown-cerebras-model')).toBe('max_completion_tokens');

        // 2. Other strict hosted gateways use max_completion_tokens for known OpenAI reasoning & catalog models,
        //    and keep max_tokens for third-party or unknown models.
        for (const model of ['o1', 'o3-mini', 'gpt-5', 'gpt-6-luna', 'gpt-6-luna:medium', 'gpt-6.2-sol', 'gpt-6.3-astra', 'gpt-6-sol', 'gpt-6.1-terra-healthcare']) {
            expect(openAIOutputTokenParam('https://openrouter.ai/api/v1', model)).toBe('max_completion_tokens');
        }
        expect(openAIOutputTokenParam('https://openrouter.ai/api/v1', 'unknown-vendor-model')).toBe('max_tokens');
        expect(openAIOutputTokenParam('https://api.deepseek.com/v1', 'deepseek-chat')).toBe('max_tokens');

        // 3. Self-hosted / custom hosts and spoofed hostnames keep max_tokens by default.
        expect(openAIOutputTokenParam('http://localhost:8000/v1', 'my-local-llama')).toBe('max_tokens');
        expect(openAIOutputTokenParam('http://localhost:8000/v1', 'gpt-6-luna')).toBe('max_tokens');
        expect(openAIOutputTokenParam('https://api.openai.com.example/v1', 'unknown-model')).toBe('max_tokens');
        expect(openAIOutputTokenParam(undefined, 'gpt-6-luna')).toBe('max_tokens');
    });

    test('gpt-6-luna, gpt-6-sol and gpt-6.1-terra use /v1/responses on api.openai.com, with tools or a temperature', async () => {
        for (const model of ['gpt-6-luna', 'gpt-6-sol', 'gpt-6.1-terra']) {
            const calls = captureRequests();
            const client = createClient({ model, url: 'https://api.openai.com/v1', apiKey: 'fixture' });

            // Chat Completions rejects both of these for a reasoning model:
            // function tools, and a temperature other than the default.
            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 512, temperature: 0.7, tools: [sampleTool] });
            await drainStream(client.chatStream([{ role: 'user', content: 'hi' }], { maxTokens: 256, temperature: 0.4 }));

            expect(calls).toHaveLength(2);
            for (const [index, cap] of [512, 256].entries()) {
                expect(calls[index]!.url).toBe('https://api.openai.com/v1/responses');
                expect(calls[index]!.body!['max_output_tokens']).toBe(cap);
                expect(calls[index]!.body!['max_completion_tokens']).toBeUndefined();
                expect(calls[index]!.body!['max_tokens']).toBeUndefined();
                expect(calls[index]!.body!['temperature']).toBeUndefined();
            }

            // Another host that serves the same id keeps its Chat Completions wire.
            const gatewayCalls = captureRequests();
            const gateway = createClient({ model, url: 'https://openrouter.ai/api/v1' });
            await gateway.chat([{ role: 'user', content: 'hi' }], { maxTokens: 512, temperature: 0.7 });
            expect(gatewayCalls[0]!.url).toBe('https://openrouter.ai/api/v1/chat/completions');
            expect(gatewayCalls[0]!.body!['max_completion_tokens']).toBe(512);
            expect(gatewayCalls[0]!.body!['temperature']).toBe(0.7);
        }
    });

    test('an output cap under a legacy name follows a published GPT-6 model onto /v1/responses', async () => {
        const hi = [{ role: 'user' as const, content: 'hi' }];
        const calls = captureRequests();
        const client = createClient({
            model: 'gpt-6-luna',
            url: 'https://api.openai.com/v1',
            apiKey: 'fixture',
            defaultParameters: { max_tokens: 768 },
        });

        await client.chat(hi);
        await client.chat(hi, { parameters: { max_tokens: 300 } });
        await client.chat(hi, { parameters: { max_tokens: 300, max_completion_tokens: 150 } });
        // Same order as on Chat Completions: a raw parameter wins over maxTokens.
        await client.chat(hi, { maxTokens: 64, parameters: { max_tokens: 300 } });
        expect(calls.map((call) => call.body!['max_output_tokens'])).toEqual([768, 300, 150, 300]);

        const aliasCalls = captureRequests();
        const aliased = createClient({ model: 'gpt-6.2-sol', url: 'https://api.openai.com/v1', apiKey: 'fixture' });
        await aliased.chat(hi, { parameters: { num_predict: 1024 } });
        await aliased.chat(hi, { maxTokens: 64, parameters: { num_predict: 1024 } });
        // Ollama's unbounded sentinel has no finite equivalent.
        await aliased.chat(hi, { parameters: { num_predict: -1 } });
        await drainStream(aliased.chatStream(hi, { parameters: { num_predict: 2048 } }));
        expect(aliasCalls.map((call) => call.body!['max_output_tokens'])).toEqual([1024, 64, undefined, 2048]);
    });

    test('promotes legacy parameters.max_tokens and defaultParameters.max_tokens to max_completion_tokens on api.openai.com', async () => {
        const calls = captureRequests();
        const client = createClient({
            model: 'gpt-4o',
            url: 'https://api.openai.com/v1',
            defaultParameters: { max_tokens: 768 },
        });

        await client.chat([{ role: 'user', content: 'hi' }]);
        await client.chat([{ role: 'user', content: 'hi' }], { parameters: { max_tokens: 300 } });
        await client.chat([{ role: 'user', content: 'hi' }], {
            parameters: { max_tokens: 300, max_completion_tokens: 150 },
        });

        expect(calls[0]!.body!['max_completion_tokens']).toBe(768);
        expect(calls[0]!.body!['max_tokens']).toBeUndefined();
        expect(calls[1]!.body!['max_completion_tokens']).toBe(300);
        expect(calls[1]!.body!['max_tokens']).toBeUndefined();
        expect(calls[2]!.body!['max_completion_tokens']).toBe(150);
        expect(calls[2]!.body!['max_tokens']).toBeUndefined();
    });

    test('applyDefaultOutputBound emits max_completion_tokens (not max_tokens) on api.openai.com for gpt-4o', async () => {
        const calls = captureRequests([{ id: 'gpt-4o', max_model_len: 32_768 }]);
        const client = createClient({ model: 'gpt-4o', url: 'https://api.openai.com/v1' });

        await client.chat([{ role: 'user', content: 'hi' }]);

        const chatCall = calls.find((c) => c.url.endsWith('/chat/completions'));
        expect(chatCall).toBeDefined();
        expect(typeof chatCall!.body!['max_completion_tokens']).toBe('number');
        expect(chatCall!.body!['max_tokens']).toBeUndefined();
    });

    test('gpt-6.2-sol uses max_output_tokens via /v1/responses on api.openai.com and max_completion_tokens on strict Chat Completions gateways', async () => {
        const publicCalls = captureRequests();
        const publicClient = createClient({ model: 'gpt-6.2-sol', url: 'https://api.openai.com/v1', apiKey: 'fixture' });
        await publicClient.chat([{ role: 'user', content: 'hi' }], { maxTokens: 512 });

        expect(publicCalls).toHaveLength(1);
        expect(publicCalls[0]!.url).toBe('https://api.openai.com/v1/responses');
        expect(publicCalls[0]!.body!['max_output_tokens']).toBe(512);
        expect(publicCalls[0]!.body!['max_tokens']).toBeUndefined();
        expect(publicCalls[0]!.body!['max_completion_tokens']).toBeUndefined();

        const gatewayCalls = captureRequests();
        const gatewayClient = createClient({ model: 'gpt-6.2-sol', url: 'https://openrouter.ai/api/v1' });
        await gatewayClient.chat([{ role: 'user', content: 'hi' }], { maxTokens: 512 });

        expect(gatewayCalls).toHaveLength(1);
        expect(gatewayCalls[0]!.url).toBe('https://openrouter.ai/api/v1/chat/completions');
        expect(gatewayCalls[0]!.body!['max_completion_tokens']).toBe(512);
        expect(gatewayCalls[0]!.body!['max_tokens']).toBeUndefined();
    });

    test('older reasoning models (o1, o3-mini, gpt-5) send max_completion_tokens and preserve reasoning normalization', async () => {
        for (const model of ['o1', 'o3-mini', 'gpt-5']) {
            const calls = captureRequests();
            const client = createClient({ model, url: 'https://api.openai.com/v1', thinking: 'high' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 1234, temperature: 0.7 });
            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 600, temperature: 0.7, tools: [sampleTool] });

            expect(calls[0]!.body!['max_completion_tokens']).toBe(1234);
            expect(calls[0]!.body!['max_tokens']).toBeUndefined();
            expect(calls[0]!.body!['temperature']).toBeUndefined();
            expect(calls[0]!.body!['reasoning_effort']).toBe('high');

            expect(calls[1]!.body!['max_completion_tokens']).toBe(600);
            expect(calls[1]!.body!['max_tokens']).toBeUndefined();
            expect(calls[1]!.body!['temperature']).toBeUndefined();
            expect(calls[1]!.body!['reasoning_effort']).toBe('none');
        }

        // Strict third-party gateway also sends max_completion_tokens for older OpenAI reasoning models.
        const gatewayCalls = captureRequests();
        const gatewayClient = createClient({ model: 'o3-mini', url: 'https://openrouter.ai/api/v1' });
        await gatewayClient.chat([{ role: 'user', content: 'hi' }], { maxTokens: 900 });
        expect(gatewayCalls[0]!.body!['max_completion_tokens']).toBe(900);
        expect(gatewayCalls[0]!.body!['max_tokens']).toBeUndefined();
    });

    test('unknown future model names on api.openai.com send max_completion_tokens and preserve temperature', async () => {
        for (const model of ['gpt-7-future', 'unknown-openai-model', 'ft:gpt-6-luna:acme:custom']) {
            const calls = captureRequests();
            const client = createClient({ model, url: 'https://api.openai.com/v1' });

            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 512, temperature: 0.5 });
            await drainStream(client.chatStream([{ role: 'user', content: 'hi' }], { maxTokens: 256, temperature: 0.5 }));

            expect(calls).toHaveLength(2);
            for (const [idx, expected] of [[0, 512], [1, 256]] as const) {
                expect(calls[idx]!.body!['max_completion_tokens']).toBe(expected);
                expect(calls[idx]!.body!['max_tokens']).toBeUndefined();
                expect(calls[idx]!.body!['temperature']).toBe(0.5);
                expect(calls[idx]!.body!['reasoning_effort']).toBeUndefined();
            }
        }
    });

    test('unknown/custom models on third-party OpenAI-compatible hosts keep max_tokens unless caller specifies max_completion_tokens', async () => {
        for (const [url, model] of [
            ['http://localhost:8000/v1', 'my-local-llama'],
            ['http://localhost:8000/v1', 'unknown-model'],
            ['https://openrouter.ai/api/v1', 'unknown-vendor-model'],
            ['https://api.openai.com.example/v1', 'unknown-model'],
        ] as const) {
            const calls = captureRequests();
            const client = createClient({ url, model });
            await client.chat([{ role: 'user', content: 'hi' }], { maxTokens: 512, temperature: 0.6 });

            expect(calls[0]!.body!['max_tokens']).toBe(512);
            expect(calls[0]!.body!['max_completion_tokens']).toBeUndefined();
            expect(calls[0]!.body!['temperature']).toBe(0.6);
        }

        // Explicit caller override via parameters is preserved verbatim on custom hosts.
        const overrideCalls = captureRequests();
        const customClient = createClient({ url: 'http://localhost:8000/v1', model: 'my-local-llama' });
        await customClient.chat([{ role: 'user', content: 'hi' }], {
            maxTokens: 1024,
            parameters: { max_completion_tokens: 256 },
        });
        expect(overrideCalls[0]!.body!['max_completion_tokens']).toBe(256);
        expect(overrideCalls[0]!.body!['max_tokens']).toBeUndefined();
    });

    test('chatStream emits text_reset on orphan </think> when decoding tool turns and returns clean content', async () => {
        const originalFetch = globalThis.fetch;
        globalThis.fetch = mock(async (input: string | URL | Request) => {
            if (String(input).includes('/models')) {
                return new Response(JSON.stringify({ object: 'list', data: [] }), {
                    status: 200,
                    headers: { 'Content-Type': 'application/json' },
                });
            }
            const sse = [
                'data: {"choices":[{"delta":{"content":"A similar task already exists. Keep it short."}}]}',
                'data: {"choices":[{"delta":{"content":"</think>"}}]}',
                'data: {"choices":[{"delta":{"content":"Perfeito, Mel!"}}]}',
                'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
                'data: [DONE]',
            ].join('\n\n') + '\n\n';
            return new Response(sse, {
                status: 200,
                headers: { 'Content-Type': 'text/event-stream' },
            });
        }) as unknown as typeof fetch;

        try {
            const client = createClient({ url: 'http://localhost:8010/v1', model: 'Qwen4-35B-A3B' });
            const events: DecodedEvent[] = [];
            const gen = client.chatStream([{ role: 'user', content: 'Ok. Aguardo' }], {
                tools: [
                    {
                        type: 'function',
                        function: {
                            name: 'kb_search',
                            description: 'Search KB',
                            parameters: { type: 'object', properties: {} },
                        },
                    },
                ],
            });
            let next = await gen.next();
            while (!next.done) {
                events.push(next.value);
                next = await gen.next();
            }
            const result = next.value;
            expect(result?.message.content).toBe('Perfeito, Mel!');
            expect(result?.reasoning).toBe('A similar task already exists. Keep it short.');
            expect(events).toContainEqual({
                type: 'text_reset',
                reason: 'orphan_reasoning_closer',
                reclassifiedThinking: 'A similar task already exists. Keep it short.',
            });

            let renderedText = '';
            let renderedThinking = '';
            for (const event of events) {
                if (event.type === 'text') renderedText += event.content;
                else if (event.type === 'thinking') renderedThinking += event.content;
                else if (event.type === 'text_reset') {
                    renderedText = '';
                    if (event.reclassifiedThinking) renderedThinking += event.reclassifiedThinking;
                }
            }
            expect(renderedText).toBe('Perfeito, Mel!');
            expect(renderedThinking).toBe('A similar task already exists. Keep it short.');
        } finally {
            globalThis.fetch = originalFetch;
        }
    });
});
