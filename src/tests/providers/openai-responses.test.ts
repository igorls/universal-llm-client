/**
 * OpenAI Responses API Provider Tests
 *
 * Pins the wire contract of the ChatGPT-backend dialect: the request shape
 * (store/include/instructions/flat tools), the message → input item mapping,
 * SSE event decoding, encrypted-reasoning carry-over across a tool loop, and
 * quota-error classification.
 */

import { describe, test, expect, mock, beforeEach, afterEach } from 'bun:test';
import { ResponsesClient, parseModelVariant, type ResponsesClientOptions } from '../../providers/openai-responses.js';
import { OpenAICompatibleClient } from '../../providers/openai.js';
import { AIModelApiType } from '../../interfaces.js';
import { LLMHttpError, LLMProviderError, classifyFailure } from '../../errors.js';
import type { ChatOptions, LLMChatMessage, LLMToolDefinition } from '../../interfaces.js';
import type { DecodedEvent } from '../../stream-decoder.js';

// ============================================================================
// Helpers
// ============================================================================

interface Captured {
    url: string;
    headers: Record<string, string>;
    body: Record<string, unknown>;
}

/** Mock an SSE response built from Responses-API event frames. */
function mockSSE(events: Array<Record<string, unknown>>): Captured {
    const cap: Captured = { url: '', headers: {}, body: {} };
    const payload = events.map((e) => `event: ${String(e['type'])}\ndata: ${JSON.stringify(e)}\n\n`).join('');

    globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
        cap.url = String(input);
        cap.headers = (init?.headers as Record<string, string>) ?? {};
        cap.body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
        return new Response(payload, {
            status: 200,
            headers: { 'Content-Type': 'text/event-stream' },
        });
    }) as typeof fetch;

    return cap;
}

function createClient(overrides: Record<string, unknown> = {}): ResponsesClient {
    return new ResponsesClient({
        model: 'gpt-5.2-codex',
        url: 'https://chatgpt.com/backend-api/codex',
        authResolver: async () => ({ accessToken: 'tok_123', accountId: 'acct_abc' }),
        originator: 'codex_cli_rs',
        ...overrides,
    });
}

async function drain(
    stream: AsyncGenerator<DecodedEvent, unknown, unknown>,
): Promise<{ events: DecodedEvent[]; result: unknown }> {
    const events: DecodedEvent[] = [];
    let next = await stream.next();
    while (!next.done) {
        events.push(next.value);
        next = await stream.next();
    }
    return { events, result: next.value };
}

const TEXT_STREAM = [
    { type: 'response.output_text.delta', delta: 'Hello' },
    { type: 'response.output_text.delta', delta: ' world' },
    {
        type: 'response.completed',
        response: {
            usage: {
                input_tokens: 100,
                output_tokens: 20,
                total_tokens: 120,
                input_tokens_details: { cached_tokens: 64 },
                output_tokens_details: { reasoning_tokens: 12 },
            },
        },
    },
];

// ============================================================================
// Tests
// ============================================================================

describe('ResponsesClient', () => {
    test('the public OpenAI client sends GPT-6.2 tool turns and session effort through Responses', async () => {
        const cap = mockSSE(TEXT_STREAM);
        const client = new OpenAICompatibleClient({
            model: 'gpt-6.2-sol:medium', url: 'https://api.openai.com/v1',
            apiKey: 'fixture', apiType: AIModelApiType.OpenAI,
        });
        const tools: LLMToolDefinition[] = [{
            type: 'function', function: { name: 'fixture_tool', description: '', parameters: { type: 'object' } },
        }];
        const messages: LLMChatMessage[] = [{ role: 'user', content: 'Test' }];
        await drain(client.chatStream(messages, { thinking: 'max', tools }));
        expect(cap.url).toBe('https://api.openai.com/v1/responses');
        expect(cap.body).toMatchObject({
            // `strict: false` keeps the tool's optional parameters optional.
            model: 'gpt-6.2-sol', reasoning: { effort: 'max' }, tools: [{ name: 'fixture_tool', strict: false }],
        });
        await client.chat(messages, { thinking: false });
        expect(cap.body['reasoning']).toMatchObject({ effort: 'low' });
        await client.chat(messages, { thinking: 'xhigh' });
        expect(cap.body['reasoning']).toMatchObject({ effort: 'xhigh' });
    });

    test('the public OpenAI client sends every published GPT-6 model through Responses', async () => {
        const messages: LLMChatMessage[] = [{ role: 'user', content: 'Test' }];
        const alwaysReasons = [
            'gpt-6.3-astra', 'gpt-6.2-astra', 'gpt-6.2-sol', 'gpt-6.1-sol', 'gpt-6-astra',
            'gpt-6.3-astra-healthcare', 'gpt-6.2-astra-healthcare', 'gpt-6.2-sol-healthcare', 'gpt-6.1-sol-healthcare',
            'gpt-6-astra-healthcare',
        ];
        const acceptsOff = ['gpt-6.1-terra', 'gpt-6-sol', 'gpt-6-luna', 'gpt-6.1-terra-healthcare', 'gpt-6-luna-healthcare'];
        for (const model of [...alwaysReasons, ...acceptsOff]) {
            const cap = mockSSE(TEXT_STREAM);
            const client = new OpenAICompatibleClient({
                model, url: 'https://api.openai.com/v1', apiKey: 'fixture', apiType: AIModelApiType.OpenAI,
            });
            // No tools: these models use Responses for every request.
            await client.chat(messages, { thinking: false });
            expect(cap.url).toBe('https://api.openai.com/v1/responses');
            expect(cap.body['model']).toBe(model);
            if (alwaysReasons.includes(model)) {
                expect(cap.body['reasoning']).toMatchObject({ effort: 'low' });
            } else {
                // Stated, because the API applies the default effort when it is left out.
                expect(cap.body['reasoning']).toEqual({ effort: 'none' });
            }
            // No published model accepts `minimal`.
            await client.chat(messages, { thinking: 'minimal' });
            expect(cap.body['reasoning']).toMatchObject({ effort: 'low' });
            await client.chat(messages, { thinking: 'max' });
            expect(cap.body['reasoning']).toMatchObject({ effort: 'max' });
            await client.chat(messages);
            expect(cap.body['reasoning']).toMatchObject({ effort: 'medium' });
            expect(await client.getModelInfo()).toMatchObject({ contextLength: 1_050_000, contextLengthSource: 'inferred' });
        }
    });

    test('the effort rules follow the model, and reasoning off is stated only on the public API', async () => {
        const messages: LLMChatMessage[] = [{ role: 'user', content: 'Test' }];
        // Subscription backend: a model that always reasons still gets Low.
        for (const model of ['gpt-6.3-astra', 'gpt-6.1-sol', 'gpt-6-astra', 'gpt-6.2-sol-healthcare']) {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ model: `${model}:none` }).chat(messages);
            expect(cap.body).toMatchObject({ model, reasoning: { effort: 'low' } });
        }
        // Subscription backend: `none` sends no reasoning settings at all.
        // `gpt-6-sol-healthcare` is not a model: a variant is listed by its exact id, never derived.
        for (const model of ['gpt-6.1-terra', 'gpt-6-sol', 'gpt-6-luna', 'gpt-6-luna-healthcare', 'gpt-6.9-fixture', 'gpt-6-sol-healthcare']) {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ model: `${model}:none` }).chat(messages);
            expect(cap.body['model']).toBe(model);
            expect(cap.body['reasoning']).toBeUndefined();
        }
        // `minimal` becomes `low` for a published model on any host, and passes through otherwise.
        for (const [model, effort] of [['gpt-6-luna', 'low'], ['gpt-6.2-sol', 'low'], ['gpt-6.9-fixture', 'minimal']] as const) {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ model: `${model}:minimal` }).chat(messages);
            expect(cap.body['reasoning']).toMatchObject({ effort });
        }
        // Public API: an unlisted model gets no reasoning field it may not know.
        const cap = mockSSE(TEXT_STREAM);
        const publicApi = { url: 'https://api.openai.com/v1', apiKey: 'fixture', authResolver: undefined, originator: undefined };
        await createClient({ ...publicApi, model: 'gpt-6.9-fixture:none' }).chat(messages);
        expect(cap.body['reasoning']).toBeUndefined();
        await createClient({ ...publicApi, model: 'gpt-6-luna:none' }).chat(messages);
        expect(cap.body['reasoning']).toEqual({ effort: 'none' });
    });

    test('reports the public GPT-6.2 window without applying it to the subscription backend', async () => {
        const model = 'gpt-6.2-sol:medium';
        const publicApi = createClient({ model, url: 'https://api.openai.com/v1' });
        expect(await publicApi.getModelInfo()).toMatchObject({ model: 'gpt-6.2-sol', contextLength: 1_050_000 });
        expect(await createClient({ model }).getModelInfo()).toMatchObject({ contextLengthSource: 'assumed' });
    });

    test('sends an explicit OpenAI tier over SSE and reports the tier the server used', async () => {
        const cap = mockSSE([{
            type: 'response.completed',
            response: { model: 'fixture-served-snapshot', service_tier: 'priority', reasoning: { effort: 'medium' } },
        }]);
        const client = createClient({ url: 'https://api.openai.com/v1', serviceTier: 'ultrafast' });
        const result = await client.chat([{ role: 'user', content: 'Hello' }], { serviceTier: 'fast' });
        expect(cap.body['service_tier']).toBe('fast');
        expect(cap.body['stream']).toBe(true);
        expect(result.serviceTier).toBe('priority');
        expect(result.model).toBe('fixture-served-snapshot');
        expect(result.reasoningEffort).toBe('medium');
    });

    let originalFetch: typeof globalThis.fetch;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    // ========================================================================

    describe('request shape', () => {
        test('posts to /responses with the ChatGPT backend headers', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([{ role: 'user', content: 'hi' }]);

            expect(cap.url).toBe('https://chatgpt.com/backend-api/codex/responses');
            expect(cap.headers['Authorization']).toBe('Bearer tok_123');
            expect(cap.headers['chatgpt-account-id']).toBe('acct_abc');
            expect(cap.headers['OpenAI-Beta']).toBe('responses=experimental');
            expect(cap.headers['originator']).toBe('codex_cli_rs');
            expect(cap.headers['accept']).toBe('text/event-stream');
        });

        test('sends the mandatory stateless flags', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([{ role: 'user', content: 'hi' }]);

            // store:false is required by the backend; without the encrypted-content
            // include, reasoning cannot survive between tool-loop iterations.
            expect(cap.body['store']).toBe(false);
            expect(cap.body['stream']).toBe(true);
            expect(cap.body['include']).toEqual(['reasoning.encrypted_content']);
        });

        test('omits sampling params the reasoning models reject', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([{ role: 'user', content: 'hi' }], {
                temperature: 0.2,
                maxTokens: 500,
            });

            expect(cap.body['temperature']).toBeUndefined();
            expect(cap.body['max_tokens']).toBeUndefined();
            expect(cap.body['max_output_tokens']).toBeUndefined();
        });

        test('conversationId drives the prompt-cache headers and prompt_cache_key on OpenAI/Codex hosts', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ conversationId: 'conv_42' }).chat([{ role: 'user', content: 'hi' }]);

            expect(cap.headers['session_id']).toBe('conv_42');
            expect(cap.headers['conversation_id']).toBe('conv_42');
            expect(cap.body['prompt_cache_key']).toBe('conv_42');

            const publicCap = mockSSE(TEXT_STREAM);
            await createClient({ url: 'https://api.openai.com/v1' }).chat(
                [{ role: 'user', content: 'hi' }],
                { conversationId: 'conv_public_99' },
            );
            expect(publicCap.headers['session_id']).toBe('conv_public_99');
            expect(publicCap.headers['conversation_id']).toBe('conv_public_99');
            expect(publicCap.body['prompt_cache_key']).toBe('conv_public_99');

            const streamCap = mockSSE(TEXT_STREAM);
            await drain(
                createClient({ url: 'https://api.openai.com/v1' }).chatStream(
                    [{ role: 'user', content: 'hi' }],
                    { conversationId: 'conv_stream_7' },
                ),
            );
            expect(streamCap.headers['session_id']).toBe('conv_stream_7');
            expect(streamCap.headers['conversation_id']).toBe('conv_stream_7');
            expect(streamCap.body['prompt_cache_key']).toBe('conv_stream_7');
        });

        test('omits prompt_cache_key on non-OpenAI Responses hosts and when conversationId is empty or unset', async () => {
            for (const url of [
                'https://openrouter.ai/api/v1',
                'http://localhost:8000/v1',
                'https://chatgpt.com.example/backend-api/codex',
            ]) {
                const cap = mockSSE(TEXT_STREAM);
                await createClient({ url }).chat([{ role: 'user', content: 'hi' }], { conversationId: 'conv_3p' });
                expect(cap.body['prompt_cache_key']).toBeUndefined();
                expect(Object.prototype.hasOwnProperty.call(cap.body, 'prompt_cache_key')).toBe(false);
            }

            for (const conversationId of [undefined, '', '   ']) {
                const cap = mockSSE(TEXT_STREAM);
                await createClient({ url: 'https://api.openai.com/v1', conversationId: 'boot-default' }).chat(
                    [{ role: 'user', content: 'hi' }],
                    conversationId === undefined ? undefined : { conversationId },
                );
                if (conversationId === undefined) {
                    expect(cap.body['prompt_cache_key']).toBe('boot-default');
                } else {
                    expect(cap.body['prompt_cache_key']).toBeUndefined();
                    expect(cap.headers['session_id']).toBeUndefined();
                    expect(cap.headers['conversation_id']).toBeUndefined();
                }
            }

            const unsetCap = mockSSE(TEXT_STREAM);
            await createClient({ url: 'https://api.openai.com/v1' }).chat([{ role: 'user', content: 'hi' }]);
            expect(unsetCap.body['prompt_cache_key']).toBeUndefined();
        });

        test('per-call conversation routing is isolated across concurrent chats', async () => {
            const captures: Array<{ input: string; session: string; conversation: string }> = [];
            const payload = TEXT_STREAM.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
            globalThis.fetch = mock(async (_input, init) => {
                const body = JSON.parse(String(init?.body));
                const headers = init?.headers as Record<string, string>;
                captures.push({
                    input: body.input[0].content[0].text,
                    session: headers['session_id']!,
                    conversation: headers['conversation_id']!,
                });
                return new Response(payload, { headers: { 'content-type': 'text/event-stream' } });
            }) as typeof fetch;
            const shared = createClient({ conversationId: 'boot-default' });
            await Promise.all(
                ['chat-a', 'chat-b'].map((conversationId) =>
                    shared.chat([{ role: 'user', content: conversationId }], { conversationId } as any),
                ),
            );
            expect(captures.sort((a, b) => a.input.localeCompare(b.input))).toEqual([
                { input: 'chat-a', session: 'chat-a', conversation: 'chat-a' },
                { input: 'chat-b', session: 'chat-b', conversation: 'chat-b' },
            ]);
            await shared.chat([{ role: 'user', content: 'fallback' }]);
            expect(captures.at(-1)?.session).toBe('boot-default');
        });

        test('throws before hitting the network when no token is available', async () => {
            const cap = mockSSE(TEXT_STREAM);
            const client = new ResponsesClient({
                model: 'gpt-5.2-codex',
                authResolver: async () => ({ accessToken: '' }),
            });

            await expect(client.chat([{ role: 'user', content: 'hi' }])).rejects.toThrow(LLMProviderError);
            expect(cap.url).toBe('');
        });
    });

    // ========================================================================

    describe('model variants', () => {
        test('legacy Ultra selections send Max without implying delegation', async () => {
            for (const options of [
                { model: 'gpt-6-astra:ultra' },
                { model: 'gpt-6-astra', reasoningEffort: 'ultra' },
            ]) {
                const cap = mockSSE(TEXT_STREAM);
                await createClient(options).chat([{ role: 'user', content: 'hi' }]);
                expect(cap.body['model']).toBe('gpt-6-astra');
                expect(cap.body['reasoning']).toMatchObject({ effort: 'max' });
            }
        });

        test('a persistent selection runs for hours only on the call that allows it', async () => {
            const startedAt = Date.now() - 3_600_000;
            const send = async (options: ChatOptions, client: Partial<ResponsesClientOptions> = {}) => {
                const cap = mockSSE(TEXT_STREAM);
                await createClient({ model: 'gpt-6.3-astra:persistent', ...client }).chat(
                    [{ role: 'user', content: 'hi' }],
                    options,
                );
                expect(cap.body['model']).toBe('gpt-6.3-astra');
                return cap.body as { reasoning: { effort: string }; input: { role: string; content: { text: string }[] }[] };
            };

            // The persistent mode wins over a thinking default set elsewhere.
            const persistent = await send({ persistentReasoning: { startedAt }, thinking: 'high' });
            expect(persistent.reasoning.effort).toBe('disabled');
            const note = persistent.input.at(-1)!;
            expect(note.role).toBe('developer');
            const deadline = new Date(startedAt + 86_400_000).toISOString().slice(0, 19).replace('T', ' ');
            expect(note.content[0]!.text).toContain(`Task deadline: ${deadline} UTC.`);

            // A title, a finished budget, and a backend without the mode all run at a normal effort.
            for (const body of [
                await send({}),
                await send({ persistentReasoning: { startedAt: startedAt - 86_400_000 } }),
                await send({ persistentReasoning: { startedAt } }, { url: 'https://api.openai.com/v1' }),
            ]) {
                expect(body.reasoning.effort).toBe('medium');
                expect(body.input.at(-1)!.role).toBe('user');
            }
            expect((await send({ thinking: 'low' })).reasoning.effort).toBe('low');
        });

        test('parses an effort suffix', () => {
            expect(parseModelVariant('gpt-5.2-codex:xhigh')).toEqual({ model: 'gpt-5.2-codex', effort: 'xhigh' });
        });

        test('leaves a plain model name alone', () => {
            expect(parseModelVariant('gpt-5.2-codex')).toEqual({ model: 'gpt-5.2-codex' });
        });

        test('ignores a suffix that is not an effort level', () => {
            expect(parseModelVariant('gpt-5.2:turbo')).toEqual({ model: 'gpt-5.2:turbo' });
        });

        test('the suffix reaches the wire as model + reasoning.effort', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ model: 'gpt-5.2-codex:high' }).chat([{ role: 'user', content: 'hi' }]);

            expect(cap.body['model']).toBe('gpt-5.2-codex');
            expect(cap.body['reasoning']).toMatchObject({ effort: 'high' });
        });

        test('effort "none" drops the reasoning block entirely', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ model: 'gpt-5.2:none' }).chat([{ role: 'user', content: 'hi' }]);

            expect(cap.body['reasoning']).toBeUndefined();
        });
    });

    // ========================================================================

    describe('message → input mapping', () => {
        test('hoists system messages into instructions on the ChatGPT backend', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([
                { role: 'system', content: 'You are terse.' },
                { role: 'user', content: 'hi' },
            ]);

            expect(cap.body['instructions']).toBe('You are terse.');
            expect(cap.body['input']).toEqual([
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'hi' }] },
            ]);
        });

        test('an instructions override demotes system messages to developer items', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient({ instructions: 'CODEX PROMPT' }).chat([
                { role: 'system', content: 'BentoKit prompt' },
                { role: 'user', content: 'hi' },
            ]);

            // The host prompt must not be silently dropped when the backend's
            // canonical instructions take the top-level slot.
            expect(cap.body['instructions']).toBe('CODEX PROMPT');
            expect(cap.body['input']).toEqual([
                { type: 'message', role: 'developer', content: [{ type: 'input_text', text: 'BentoKit prompt' }] },
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'hi' }] },
            ]);
        });

        describe('system prompt placement', () => {
            const PUBLIC_API = { url: 'https://api.openai.com/v1', model: 'gpt-6.2-sol' };
            const developer = (text: string) => ({
                type: 'message',
                role: 'developer',
                content: [{ type: 'input_text', text }],
            });
            const user = (text: string) => ({ type: 'message', role: 'user', content: [{ type: 'input_text', text }] });

            // From GPT-6.2 on, the public API appends top-level instructions
            // after `input`, where they are never cached and are billed in full
            // on every request; a leading developer message is cacheable.
            test('on the public API the system prompt is the first developer item, not instructions', async () => {
                const cap = mockSSE(TEXT_STREAM);
                await createClient(PUBLIC_API).chat([
                    { role: 'system', content: 'You are terse.' },
                    { role: 'user', content: 'hi' },
                ]);

                expect(cap.body['instructions']).toBeUndefined();
                expect(cap.body['input']).toEqual([developer('You are terse.'), user('hi')]);
            });

            test('on the public API each system message keeps its place in the conversation', async () => {
                const cap = mockSSE(TEXT_STREAM);
                await createClient(PUBLIC_API).chat([
                    { role: 'system', content: 'Stable prompt.' },
                    { role: 'user', content: 'a' },
                    { role: 'system', content: 'Late note.' },
                    { role: 'user', content: 'b' },
                ]);

                expect(cap.body['instructions']).toBeUndefined();
                expect(cap.body['input']).toEqual([
                    developer('Stable prompt.'),
                    user('a'),
                    developer('Late note.'),
                    user('b'),
                ]);
            });

            test('a follow-up request starts with the same items as the one before it', async () => {
                const first = mockSSE(TEXT_STREAM);
                const client = createClient(PUBLIC_API);
                await client.chat([
                    { role: 'system', content: 'Stable prompt.' },
                    { role: 'user', content: 'a' },
                ]);
                const firstInput = first.body['input'] as unknown[];

                const second = mockSSE(TEXT_STREAM);
                await client.chat([
                    { role: 'system', content: 'Stable prompt.' },
                    { role: 'user', content: 'a' },
                    { role: 'assistant', content: 'b' },
                    { role: 'user', content: 'c' },
                ]);

                expect((second.body['input'] as unknown[]).slice(0, firstInput.length)).toEqual(firstInput);
            });

            test('an explicit placement wins over the endpoint default', async () => {
                const hoisted = mockSSE(TEXT_STREAM);
                await createClient({ ...PUBLIC_API, systemPromptPlacement: 'instructions' }).chat([
                    { role: 'system', content: 'P' },
                    { role: 'user', content: 'hi' },
                ]);
                expect(hoisted.body['instructions']).toBe('P');
                expect(hoisted.body['input']).toEqual([user('hi')]);

                const inline = mockSSE(TEXT_STREAM);
                await createClient({ systemPromptPlacement: 'developer' }).chat([
                    { role: 'system', content: 'P' },
                    { role: 'user', content: 'hi' },
                ]);
                expect(inline.body['instructions']).toBeUndefined();
                expect(inline.body['input']).toEqual([developer('P'), user('hi')]);
            });

            test('an instructions override still takes the top-level slot on the public API', async () => {
                const cap = mockSSE(TEXT_STREAM);
                await createClient({ ...PUBLIC_API, instructions: 'OVERRIDE' }).chat([
                    { role: 'system', content: 'P' },
                    { role: 'user', content: 'hi' },
                ]);

                expect(cap.body['instructions']).toBe('OVERRIDE');
                expect(cap.body['input']).toEqual([developer('P'), user('hi')]);
            });
        });

        test('assistant text uses output_text, user text uses input_text', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([
                { role: 'user', content: 'a' },
                { role: 'assistant', content: 'b' },
                { role: 'user', content: 'c' },
            ]);

            expect(cap.body['input']).toEqual([
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'a' }] },
                { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'b' }] },
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'c' }] },
            ]);
        });

        test('images map to input_image parts', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([
                {
                    role: 'user',
                    content: [
                        { type: 'text', text: 'what is this' },
                        { type: 'image_url', image_url: { url: 'data:image/png;base64,AAA' } },
                    ],
                },
            ]);

            expect(cap.body['input']).toEqual([
                {
                    type: 'message',
                    role: 'user',
                    content: [
                        { type: 'input_text', text: 'what is this' },
                        { type: 'input_image', image_url: 'data:image/png;base64,AAA' },
                    ],
                },
            ]);
        });

        test('tool calls and results become function_call / function_call_output items', async () => {
            const cap = mockSSE(TEXT_STREAM);
            const messages: LLMChatMessage[] = [
                { role: 'user', content: 'read a file' },
                {
                    role: 'assistant',
                    content: '',
                    tool_calls: [
                        { id: 'call_1', type: 'function', function: { name: 'read', arguments: '{"p":"a.ts"}' } },
                    ],
                },
                { role: 'tool', tool_call_id: 'call_1', content: 'file contents' },
            ];
            await createClient().chat(messages);

            expect(cap.body['input']).toEqual([
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'read a file' }] },
                { type: 'function_call', call_id: 'call_1', name: 'read', arguments: '{"p":"a.ts"}' },
                { type: 'function_call_output', call_id: 'call_1', output: 'file contents' },
            ]);
        });

        test('an assistant turn with no text emits only its function_call', async () => {
            const cap = mockSSE(TEXT_STREAM);
            await createClient().chat([
                { role: 'user', content: 'go' },
                {
                    role: 'assistant',
                    content: '',
                    tool_calls: [{ id: 'c1', type: 'function', function: { name: 'ls', arguments: '{}' } }],
                },
            ]);

            const input = cap.body['input'] as Array<Record<string, unknown>>;
            expect(input.filter((i) => i['role'] === 'assistant')).toHaveLength(0);
        });

        test('tool schemas are flattened out of the function wrapper', async () => {
            const cap = mockSSE(TEXT_STREAM);
            const tools: LLMToolDefinition[] = [
                {
                    type: 'function',
                    function: {
                        name: 'read_file',
                        description: 'Read a file',
                        parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] },
                    },
                },
            ];
            await createClient().chat([{ role: 'user', content: 'hi' }], { tools });

            expect(cap.body['tools']).toEqual([
                {
                    type: 'function',
                    name: 'read_file',
                    description: 'Read a file',
                    parameters: { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] },
                    strict: false,
                },
            ]);
        });
    });

    // ========================================================================

    describe('tool strictness', () => {
        /** Send one tool with the given schema and return it as it went on the wire. */
        async function sentTool(parameters: Record<string, unknown>): Promise<Record<string, unknown>> {
            const cap = mockSSE(TEXT_STREAM);
            const tools = [
                { type: 'function', function: { name: 'fixture_tool', description: 'Fixture', parameters } },
            ] as unknown as LLMToolDefinition[];
            await createClient().chat([{ role: 'user', content: 'hi' }], { tools });
            const [tool] = cap.body['tools'] as Array<Record<string, unknown>>;
            if (!tool) throw new Error('no tool was sent');
            return tool;
        }

        const closed = (properties: Record<string, unknown>, required: string[]): Record<string, unknown> => ({
            type: 'object',
            properties,
            required,
            additionalProperties: false,
        });

        test('a tool with an optional parameter opts out of strict mode', async () => {
            const parameters = {
                type: 'object',
                properties: {
                    command: { type: 'string' },
                    cwd: { type: 'string' },
                    force: { type: 'boolean' },
                    readyText: { type: 'string' },
                },
                required: ['command'],
                additionalProperties: false,
            };
            const tool = await sentTool(parameters);

            expect(tool['strict']).toBe(false);
            // The schema itself is not rewritten: optional stays optional.
            expect(tool['parameters']).toEqual(parameters);
        });

        test('a schema already in strict form leaves strict unstated', async () => {
            const parameters = closed(
                {
                    path: { type: 'string' },
                    encoding: { type: ['string', 'null'], enum: ['utf8', 'base64', null] },
                    range: { anyOf: [closed({ from: { type: 'integer' } }, ['from']), { type: 'null' }] },
                    tags: { type: 'array', items: closed({ label: { type: 'string' } }, ['label']) },
                },
                ['path', 'encoding', 'range', 'tags'],
            );
            const tool = await sentTool(parameters);

            expect('strict' in tool).toBe(false);
            expect(tool['parameters']).toEqual(parameters);
        });

        test('a closed object with no parameters leaves strict unstated', async () => {
            expect('strict' in (await sentTool({ type: 'object', additionalProperties: false }))).toBe(false);
            expect('strict' in (await sentTool(closed({}, [])))).toBe(false);
        });

        test('an open object opts out, with or without declared properties', async () => {
            const open = { type: 'object', properties: { path: { type: 'string' } }, required: ['path'] };
            expect((await sentTool(open))['strict']).toBe(false);
            expect((await sentTool({ type: 'object' }))['strict']).toBe(false);
            expect((await sentTool({ ...open, additionalProperties: { type: 'string' } }))['strict']).toBe(false);
        });

        test('an optional parameter below the top level opts out', async () => {
            const optionalInside = closed({ a: { type: 'string' }, b: { type: 'string' } }, ['a']);
            const nested: Array<Record<string, unknown>> = [
                closed({ options: optionalInside }, ['options']),
                closed({ rows: { type: 'array', items: optionalInside } }, ['rows']),
                closed({ choice: { anyOf: [optionalInside, { type: 'null' }] } }, ['choice']),
                // A free-form object is open, so strict mode would close it.
                closed({ metadata: { type: 'object' } }, ['metadata']),
                // An object is recognised by its properties, with no `type`.
                closed({ options: { properties: { a: { type: 'string' } } } }, ['options']),
            ];
            for (const parameters of nested) {
                expect((await sentTool(parameters))['strict']).toBe(false);
            }
        });

        test('a schema this client cannot follow all the way opts out', async () => {
            const strictObject = closed({ a: { type: 'string' } }, ['a']);
            const unfollowed: Array<Record<string, unknown>> = [
                closed({ node: { $ref: '#/$defs/node' } }, ['node']),
                closed({ value: { oneOf: [strictObject, { type: 'null' }] } }, ['value']),
                closed({ value: { allOf: [strictObject] } }, ['value']),
                closed({ pair: { type: 'array', prefixItems: [strictObject] } }, ['pair']),
                { ...strictObject, patternProperties: { '^x-': { type: 'string' } } },
                // Tuple-form `items` and a malformed `anyOf` are not followed either.
                closed({ pair: { type: 'array', items: [strictObject] } }, ['pair']),
                closed({ value: { anyOf: strictObject } }, ['value']),
            ];
            for (const parameters of unfollowed) {
                expect((await sentTool(parameters))['strict']).toBe(false);
            }
        });

        test('a missing or malformed schema opts out instead of throwing', async () => {
            const cap = mockSSE(TEXT_STREAM);
            const malformed = { type: 'object', properties: ['path'], additionalProperties: false };
            const tools = [
                { type: 'function', function: { name: 'no_schema', description: 'Fixture' } },
                { type: 'function', function: { name: 'bad_schema', description: 'Fixture', parameters: malformed } },
            ] as unknown as LLMToolDefinition[];
            await createClient().chat([{ role: 'user', content: 'hi' }], { tools });

            const sent = cap.body['tools'] as Array<Record<string, unknown>>;
            expect(sent.map((tool) => tool['strict'])).toEqual([false, false]);
        });

        test('strict is decided per tool and is never stated as true', async () => {
            const cap = mockSSE(TEXT_STREAM);
            const define = (name: string, parameters: Record<string, unknown>): LLMToolDefinition =>
                ({ type: 'function', function: { name, description: 'Fixture', parameters } }) as LLMToolDefinition;
            const tools = [
                define('all_required', closed({ path: { type: 'string' } }, ['path'])),
                define('has_optional', closed({ path: { type: 'string' }, limit: { type: 'integer' } }, ['path'])),
            ];
            await createClient().chat([{ role: 'user', content: 'hi' }], { tools });

            const sent = cap.body['tools'] as Array<Record<string, unknown>>;
            expect(sent.map((tool) => [tool['name'], tool['strict']])).toEqual([
                ['all_required', undefined],
                ['has_optional', false],
            ]);
            expect(JSON.stringify(cap.body)).not.toContain('"strict":true');
        });
    });

    // ========================================================================

    describe('stream decoding', () => {
        test('text deltas yield text events and accumulate into the message', async () => {
            mockSSE(TEXT_STREAM);
            const { events, result } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));

            expect(events).toEqual([
                { type: 'text', content: 'Hello' },
                { type: 'text', content: ' world' },
            ]);
            expect((result as { message: LLMChatMessage }).message.content).toBe('Hello world');
        });

        test('reasoning deltas yield thinking events', async () => {
            mockSSE([
                { type: 'response.reasoning_summary_text.delta', delta: 'Plan: ' },
                { type: 'response.reasoning_text.delta', delta: 'read the file' },
                { type: 'response.output_text.delta', delta: 'done' },
                { type: 'response.completed', response: {} },
            ]);
            const { events, result } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));

            expect(events.filter((e) => e.type === 'thinking')).toEqual([
                { type: 'thinking', content: 'Plan: ' },
                { type: 'thinking', content: 'read the file' },
            ]);
            expect((result as { reasoning?: string }).reasoning).toBe('Plan: read the file');
        });

        test('assembles a tool call from streamed argument deltas', async () => {
            mockSSE([
                {
                    type: 'response.output_item.added',
                    output_index: 0,
                    item: { id: 'fc_1', type: 'function_call', call_id: 'call_9', name: 'read_file', arguments: '' },
                },
                { type: 'response.function_call_arguments.delta', item_id: 'fc_1', output_index: 0, delta: '{"path":' },
                { type: 'response.function_call_arguments.delta', item_id: 'fc_1', output_index: 0, delta: '"a.ts"}' },
                {
                    type: 'response.output_item.done',
                    output_index: 0,
                    item: { id: 'fc_1', type: 'function_call', call_id: 'call_9', name: 'read_file' },
                },
                { type: 'response.completed', response: {} },
            ]);
            const { events, result } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));

            expect(events).toEqual([
                {
                    type: 'tool_call',
                    calls: [
                        {
                            id: 'call_9',
                            type: 'function',
                            function: { name: 'read_file', arguments: '{"path":"a.ts"}' },
                        },
                    ],
                },
            ]);
            const response = result as { message: LLMChatMessage; finishReason?: string };
            expect(response.message.tool_calls).toHaveLength(1);
            expect(response.finishReason).toBe('tool_calls');
        });

        test('a complete arguments string on the done event wins over the deltas', async () => {
            mockSSE([
                {
                    type: 'response.output_item.added',
                    output_index: 0,
                    item: { id: 'fc_1', type: 'function_call', call_id: 'c1', name: 'ls', arguments: '' },
                },
                { type: 'response.function_call_arguments.delta', item_id: 'fc_1', output_index: 0, delta: '{"tr' },
                {
                    type: 'response.output_item.done',
                    output_index: 0,
                    item: {
                        id: 'fc_1',
                        type: 'function_call',
                        call_id: 'c1',
                        name: 'ls',
                        arguments: '{"truncated":false}',
                    },
                },
                { type: 'response.completed', response: {} },
            ]);
            const { events } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));

            expect(events[0]).toEqual({
                type: 'tool_call',
                calls: [{ id: 'c1', type: 'function', function: { name: 'ls', arguments: '{"truncated":false}' } }],
            });
        });

        test('maps usage including cached and reasoning token details', async () => {
            mockSSE(TEXT_STREAM);
            const { result } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));

            const usage = (result as { usage?: Record<string, number> }).usage;
            expect(usage).toMatchObject({
                inputTokens: 100,
                outputTokens: 20,
                totalTokens: 120,
                cachedTokens: 64,
                reasoningTokens: 12,
            });
            // lastCallUsage must mirror usage — context accounting reads it.
            expect((result as { lastCallUsage?: unknown }).lastCallUsage).toEqual(usage);
        });

        test('response.incomplete surfaces as the finish reason', async () => {
            mockSSE([
                { type: 'response.output_text.delta', delta: 'partial' },
                { type: 'response.incomplete', response: { incomplete_details: { reason: 'max_output_tokens' } } },
            ]);
            const { result } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));

            expect((result as { finishReason?: string }).finishReason).toBe('max_output_tokens');
        });

        test('ignores unparseable keep-alive frames', async () => {
            const cap = { url: '' };
            globalThis.fetch = mock(
                async () =>
                    new Response('data: \n\n' + 'data: {"type":"response.output_text.delta","delta":"ok"}\n\n', {
                        status: 200,
                        headers: { 'Content-Type': 'text/event-stream' },
                    }),
            ) as typeof fetch;
            void cap;

            const { events } = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));
            expect(events).toEqual([{ type: 'text', content: 'ok' }]);
        });
    });

    // ========================================================================

    describe('encrypted reasoning carry-over', () => {
        test('echoes the reasoning item ahead of the tool call it produced', async () => {
            // Turn 1: the model reasons, then calls a tool.
            mockSSE([
                {
                    type: 'response.output_item.done',
                    output_index: 0,
                    item: { id: 'rs_1', type: 'reasoning', encrypted_content: 'ENC_BLOB', summary: [] },
                },
                {
                    type: 'response.output_item.done',
                    output_index: 1,
                    item: { id: 'fc_1', type: 'function_call', call_id: 'call_7', name: 'ls', arguments: '{}' },
                },
                { type: 'response.completed', response: {} },
            ]);

            const client = createClient();
            await drain(client.chatStream([{ role: 'user', content: 'list files' }]));

            // Turn 2: history is rebuilt by the caller, as an agent loop does.
            const cap = mockSSE(TEXT_STREAM);
            await client.chat([
                { role: 'user', content: 'list files' },
                {
                    role: 'assistant',
                    content: '',
                    tool_calls: [{ id: 'call_7', type: 'function', function: { name: 'ls', arguments: '{}' } }],
                },
                { role: 'tool', tool_call_id: 'call_7', content: 'a.ts' },
            ]);

            expect(cap.body['input']).toEqual([
                { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'list files' }] },
                { type: 'reasoning', id: 'rs_1', encrypted_content: 'ENC_BLOB', summary: [] },
                { type: 'function_call', call_id: 'call_7', name: 'ls', arguments: '{}' },
                { type: 'function_call_output', call_id: 'call_7', output: 'a.ts' },
            ]);
        });

        test('resetReasoningCache drops the carried items', async () => {
            mockSSE([
                {
                    type: 'response.output_item.done',
                    output_index: 0,
                    item: { id: 'rs_1', type: 'reasoning', encrypted_content: 'ENC', summary: [] },
                },
                {
                    type: 'response.output_item.done',
                    output_index: 1,
                    item: { id: 'fc_1', type: 'function_call', call_id: 'c1', name: 'ls', arguments: '{}' },
                },
                { type: 'response.completed', response: {} },
            ]);
            const client = createClient();
            await drain(client.chatStream([{ role: 'user', content: 'go' }]));
            client.resetReasoningCache();

            const cap = mockSSE(TEXT_STREAM);
            await client.chat([
                {
                    role: 'assistant',
                    content: '',
                    tool_calls: [{ id: 'c1', type: 'function', function: { name: 'ls', arguments: '{}' } }],
                },
            ]);

            const input = cap.body['input'] as Array<Record<string, unknown>>;
            expect(input.some((i) => i['type'] === 'reasoning')).toBe(false);
        });
    });

    // ========================================================================

    describe('error classification', () => {
        test('quota exhaustion becomes a 429 that cools the provider down', async () => {
            mockSSE([
                {
                    type: 'response.failed',
                    response: { error: { code: 'usage_limit_reached', message: 'You have hit your weekly limit' } },
                },
            ]);

            const promise = drain(createClient().chatStream([{ role: 'user', content: 'hi' }]));
            await expect(promise).rejects.toThrow(LLMHttpError);

            const error = await promise.catch((e: unknown) => e);
            expect((error as LLMHttpError).status).toBe(429);
            // This is what makes failover hop to the next provider instead of
            // hammering a subscription that is out of quota.
            expect(classifyFailure(error)).toEqual({ retry: false, cooldown: true });
        });

        test('an expired token becomes a 401', async () => {
            mockSSE([{ type: 'error', error: { code: 'invalid_token', message: 'token expired' } }]);

            const error = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }])).catch(
                (e: unknown) => e,
            );
            expect((error as LLMHttpError).status).toBe(401);
        });

        test('other failures stay provider errors', async () => {
            mockSSE([{ type: 'response.failed', response: { error: { code: 'server_error', message: 'boom' } } }]);

            const error = await drain(createClient().chatStream([{ role: 'user', content: 'hi' }])).catch(
                (e: unknown) => e,
            );
            expect(error).toBeInstanceOf(LLMProviderError);
        });
    });

    // ========================================================================

    describe('capabilities', () => {
        test('embeddings are not available', async () => {
            await expect(createClient().embed('x')).rejects.toThrow(LLMProviderError);
        });

        test('reports the assumed default; the model name picks no window', async () => {
            for (const name of ['gpt-5.2-codex', 'gpt-5.1-codex-mini']) {
                const info = await createClient().getModelInfo(name);
                expect(info.contextLength).toBe(8192);
                expect(info.contextLengthSource).toBe('assumed');
                expect(info.capabilities).toBeUndefined();
            }
        });

        test('reports a declared contextLength and capabilities', async () => {
            const info = await createClient({ contextLength: 272_000, capabilities: ['tools', 'vision'] }).getModelInfo();
            expect(info).toMatchObject({
                model: 'gpt-5.2-codex',
                contextLength: 272_000,
                contextLengthSource: 'declared',
                capabilities: ['tools', 'vision'],
                capabilitiesSource: 'declared',
            });
        });

        test('declared values do not describe another model', async () => {
            const info = await createClient({ contextLength: 272_000 }).getModelInfo('gpt-5.1-codex-mini');
            expect(info.contextLengthSource).toBe('assumed');
        });

        test('lists no models', async () => {
            expect(await createClient().getModels()).toEqual([]);
        });
    });

    describe('model', () => {
        test('a missing model fails with a clear error before any request', async () => {
            const cap = mockSSE([]);
            const fetchMock = globalThis.fetch as unknown as ReturnType<typeof mock>;

            const error = await createClient({ model: '' })
                .chat([{ role: 'user', content: 'hi' }])
                .catch((e: unknown) => e);

            expect(error).toBeInstanceOf(LLMProviderError);
            expect((error as Error).message).toMatch(/No model configured/);
            expect(fetchMock).not.toHaveBeenCalled();
            expect(cap.url).toBe('');
        });

        test('the configured model is sent as given (no default substituted)', async () => {
            const cap = mockSSE([{ type: 'response.completed', response: { id: 'r1', output: [] } }]);

            await createClient({ model: 'model-id' }).chat([{ role: 'user', content: 'hi' }]);

            expect(cap.body['model']).toBe('model-id');
        });
    });
});

describe('hosted capabilities', () => {
    test('uses Responses auth and collects real image output without replaying function tools', async () => {
        const cap = mockSSE([
            {
                type: 'response.output_item.done',
                item: { id: 'img', type: 'image_generation_call', status: 'completed', result: 'image-fixture' },
            },
            {
                type: 'response.completed',
                response: {
                    status: 'completed',
                    output: [
                        {
                            id: 'img',
                            type: 'image_generation_call',
                            status: 'completed',
                            result: 'image-fixture',
                            size: '1254x1254',
                        },
                    ],
                },
            },
        ]);
        const result = await createClient({ model: 'gpt-5.6-luna:low' }).runHostedTool('A blue circle', {
            type: 'image_generation',
            quality: 'low',
            size: '1024x1024',
            output_format: 'png',
        });
        expect(cap.body['model']).toBe('gpt-5.6-luna');
        expect(cap.body['tool_choice']).toEqual({ type: 'image_generation' });
        expect(cap.body['store']).toBe(false);
        expect(cap.headers['chatgpt-account-id']).toBe('acct_abc');
        expect(result.images).toHaveLength(1);
        expect(result.images[0]?.base64).toBe('image-fixture');
    });

    test('returns sourced search text and rejects non-web citation URLs', async () => {
        const cap = mockSSE([
            {
                type: 'response.output_item.done',
                item: {
                    type: 'web_search_call',
                    status: 'completed',
                    action: { sources: [{ url: 'https://example.org', title: 'Example' }] },
                },
            },
            {
                type: 'response.output_item.done',
                item: {
                    type: 'message',
                    content: [
                        { type: 'output_text', text: 'A sourced answer', annotations: [{ url: 'javascript:evil()' }] },
                    ],
                },
            },
            { type: 'response.completed', response: { status: 'completed' } },
        ]);
        const result = await createClient().runHostedTool('Example', {
            type: 'web_search',
            filters: { allowed_domains: ['example.org'] },
        });
        expect(cap.body['include']).toEqual(['web_search_call.action.sources']);
        expect(result.text).toBe('A sourced answer');
        expect(result.sources).toEqual([{ url: 'https://example.org/', title: 'Example' }]);
    });

    test('text-only completion is not successful generation', async () => {
        mockSSE([
            {
                type: 'response.completed',
                response: { status: 'completed', output: [{ type: 'message', content: [{ text: 'Here is an SVG' }] }] },
            },
        ]);
        await expect(
            createClient().runHostedTool('Draw', {
                type: 'image_generation',
                quality: 'low',
                size: '1024x1024',
                output_format: 'png',
            }),
        ).rejects.toThrow('no completed image');
    });

    test('truncated streams and quota errors remain failures', async () => {
        mockSSE([{ type: 'response.output_item.done', item: { type: 'web_search_call', status: 'completed' } }]);
        await expect(createClient().runHostedTool('Search', { type: 'web_search' })).rejects.toThrow(
            'before completion',
        );
        mockSSE([{ type: 'response.failed', response: { error: { code: 'usage_limit_reached', message: 'quota' } } }]);
        await expect(createClient().runHostedTool('Search', { type: 'web_search' })).rejects.toBeInstanceOf(
            LLMHttpError,
        );
    });
});
