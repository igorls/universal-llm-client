/**
 * Tests for Patch C1 — `LLMChatResponse.routerNodeId`
 *
 * Verifies that `Router` and `AIModel` surface the serving node id
 * (`ProviderEntry.id`) on chat, chatWithTools, chatWithStructuredOutput, and
 * chatStream responses while preserving response object identity, prototypes,
 * non-enumerable properties, and un-pinned routing/health semantics.
 */
import { describe, it, expect, beforeEach, afterEach, mock } from 'bun:test';
import { z } from 'zod';
import { Router } from '../router.js';
import { resetEndpointHealth } from '../endpoint-health.js';
import { BaseLLMClient } from '../client.js';
import { BufferedAuditor } from '../auditor.js';
import { LLMHttpError, streamErrorPhase } from '../errors.js';
import { AIModel } from '../ai-model.js';
import { fromZod } from '../zod-adapter.js';
import type {
    LLMChatMessage,
    LLMChatResponse,
    ChatOptions,
    DecodedEvent,
} from '../interfaces.js';

class MockClient extends BaseLLMClient {
    public chatFn: (messages: LLMChatMessage[], options?: ChatOptions) => Promise<LLMChatResponse>;
    public chatWithToolsFn?: (
        messages: LLMChatMessage[],
        options?: ChatOptions & { maxIterations?: number },
    ) => Promise<LLMChatResponse>;
    public streamFn?: (
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ) => AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>;

    constructor(
        id: string,
        opts?: {
            chatFn?: (messages: LLMChatMessage[], options?: ChatOptions) => Promise<LLMChatResponse>;
            chatWithToolsFn?: (
                messages: LLMChatMessage[],
                options?: ChatOptions & { maxIterations?: number },
            ) => Promise<LLMChatResponse>;
            streamFn?: (
                messages: LLMChatMessage[],
                options?: ChatOptions,
            ) => AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>;
        },
    ) {
        super({
            model: `mock-${id}`,
            url: `http://mock-${id}`,
            apiType: 'openai' as never,
        });
        this.chatFn = opts?.chatFn ?? (async () => ({
            message: { role: 'assistant' as const, content: `Response from ${id}` },
            provider: 'openai',
        }));
        this.chatWithToolsFn = opts?.chatWithToolsFn;
        this.streamFn = opts?.streamFn;
    }

    async chat(messages: LLMChatMessage[], options?: ChatOptions): Promise<LLMChatResponse> {
        return this.chatFn(messages, options);
    }

    override async chatWithTools(
        messages: LLMChatMessage[],
        options?: ChatOptions & { maxIterations?: number },
    ): Promise<LLMChatResponse> {
        if (this.chatWithToolsFn) {
            return this.chatWithToolsFn(messages, options);
        }
        return super.chatWithTools(messages, options);
    }

    async *chatStream(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        if (this.streamFn) {
            return yield* this.streamFn(messages, options);
        }
        yield { type: 'text', content: `stream-${this.options.model}` };
        return {
            message: { role: 'assistant' as const, content: `stream-${this.options.model}` },
            provider: 'openai',
        };
    }

    async getModels(): Promise<string[]> {
        return [this.options.model];
    }

    async embed(): Promise<number[]> {
        return [1, 2, 3];
    }
}

async function drainStream(
    gen: AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>,
): Promise<{ events: DecodedEvent[]; value: LLMChatResponse | void }> {
    const events: DecodedEvent[] = [];
    while (true) {
        const next = await gen.next();
        if (next.done) {
            return { events, value: next.value };
        }
        events.push(next.value);
    }
}

const MSG: LLMChatMessage[] = [{ role: 'user', content: 'hello' }];
const tick = (): Promise<void> => new Promise(resolve => setTimeout(resolve, 0));

beforeEach(() => resetEndpointHealth());

describe('Router routerNodeId surfacing', () => {
    it('sets routerNodeId on chat() across normal, pool, failover, and saturation-wait paths', async () => {
        // Normal primary
        const r1 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        r1.addProvider({ id: 'node-primary', client: new MockClient('p'), priority: 0 });
        r1.addProvider({ id: 'node-backup', client: new MockClient('b'), priority: 1 });
        const normal = await r1.chat(MSG);
        expect(normal.routerNodeId).toBe('node-primary');

        // Failover path
        const r2 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        r2.addProvider({
            id: 'node-primary',
            client: new MockClient('p', { chatFn: async () => { throw new Error('primary down'); } }),
            priority: 0,
        });
        r2.addProvider({ id: 'node-backup', client: new MockClient('b'), priority: 1 });
        const failedOver = await r2.chat(MSG);
        expect(failedOver.routerNodeId).toBe('node-backup');

        // Same-priority pool least-inflight
        const r3 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        let releaseFirst!: () => void;
        const firstGate = new Promise<void>(resolve => { releaseFirst = resolve; });
        r3.addProvider({
            id: 'pool-a',
            client: new MockClient('a', {
                chatFn: async () => {
                    await firstGate;
                    return { message: { role: 'assistant', content: 'from-a' }, provider: 'openai' };
                },
            }),
            priority: 0,
        });
        r3.addProvider({ id: 'pool-b', client: new MockClient('b'), priority: 0 });
        const firstPromise = r3.chat(MSG);
        await tick();
        const secondRes = await r3.chat(MSG);
        expect(secondRes.routerNodeId).toBe('pool-b');
        releaseFirst();
        expect((await firstPromise).routerNodeId).toBe('pool-a');

        // Saturation-wait path (dispatchTo)
        const r4 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0, spillAfterMs: 15, saturationWaitMs: 1000 });
        const releases: Array<() => void> = [];
        r4.addProvider({
            id: 'solo-cap',
            client: new MockClient('solo', {
                chatFn: () => new Promise<LLMChatResponse>(resolve => {
                    releases.push(() => resolve({
                        message: { role: 'assistant', content: 'queued' },
                        provider: 'openai',
                    }));
                }),
            }),
            priority: 0,
            maxConcurrent: 1,
        });
        const p1 = r4.chat(MSG);
        await tick();
        const p2 = r4.chat(MSG);
        await new Promise(resolve => setTimeout(resolve, 40));
        releases.shift()!();
        expect((await p1).routerNodeId).toBe('solo-cap');
        await tick();
        releases.shift()!();
        expect((await p2).routerNodeId).toBe('solo-cap');
    });

    it('sets routerNodeId on chatWithTools() across normal and failover paths', async () => {
        const router = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        let primaryFails = false;
        router.addProvider({
            id: 'tools-a',
            client: new MockClient('a', {
                chatWithToolsFn: async () => {
                    if (primaryFails) throw new Error('tools-a down');
                    return { message: { role: 'assistant', content: 'tool done a' }, provider: 'openai' };
                },
            }),
            priority: 0,
        });
        router.addProvider({
            id: 'tools-b',
            client: new MockClient('b', {
                chatWithToolsFn: async () => ({
                    message: { role: 'assistant', content: 'tool done b' },
                    provider: 'openai',
                }),
            }),
            priority: 1,
        });

        const first = await router.chatWithTools(MSG);
        expect(first.routerNodeId).toBe('tools-a');

        primaryFails = true;
        const second = await router.chatWithTools(MSG);
        expect(second.routerNodeId).toBe('tools-b');
    });

    it('sets routerNodeId on chatWithStructuredOutput() (schema, jsonSchema, failover, and tool-calls return)', async () => {
        const UserSchema = z.object({ name: z.string() });
        const router = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        let failPrimary = false;
        let returnToolCall = false;

        router.addProvider({
            id: 'struct-a',
            client: new MockClient('a', {
                chatFn: async () => {
                    if (failPrimary) throw new Error('struct-a failed');
                    if (returnToolCall) {
                        return {
                            message: {
                                role: 'assistant',
                                content: '',
                                tool_calls: [{ id: 'tc1', type: 'function', function: { name: 'lookup', arguments: '{}' } }],
                            },
                            provider: 'openai',
                        };
                    }
                    return { message: { role: 'assistant', content: '{"name":"Alice"}' }, provider: 'openai' };
                },
            }),
            priority: 0,
        });
        router.addProvider({
            id: 'struct-b',
            client: new MockClient('b', {
                chatFn: async () => ({
                    message: { role: 'assistant', content: '{"name":"Bob"}' },
                    provider: 'openai',
                }),
            }),
            priority: 1,
        });

        const withSchema = await router.chat(MSG, { output: { schema: fromZod(UserSchema) } });
        expect(withSchema.structured).toEqual({ name: 'Alice' });
        expect(withSchema.routerNodeId).toBe('struct-a');

        const withJsonSchema = await router.chat(MSG, {
            output: { jsonSchema: { type: 'object', properties: { name: { type: 'string' } } } },
        });
        expect(withJsonSchema.structured).toEqual({ name: 'Alice' });
        expect(withJsonSchema.routerNodeId).toBe('struct-a');

        returnToolCall = true;
        const withToolCall = await router.chat(MSG, { output: { schema: fromZod(UserSchema) } });
        expect(withToolCall.message.tool_calls).toHaveLength(1);
        expect(withToolCall.routerNodeId).toBe('struct-a');

        returnToolCall = false;
        failPrimary = true;
        const failedOver = await router.chat(MSG, { output: { schema: fromZod(UserSchema) } });
        expect(failedOver.structured).toEqual({ name: 'Bob' });
        expect(failedOver.routerNodeId).toBe('struct-b');
    });

    it('sets routerNodeId on chatStream() across normal, pool, failover, saturation-wait, and void returns', async () => {
        // Normal & failover
        const r1 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        let failPrimary = false;
        r1.addProvider({
            id: 'stream-a',
            client: new MockClient('a', {
                streamFn: async function* () {
                    if (failPrimary) throw new Error('pre-token failure');
                    yield { type: 'text', content: 'from-a' };
                    return { message: { role: 'assistant', content: 'from-a' }, provider: 'openai' };
                },
            }),
            priority: 0,
        });
        r1.addProvider({
            id: 'stream-b',
            client: new MockClient('b', {
                streamFn: async function* () {
                    yield { type: 'text', content: 'from-b' };
                    return { message: { role: 'assistant', content: 'from-b' }, provider: 'openai' };
                },
            }),
            priority: 1,
        });

        const normal = await drainStream(r1.chatStream(MSG));
        expect(normal.value?.routerNodeId).toBe('stream-a');

        failPrimary = true;
        const failedOver = await drainStream(r1.chatStream(MSG));
        expect(failedOver.value?.routerNodeId).toBe('stream-b');

        // Pool selection
        const r2 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        let releaseGate!: () => void;
        const gate = new Promise<void>(resolve => { releaseGate = resolve; });
        r2.addProvider({
            id: 'spool-a',
            client: new MockClient('a', {
                streamFn: async function* () {
                    yield { type: 'text', content: 'a' };
                    await gate;
                    return { message: { role: 'assistant', content: 'a' }, provider: 'openai' };
                },
            }),
            priority: 0,
        });
        r2.addProvider({
            id: 'spool-b',
            client: new MockClient('b', {
                streamFn: async function* () {
                    yield { type: 'text', content: 'b' };
                    return { message: { role: 'assistant', content: 'b' }, provider: 'openai' };
                },
            }),
            priority: 0,
        });
        const s1 = drainStream(r2.chatStream(MSG));
        await tick();
        const s2 = await drainStream(r2.chatStream(MSG));
        expect(s2.value?.routerNodeId).toBe('spool-b');
        releaseGate();
        expect((await s1).value?.routerNodeId).toBe('spool-a');

        // Saturation-wait path
        const r3 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0, spillAfterMs: 15, saturationWaitMs: 1000 });
        const streamGates: Array<() => void> = [];
        r3.addProvider({
            id: 'stream-cap',
            client: new MockClient('cap', {
                streamFn: async function* () {
                    await new Promise<void>(resolve => { streamGates.push(resolve); });
                    yield { type: 'text', content: 'ok' };
                    return { message: { role: 'assistant', content: 'ok' }, provider: 'openai' };
                },
            }),
            priority: 0,
            maxConcurrent: 1,
        });
        const g1 = drainStream(r3.chatStream(MSG));
        await tick();
        const g2 = drainStream(r3.chatStream(MSG));
        await new Promise(resolve => setTimeout(resolve, 40));
        streamGates.shift()!();
        expect((await g1).value?.routerNodeId).toBe('stream-cap');
        await tick();
        streamGates.shift()!();
        expect((await g2).value?.routerNodeId).toBe('stream-cap');

        // Void stream completion return
        const r4 = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        r4.addProvider({
            id: 'stream-void',
            client: new MockClient('v', {
                streamFn: async function* () {
                    yield { type: 'text', content: 'no-return' };
                },
            }),
            priority: 0,
        });
        const voidRes = await drainStream(r4.chatStream(MSG));
        expect(voidRes.value).toBeUndefined();
    });

    it('preserves original response object identity (===), prototype methods, non-enumerable properties, and symbols', async () => {
        const META_SYM = Symbol('meta');
        class CustomProviderResponse implements LLMChatResponse {
            message: LLMChatResponse['message'];
            provider?: string;
            routerNodeId?: string;
            [META_SYM]: string;

            constructor(content: string) {
                this.message = { role: 'assistant', content };
                this.provider = 'custom';
                this[META_SYM] = 'sym-value';
                Object.defineProperty(this, 'hiddenTrace', {
                    value: 'trace-123',
                    enumerable: false,
                    configurable: true,
                });
            }

            describe(): string {
                return `custom:${this.message.content}`;
            }
        }

        const chatOrig = new CustomProviderResponse('chat-body');
        const toolsOrig = new CustomProviderResponse('tools-body');
        const streamOrig = new CustomProviderResponse('stream-body');
        const structuredToolCallOrig = new CustomProviderResponse('');
        structuredToolCallOrig.message.tool_calls = [
            { id: 'tc1', type: 'function', function: { name: 'ping', arguments: '{}' } },
        ];

        let returnToolCall = false;
        const router = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        router.addProvider({
            id: 'identity-node',
            client: new MockClient('id', {
                chatFn: async () => (returnToolCall ? structuredToolCallOrig : chatOrig),
                chatWithToolsFn: async () => toolsOrig,
                streamFn: async function* () {
                    yield { type: 'text', content: 'stream-body' };
                    return streamOrig;
                },
            }),
            priority: 0,
        });

        const assertPreserved = (actual: LLMChatResponse | void, expected: CustomProviderResponse, content: string) => {
            expect(actual).toBe(expected);
            expect(actual?.routerNodeId).toBe('identity-node');
            expect(actual instanceof CustomProviderResponse).toBe(true);
            expect((actual as CustomProviderResponse).describe()).toBe(`custom:${content}`);
            expect((actual as unknown as Record<string, unknown>)['hiddenTrace']).toBe('trace-123');
            expect(Object.getOwnPropertyDescriptor(actual as object, 'hiddenTrace')?.enumerable).toBe(false);
            expect((actual as CustomProviderResponse)[META_SYM]).toBe('sym-value');
        };

        assertPreserved(await router.chat(MSG), chatOrig, 'chat-body');
        assertPreserved(await router.chatWithTools(MSG), toolsOrig, 'tools-body');
        assertPreserved((await drainStream(router.chatStream(MSG))).value, streamOrig, 'stream-body');

        returnToolCall = true;
        const structToolRes = await router.chat(MSG, {
            output: { jsonSchema: { type: 'object', properties: {} } },
        });
        assertPreserved(structToolRes, structuredToolCallOrig, '');

        // Frozen responses do not crash and still expose routerNodeId
        const frozenOrig = Object.freeze({
            message: { role: 'assistant' as const, content: 'frozen' },
            provider: 'frozen',
        });
        const frozenRouter = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        frozenRouter.addProvider({
            id: 'frozen-node',
            client: new MockClient('f', { chatFn: async () => frozenOrig }),
            priority: 0,
        });
        const frozenRes = await frozenRouter.chat(MSG);
        expect(frozenRes.routerNodeId).toBe('frozen-node');
        expect(frozenRes.message.content).toBe('frozen');
    });

    it('preserves un-pinned audit events, health transitions, and error behavior', async () => {
        const auditor = new BufferedAuditor();
        const router = new Router({ auditor, retriesPerProvider: 0, maxFailures: 2, cooldownMs: 5000, coldProbeTimeoutMs: 0 });
        router.addProvider({
            id: 'a',
            client: new MockClient('a', {
                chatFn: async () => { throw new LLMHttpError(429, 'rate limited'); },
                streamFn: async function* () {
                    yield { type: 'text', content: 'partial' };
                    throw new Error('mid-stream reset');
                },
            }),
            priority: 0,
        });
        router.addProvider({ id: 'b', client: new MockClient('b'), priority: 1 });

        const res = await router.chat(MSG);
        expect(res.routerNodeId).toBe('b');
        expect(router.getStatus().find(s => s.id === 'a')?.healthy).toBe(false);
        expect(auditor.getEvents().some(e => e.type === 'failover' && e.provider === 'a')).toBe(true);

        // Mid-stream error on single healthy node: no cooldown, tagged afterFirstEvent: true
        const streamRouter = new Router({ retriesPerProvider: 0, maxFailures: 5, cooldownMs: 5000, coldProbeTimeoutMs: 0 });
        streamRouter.addProvider({
            id: 'solo',
            client: new MockClient('solo', {
                streamFn: async function* () {
                    yield { type: 'text', content: 'half' };
                    throw new Error('socket closed');
                },
            }),
            priority: 0,
        });
        const streamErr = await drainStream(streamRouter.chatStream(MSG)).catch(e => e);
        expect(streamErr.message).toBe('socket closed');
        expect(streamErrorPhase(streamErr)).toEqual({ afterFirstEvent: true });
        expect(streamRouter.getStatus()[0]?.healthy).toBe(true);
    });
});

describe('AIModel routerNodeId surfacing', () => {
    const originalFetch = globalThis.fetch;

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    it('surfaces routerNodeId matching getProviderStatus().id on AIModel.chat() including failover', async () => {
        globalThis.fetch = mock(async (url: string | URL | Request) => {
            const urlStr = typeof url === 'string' ? url : url instanceof URL ? url.toString() : url.url;
            if (urlStr.includes('11434')) {
                return new Response('Server Error', { status: 500 });
            }
            return new Response(
                JSON.stringify({
                    id: 'chatcmpl-1',
                    object: 'chat.completion',
                    created: Date.now(),
                    model: 'test-model',
                    choices: [{
                        index: 0,
                        message: { role: 'assistant', content: 'from openai-1' },
                        finish_reason: 'stop',
                    }],
                }),
                { status: 200, headers: { 'Content-Type': 'application/json' } },
            );
        }) as typeof fetch;

        const model = new AIModel({
            model: 'test-model',
            retries: 0,
            providers: [
                { type: 'ollama', url: 'http://localhost:11434' },
                { type: 'openai', url: 'http://localhost:8080', apiKey: 'sk-test' },
            ],
        });

        const res = await model.chat(MSG);
        expect(res.routerNodeId).toBe('openai-1');
        expect(model.getProviderStatus().map(s => s.id)).toEqual(['ollama-0', 'openai-1']);
    });
});
