/**
 * Tests for Patch C2 — `pinNodeId` and `disableFailover` early-branch routing
 *
 * Verifies:
 *  - Un-pinned baseline parity (exact audit events, health transitions, failover, errors)
 *  - Pinned success across all 6 Router methods + AIModel (zero wire leakage)
 *  - Pinned fail-fast on missing, in-cooldown, endpoint-down, and concurrency-cap saturation
 *  - Strict health-accounting isolation for pinned calls (no recordFailure, no recordSuccess,
 *    no cooldown, no endpoint-down transition, no failover/retry audit events)
 *  - `disableFailover: true` single primary-tier candidate with zero peer/tier fallback
 *    and zero `failover` audit events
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
    public chatCalls = 0;
    public toolCalls = 0;
    public streamCalls = 0;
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
            url?: string;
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
            url: opts?.url ?? `http://mock-${id}`,
            apiType: 'openai' as never,
        });
        this.chatFn = opts?.chatFn ?? (async () => ({
            message: { role: 'assistant' as const, content: `Response from ${id}` },
            provider: id,
        }));
        this.chatWithToolsFn = opts?.chatWithToolsFn;
        this.streamFn = opts?.streamFn;
    }

    async chat(messages: LLMChatMessage[], options?: ChatOptions): Promise<LLMChatResponse> {
        this.chatCalls++;
        return this.chatFn(messages, options);
    }

    override async chatWithTools(
        messages: LLMChatMessage[],
        options?: ChatOptions & { maxIterations?: number },
    ): Promise<LLMChatResponse> {
        this.toolCalls++;
        if (this.chatWithToolsFn) {
            return this.chatWithToolsFn(messages, options);
        }
        return {
            message: { role: 'assistant' as const, content: `Tools from ${this.options.model}` },
            provider: this.options.model,
        };
    }

    async *chatStream(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        this.streamCalls++;
        if (this.streamFn) {
            return yield* this.streamFn(messages, options);
        }
        yield { type: 'text', content: `stream-${this.options.model}` };
        return {
            message: { role: 'assistant' as const, content: `stream-${this.options.model}` },
            provider: this.options.model,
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
        if (next.done) return { events, value: next.value };
        events.push(next.value);
    }
}

const MSG: LLMChatMessage[] = [{ role: 'user', content: 'hello' }];
const tick = (): Promise<void> => new Promise(resolve => setTimeout(resolve, 0));

beforeEach(() => resetEndpointHealth());

describe('Router un-pinned baseline parity', () => {
    it('keeps ordinary chat() and chatStream() audit events, cooldown transitions, failover, and errors identical', async () => {
        const auditor = new BufferedAuditor();
        const router = new Router({
            auditor,
            retriesPerProvider: 1,
            maxFailures: 2,
            cooldownMs: 10_000,
            coldProbeTimeoutMs: 0,
            retry: { baseMs: 0, capMs: 0 },
        });

        const primary = new MockClient('a', {
            chatFn: async () => { throw new LLMHttpError(503, 'upstream busy'); },
            streamFn: async function* () { throw new LLMHttpError(429, 'stream rate limited'); },
        });
        const backup = new MockClient('b');
        router.addProvider({ id: 'a', client: primary, priority: 0 });
        router.addProvider({ id: 'b', client: backup, priority: 1 });

        // 1) Ordinary chat(): retries once on 503, fails over to b, increments failure count (not cooled yet)
        const chatRes = await router.chat(MSG);
        expect(chatRes.routerNodeId).toBe('b');
        expect(primary.chatCalls).toBe(2);
        expect(backup.chatCalls).toBe(1);
        expect(router.getStatus().find(s => s.id === 'a')).toMatchObject({
            healthy: true,
            consecutiveFailures: 1,
            failures: 1,
        });
        expect(auditor.getEvents().filter(e => e.type === 'retry')).toHaveLength(1);
        expect(auditor.getEvents().filter(e => e.type === 'failover' && e.provider === 'a')).toHaveLength(1);

        // 2) Explicit disableFailover: false uses the exact same un-pinned path
        const streamRes = await drainStream(router.chatStream(MSG, { disableFailover: false }));
        expect(streamRes.value?.routerNodeId).toBe('b');
        expect(primary.streamCalls).toBe(1); // 429 is terminal -> no retry
        expect(backup.streamCalls).toBe(1);
        expect(router.getStatus().find(s => s.id === 'a')?.healthy).toBe(false);
        expect(auditor.getEvents().some(e => e.type === 'failover' && e.metadata?.['phase'] === 'pre-stream')).toBe(true);
    });

    it('keeps sessionKey disabled on the 3 structured paths while honoring pinNodeId and disableFailover', async () => {
        const UserSchema = z.object({ name: z.string() });
        const auditor = new BufferedAuditor();
        const router = new Router({ auditor, retriesPerProvider: 0, maxFailures: 10, coldProbeTimeoutMs: 0 });

        let failA = false;
        const a = new MockClient('a', {
            chatFn: async () => {
                if (failA) throw new LLMHttpError(500, 'pool-a boom');
                return { message: { role: 'assistant', content: '{"name":"A"}' }, provider: 'a' };
            },
            chatWithToolsFn: async () => ({
                message: { role: 'assistant', content: 'tools-A' },
                provider: 'a',
            }),
            streamFn: async function* () {
                if (failA) throw new LLMHttpError(500, 'pool-a stream boom');
                yield { type: 'text', content: '{"name":"A"}' };
                return { message: { role: 'assistant', content: '{"name":"A"}' }, provider: 'a' };
            },
        });
        const b = new MockClient('b', {
            chatFn: async () => ({ message: { role: 'assistant', content: '{"name":"B"}' }, provider: 'b' }),
            chatWithToolsFn: async () => ({
                message: { role: 'assistant', content: 'tools-B' },
                provider: 'b',
            }),
            streamFn: async function* () {
                yield { type: 'text', content: '{"name":"B"}' };
                return { message: { role: 'assistant', content: '{"name":"B"}' }, provider: 'b' };
            },
        });

        router.addProvider({ id: 'pool-a', client: a, priority: 0 });
        router.addProvider({ id: 'pool-b', client: b, priority: 0 });

        // Find a deterministic sessionKey whose affinity prefers pool-b over declaration-order pool-a
        let keyForB = '';
        for (let i = 0; i < 100; i++) {
            const candidate = `sess-parity-${i}`;
            const probe = await router.chat(MSG, { sessionKey: candidate });
            if (probe.routerNodeId === 'pool-b') {
                keyForB = candidate;
                break;
            }
        }
        expect(keyForB).not.toBe('');

        // Baseline: chat, chatWithTools, and chatStream DO honor sessionKey affinity -> pool-b
        expect((await router.chat(MSG, { sessionKey: keyForB })).routerNodeId).toBe('pool-b');
        expect((await router.chatWithTools(MSG, { sessionKey: keyForB })).routerNodeId).toBe('pool-b');
        expect((await drainStream(router.chatStream(MSG, { sessionKey: keyForB }))).value?.routerNodeId).toBe('pool-b');

        const bChatBefore = b.chatCalls;
        const bStreamBefore = b.streamCalls;
        const aChatBefore = a.chatCalls;
        const aStreamBefore = a.streamCalls;

        // 1) All 3 structured paths with sessionKey (and no pinNodeId/disableFailover) MUST NOT use
        //    session affinity — they route in default order (pool-a), matching 6bb43403b8!
        const rOut = await router.chat(MSG, {
            output: { schema: fromZod(UserSchema) },
            sessionKey: keyForB,
        });
        expect(rOut.routerNodeId).toBe('pool-a');
        expect(rOut.structured).toEqual({ name: 'A' });

        const rGen = await router.generateStructured(fromZod(UserSchema), MSG, { sessionKey: keyForB });
        expect(rGen).toEqual({ name: 'A' });

        const genStream = router.generateStructuredStream(fromZod(UserSchema), MSG, { sessionKey: keyForB });
        let streamFinal: { name: string } | undefined;
        while (true) {
            const step = await genStream.next();
            if (step.done) {
                streamFinal = step.value;
                break;
            }
        }
        expect(streamFinal).toEqual({ name: 'A' });

        expect(a.chatCalls).toBe(aChatBefore + 2);
        expect(a.streamCalls).toBe(aStreamBefore + 1);
        expect(b.chatCalls).toBe(bChatBefore);
        expect(b.streamCalls).toBe(bStreamBefore);

        // 2) pinNodeId DOES work on all 3 structured paths (even when sessionKey is also set)
        const rOutPin = await router.chat(MSG, {
            output: { schema: fromZod(UserSchema) },
            sessionKey: keyForB,
            pinNodeId: 'pool-b',
        });
        expect(rOutPin.routerNodeId).toBe('pool-b');
        expect(rOutPin.structured).toEqual({ name: 'B' });

        const rGenPin = await router.generateStructured(fromZod(UserSchema), MSG, {
            sessionKey: keyForB,
            pinNodeId: 'pool-b',
        });
        expect(rGenPin).toEqual({ name: 'B' });

        const genStreamPin = router.generateStructuredStream(fromZod(UserSchema), MSG, {
            sessionKey: keyForB,
            pinNodeId: 'pool-b',
        });
        let streamPinFinal: { name: string } | undefined;
        while (true) {
            const step = await genStreamPin.next();
            if (step.done) {
                streamPinFinal = step.value;
                break;
            }
        }
        expect(streamPinFinal).toEqual({ name: 'B' });

        expect(b.chatCalls).toBe(bChatBefore + 2);
        expect(b.streamCalls).toBe(bStreamBefore + 1);

        // 3) disableFailover DOES work on all 3 structured paths (and still omits sessionKey, so pool-a
        //    is chosen rather than session-affine pool-b, failing with zero peer fallback!)
        failA = true;
        auditor.clear();
        const bChatBeforeNoFail = b.chatCalls;
        const bStreamBeforeNoFail = b.streamCalls;

        await expect(
            router.chat(MSG, {
                output: { schema: fromZod(UserSchema) },
                sessionKey: keyForB,
                disableFailover: true,
            }),
        ).rejects.toThrow('pool-a boom');
        await expect(
            router.generateStructured(fromZod(UserSchema), MSG, {
                sessionKey: keyForB,
                disableFailover: true,
            }),
        ).rejects.toThrow('pool-a boom');
        const structStreamErr = await (async () => {
            const g = router.generateStructuredStream(fromZod(UserSchema), MSG, {
                sessionKey: keyForB,
                disableFailover: true,
            });
            while (true) {
                const s = await g.next();
                if (s.done) return null;
            }
        })().catch(e => e);
        expect(structStreamErr.message).toContain('pool-a stream boom');

        expect(b.chatCalls).toBe(bChatBeforeNoFail);
        expect(b.streamCalls).toBe(bStreamBeforeNoFail);
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
    });
});

describe('Router pinNodeId', () => {
    it('routes strictly to pinNodeId across all 6 Router methods with zero calls to other nodes', async () => {
        const UserSchema = z.object({ name: z.string() });
        const auditor = new BufferedAuditor();
        const router = new Router({ auditor, retriesPerProvider: 2, coldProbeTimeoutMs: 0 });

        const a = new MockClient('a', {
            chatFn: async () => ({ message: { role: 'assistant', content: '{"name":"A"}' }, provider: 'a' }),
            streamFn: async function* () {
                yield { type: 'text', content: '{"name":"A"}' };
                return { message: { role: 'assistant', content: '{"name":"A"}' }, provider: 'a' };
            },
        });
        const b = new MockClient('b', {
            chatFn: async () => ({ message: { role: 'assistant', content: '{"name":"B"}' }, provider: 'b' }),
            streamFn: async function* () {
                yield { type: 'text', content: '{"name":"B"}' };
                return { message: { role: 'assistant', content: '{"name":"B"}' }, provider: 'b' };
            },
        });
        const c = new MockClient('c', {
            chatFn: async () => ({ message: { role: 'assistant', content: '{"name":"C"}' }, provider: 'c' }),
            streamFn: async function* () {
                yield { type: 'text', content: '{"name":"C"}' };
                return { message: { role: 'assistant', content: '{"name":"C"}' }, provider: 'c' };
            },
        });

        router.addProvider({ id: 'pool-a', client: a, priority: 0 });
        router.addProvider({ id: 'pool-b', client: b, priority: 0 });
        router.addProvider({ id: 'tier1-c', client: c, priority: 1 });

        // Pin to pool sibling 'pool-b' and lower-tier 'tier1-c' across all 6 methods
        const rChat = await router.chat(MSG, { pinNodeId: 'pool-b' });
        expect(rChat.routerNodeId).toBe('pool-b');
        expect(rChat.provider).toBe('b');

        const rTools = await router.chatWithTools(MSG, { pinNodeId: 'tier1-c' });
        expect(rTools.routerNodeId).toBe('tier1-c');

        const rOutput = await router.chat(MSG, {
            output: { schema: fromZod(UserSchema) },
            pinNodeId: 'pool-b',
        });
        expect(rOutput.routerNodeId).toBe('pool-b');
        expect(rOutput.structured).toEqual({ name: 'B' });

        const rStream = await drainStream(router.chatStream(MSG, { pinNodeId: 'tier1-c' }));
        expect(rStream.value?.routerNodeId).toBe('tier1-c');

        const rStruct = await router.generateStructured(fromZod(UserSchema), MSG, { pinNodeId: 'pool-b' });
        expect(rStruct).toEqual({ name: 'B' });

        const structStreamGen = router.generateStructuredStream(fromZod(UserSchema), MSG, { pinNodeId: 'tier1-c' });
        let structFinal: { name: string } | undefined;
        while (true) {
            const step = await structStreamGen.next();
            if (step.done) {
                structFinal = step.value;
                break;
            }
        }
        expect(structFinal).toEqual({ name: 'C' });

        // Primary pool-a was NEVER touched by any of the 6 pinned calls!
        expect(a.chatCalls).toBe(0);
        expect(a.toolCalls).toBe(0);
        expect(a.streamCalls).toBe(0);
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
    });

    it('fails immediately with zero fallback and zero health mutations when pinNodeId is missing, in cooldown, or endpoint-down', async () => {
        const auditor = new BufferedAuditor();
        let probeCalls = 0;
        const router = new Router({
            auditor,
            retriesPerProvider: 2,
            maxFailures: 1,
            cooldownMs: 60_000,
            coldProbeTimeoutMs: 0,
            connectivityProbe: async () => {
                probeCalls++;
                return true;
            },
        });

        let failCooldownNode = true;
        const cooling = new MockClient('cooling', {
            chatFn: async () => {
                if (failCooldownNode) throw new LLMHttpError(429, 'rate limited');
                return { message: { role: 'assistant', content: 'ok' }, provider: 'cooling' };
            },
        });
        const down = new MockClient('down-node');
        const backup = new MockClient('backup');

        router.addProvider({ id: 'cooling', client: cooling, priority: 0 });
        router.addProvider({ id: 'backup', client: backup, priority: 1 });

        // Trigger cooldown on 'cooling' via a normal call (falls over to backup)
        await router.chat(MSG);
        failCooldownNode = false;
        const coolingBefore = router.getStatus().find(s => s.id === 'cooling')!;
        expect(coolingBefore.healthy).toBe(false);
        const backupCallsBefore = backup.chatCalls;
        const coolingCallsBefore = cooling.chatCalls;
        auditor.clear();

        // 1) Missing node ID (both unknown and empty string)
        await expect(router.chat(MSG, { pinNodeId: 'does-not-exist' })).rejects.toThrow(/not configured/i);
        await expect(router.chat(MSG, { pinNodeId: '' })).rejects.toThrow(/not configured/i);
        const missingStreamErr = await drainStream(router.chatStream(MSG, { pinNodeId: 'does-not-exist' })).catch(e => e);
        expect(missingStreamErr.message).toMatch(/not configured/i);
        expect(streamErrorPhase(missingStreamErr)).toEqual({ afterFirstEvent: false });

        // 2) Node in cooldown
        await expect(router.chat(MSG, { pinNodeId: 'cooling' })).rejects.toThrow(/cooldown/i);
        const coolStreamErr = await drainStream(router.chatStream(MSG, { pinNodeId: 'cooling' })).catch(e => e);
        expect(coolStreamErr.message).toMatch(/cooldown/i);
        expect(streamErrorPhase(coolStreamErr)).toEqual({ afterFirstEvent: false });
        expect(cooling.chatCalls).toBe(coolingCallsBefore);
        expect(cooling.streamCalls).toBe(0);
        expect(router.getStatus().find(s => s.id === 'cooling')).toMatchObject({
            healthy: false,
            consecutiveFailures: coolingBefore.consecutiveFailures,
            cooldownUntil: coolingBefore.cooldownUntil,
            failures: coolingBefore.failures,
        });

        // 3) Endpoint-down node (registered after getStatus(), with retryAfterMs: 0 —
        // pinned checks MUST NOT start a background recovery probe!)
        router.addProvider({
            id: 'down-node',
            client: down,
            priority: 0,
            availability: { status: 'down', checkedAt: '1970-01-01T00:00:00.000Z', retryAfterMs: 0 },
        });
        await expect(router.chat(MSG, { pinNodeId: 'down-node' })).rejects.toThrow(/marked down/i);
        const downStreamErr = await drainStream(router.chatStream(MSG, { pinNodeId: 'down-node' })).catch(e => e);
        expect(downStreamErr.message).toMatch(/marked down/i);
        expect(streamErrorPhase(downStreamErr)).toEqual({ afterFirstEvent: false });
        await tick();
        expect(down.chatCalls).toBe(0);
        expect(down.streamCalls).toBe(0);
        expect(probeCalls).toBe(0);

        // Zero fallback calls to backup, zero failover audit events
        expect(backup.chatCalls).toBe(backupCallsBefore);
        expect(backup.streamCalls).toBe(0);
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
    });

    it('isolates health accounting on pinned failures (500, 429, ECONNREFUSED, stream) so normal turns keep using the node', async () => {
        const auditor = new BufferedAuditor();
        const router = new Router({
            auditor,
            retriesPerProvider: 3,
            maxFailures: 1,
            cooldownMs: 60_000,
            coldProbeTimeoutMs: 0,
            retry: { baseMs: 0, capMs: 0 },
        });

        let mode: 'ok' | '500' | '429' | 'econnrefused' | 'stream-pre' | 'stream-mid' = '500';
        const sharedUrl = 'http://mock-isolated-node';
        const primary = new MockClient('a', {
            url: sharedUrl,
            chatFn: async () => {
                if (mode === '500') throw new LLMHttpError(500, 'pinned boom 500');
                if (mode === '429') throw new LLMHttpError(429, 'pinned rate limit');
                if (mode === 'econnrefused') {
                    throw Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNREFUSED' } });
                }
                return { message: { role: 'assistant', content: 'normal user ok' }, provider: 'a' };
            },
            streamFn: async function* () {
                if (mode === 'stream-pre') {
                    throw Object.assign(new TypeError('fetch failed'), { cause: { code: 'ECONNREFUSED' } });
                }
                if (mode === 'stream-mid') {
                    yield { type: 'text', content: 'partial' };
                    throw new LLMHttpError(500, 'mid-stream pinned boom');
                }
                yield { type: 'text', content: 'ok' };
                return { message: { role: 'assistant', content: 'ok' }, provider: 'a' };
            },
        });
        const backup = new MockClient('b');

        router.addProvider({ id: 'a', client: primary, priority: 0 });
        router.addProvider({ id: 'b', client: backup, priority: 1 });

        // 1) Pinned 500: 1 attempt only (zero retries!), zero fallback, zero cooldown/failure count
        mode = '500';
        await expect(router.chat(MSG, { pinNodeId: 'a' })).rejects.toThrow('HTTP 500');
        expect(primary.chatCalls).toBe(1);
        expect(backup.chatCalls).toBe(0);

        // 2) Pinned 429 (normally immediate cooldown!): STILL healthy and failure count === 0
        mode = '429';
        await expect(router.chat(MSG, { pinNodeId: 'a' })).rejects.toThrow('HTTP 429');
        expect(primary.chatCalls).toBe(2);

        // 3) Pinned ECONNREFUSED (normally marks shared endpoint down + cooldown!): STILL healthy & endpoint up
        mode = 'econnrefused';
        await expect(router.chat(MSG, { pinNodeId: 'a' })).rejects.toThrow('fetch failed');
        expect(primary.chatCalls).toBe(3);

        // 4) Pinned pre-stream ECONNREFUSED & mid-stream 500
        mode = 'stream-pre';
        const preErr = await drainStream(router.chatStream(MSG, { pinNodeId: 'a' })).catch(e => e);
        expect(preErr.message).toBe('fetch failed');
        expect(streamErrorPhase(preErr)).toEqual({ afterFirstEvent: false });
        expect(primary.streamCalls).toBe(1);

        mode = 'stream-mid';
        const midErr = await drainStream(router.chatStream(MSG, { pinNodeId: 'a' })).catch(e => e);
        expect(midErr.message).toContain('mid-stream pinned boom');
        expect(streamErrorPhase(midErr)).toEqual({ afterFirstEvent: true });
        expect(primary.streamCalls).toBe(2);

        // Verify ZERO health mutations on 'a', ZERO endpoint-down on a peer router, ZERO failover/retry events
        const aStatus = router.getStatus().find(s => s.id === 'a')!;
        expect(aStatus.healthy).toBe(true);
        expect(aStatus.endpointDown).toBe(false);
        expect(aStatus.consecutiveFailures).toBe(0);
        expect(aStatus.cooldownUntil).toBeUndefined();
        expect(aStatus.failures).toBe(0);
        expect(aStatus.inflight).toBe(0);

        const peerRouter = new Router({ coldProbeTimeoutMs: 0, retriesPerProvider: 0 });
        peerRouter.addProvider({ id: 'peer-a', client: new MockClient('peer-a', { url: sharedUrl }), priority: 0 });
        expect(peerRouter.getStatus()[0]?.endpointDown).toBe(false);

        expect(backup.chatCalls).toBe(0);
        expect(backup.streamCalls).toBe(0);
        expect(auditor.getEvents().filter(e => e.type === 'failover' || e.type === 'retry')).toHaveLength(0);

        // Immediately subsequent normal user turn MUST still route to 'a'!
        mode = 'ok';
        const userTurn = await router.chat(MSG);
        expect(userTurn.routerNodeId).toBe('a');
        expect(userTurn.message.content).toBe('normal user ok');
        expect(backup.chatCalls).toBe(0);
    });

    it('does not call recordSuccess or clear pre-existing consecutiveFailures on pinned calls', async () => {
        const router = new Router({
            retriesPerProvider: 0,
            maxFailures: 3,
            cooldownMs: 60_000,
            coldProbeTimeoutMs: 0,
        });

        let shouldFail = true;
        const a = new MockClient('a', {
            chatFn: async () => {
                if (shouldFail) throw new LLMHttpError(500, 'transient');
                return { message: { role: 'assistant', content: 'ok' }, provider: 'a' };
            },
        });
        const b = new MockClient('b');
        router.addProvider({ id: 'a', client: a, priority: 0 });
        router.addProvider({ id: 'b', client: b, priority: 1 });

        // Normal user turn fails on 'a' -> consecutiveFailures becomes 1 (still healthy since maxFailures is 3)
        await router.chat(MSG);
        expect(router.getStatus().find(s => s.id === 'a')).toMatchObject({
            healthy: true,
            consecutiveFailures: 1,
            failures: 1,
        });

        // Pinned success on 'a' MUST NOT reset consecutiveFailures back to 0
        shouldFail = false;
        const pinnedOk = await router.chat(MSG, { pinNodeId: 'a' });
        expect(pinnedOk.routerNodeId).toBe('a');
        expect(router.getStatus().find(s => s.id === 'a')).toMatchObject({
            healthy: true,
            consecutiveFailures: 1,
            failures: 1,
            inflight: 0,
        });

        // Pinned failure on 'a' MUST NOT increment consecutiveFailures to 2
        shouldFail = true;
        await expect(router.chat(MSG, { pinNodeId: 'a' })).rejects.toThrow('HTTP 500');
        expect(router.getStatus().find(s => s.id === 'a')).toMatchObject({
            healthy: true,
            consecutiveFailures: 1,
            failures: 1,
            inflight: 0,
        });
    });

    it('fails IMMEDIATELY (0ms wait) at concurrency cap without waiting spillAfterMs and leaves in-flight user turn intact', async () => {
        const auditor = new BufferedAuditor();
        const router = new Router({
            auditor,
            retriesPerProvider: 0,
            spillAfterMs: 500,
            saturationWaitMs: 5000,
            coldProbeTimeoutMs: 0,
        });

        let releaseUserChat!: () => void;
        let allowImmediate = false;
        const a = new MockClient('a', {
            chatFn: () => {
                if (allowImmediate) {
                    return Promise.resolve({ message: { role: 'assistant', content: 'pinned-after-free' }, provider: 'a' });
                }
                return new Promise<LLMChatResponse>(resolve => {
                    releaseUserChat = () => resolve({
                        message: { role: 'assistant', content: 'user-turn-complete' },
                        provider: 'a',
                    });
                });
            },
        });
        const b = new MockClient('b');

        router.addProvider({ id: 'a', client: a, priority: 0, maxConcurrent: 1 });
        router.addProvider({ id: 'b', client: b, priority: 1 });

        // Start in-flight user request occupying node 'a'
        const userTurn = router.chat(MSG);
        await tick();
        expect(router.getStatus().find(s => s.id === 'a')?.inflight).toBe(1);

        // Pinned chat must fail IMMEDIATELY (< 50ms, well below spillAfterMs: 500ms)
        const t0 = Date.now();
        await expect(router.chat(MSG, { pinNodeId: 'a' })).rejects.toThrow(/concurrency cap/i);
        const chatElapsed = Date.now() - t0;
        expect(chatElapsed).toBeLessThan(100);

        // Pinned chatStream must ALSO fail IMMEDIATELY (< 50ms)
        const t1 = Date.now();
        const streamErr = await drainStream(router.chatStream(MSG, { pinNodeId: 'a' })).catch(e => e);
        const streamElapsed = Date.now() - t1;
        expect(streamErr.message).toMatch(/concurrency cap/i);
        expect(streamErrorPhase(streamErr)).toEqual({ afterFirstEvent: false });
        expect(streamElapsed).toBeLessThan(100);

        // Zero fallback calls, zero queueWaits, zero spills, zero failover audit events
        expect(b.chatCalls).toBe(0);
        expect(b.streamCalls).toBe(0);
        expect(router.getPoolStatus().find(p => p.priority === 0)).toMatchObject({
            queueWaits: 0,
            spills: 0,
            inflight: 1,
        });
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);

        // In-flight user turn finishes completely unaffected
        releaseUserChat();
        const userRes = await userTurn;
        expect(userRes.routerNodeId).toBe('a');
        expect(userRes.message.content).toBe('user-turn-complete');
        expect(router.getStatus().find(s => s.id === 'a')?.inflight).toBe(0);

        // Once the slot is free, pinned call succeeds immediately and releases slot
        allowImmediate = true;
        const pinnedAfter = await router.chat(MSG, { pinNodeId: 'a' });
        expect(pinnedAfter.routerNodeId).toBe('a');
        expect(pinnedAfter.message.content).toBe('pinned-after-free');
        expect(router.getStatus().find(s => s.id === 'a')?.inflight).toBe(0);
    });

    it('closes underlying provider stream and releases concurrency slot on early consumer return', async () => {
        const router = new Router({ retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        let providerClosed = false;
        const a = new MockClient('a', {
            streamFn: async function* () {
                try {
                    yield { type: 'text', content: 'first' };
                    yield { type: 'text', content: 'second' };
                } finally {
                    providerClosed = true;
                }
            },
        });
        router.addProvider({ id: 'a', client: a, priority: 0, maxConcurrent: 1 });

        const gen = router.chatStream(MSG, { pinNodeId: 'a' });
        const step1 = await gen.next();
        expect(step1.done).toBe(false);
        expect(router.getStatus()[0]?.inflight).toBe(1);

        await gen.return(undefined);
        expect(providerClosed).toBe(true);
        expect(router.getStatus()[0]?.inflight).toBe(0);
        expect(router.getStatus()[0]?.consecutiveFailures).toBe(0);
    });
});

describe('Router disableFailover', () => {
    it('restricts to single primary-tier candidate with zero peer fallback, zero lower-tier fallback, and zero failover audit events', async () => {
        const UserSchema = z.object({ ok: z.boolean() });
        const auditor = new BufferedAuditor();
        const router = new Router({
            auditor,
            retriesPerProvider: 0,
            maxFailures: 10,
            coldProbeTimeoutMs: 0,
        });

        const primaryA = new MockClient('primary-a', {
            chatFn: async () => { throw new LLMHttpError(500, 'primary-a boom'); },
            chatWithToolsFn: async () => { throw new LLMHttpError(500, 'primary-a tools boom'); },
            streamFn: async function* () { throw new LLMHttpError(500, 'primary-a stream boom'); },
        });
        const peerB = new MockClient('peer-b');
        const tier1C = new MockClient('tier1-c');

        router.addProvider({ id: 'primary-a', client: primaryA, priority: 0 });
        router.addProvider({ id: 'peer-b', client: peerB, priority: 0 });
        router.addProvider({ id: 'tier1-c', client: tier1C, priority: 1 });

        await expect(router.chat(MSG, { disableFailover: true })).rejects.toThrow('primary-a boom');
        await expect(router.chatWithTools(MSG, { disableFailover: true })).rejects.toThrow('primary-a tools boom');
        await expect(
            router.chat(MSG, { output: { schema: fromZod(UserSchema) }, disableFailover: true }),
        ).rejects.toThrow('primary-a boom');
        await expect(
            router.generateStructured(fromZod(UserSchema), MSG, { disableFailover: true }),
        ).rejects.toThrow('primary-a boom');

        const streamErr = await drainStream(router.chatStream(MSG, { disableFailover: true })).catch(e => e);
        expect(streamErr.message).toContain('primary-a stream boom');
        expect(streamErrorPhase(streamErr)).toEqual({ afterFirstEvent: false });

        const structStreamErr = await (async () => {
            const gen = router.generateStructuredStream(fromZod(UserSchema), MSG, { disableFailover: true });
            while (true) {
                const step = await gen.next();
                if (step.done) return null;
            }
        })().catch(e => e);
        expect(structStreamErr.message).toContain('primary-a stream boom');

        // Zero calls to peer or lower tier, zero failover audit events
        expect(peerB.chatCalls).toBe(0);
        expect(peerB.toolCalls).toBe(0);
        expect(peerB.streamCalls).toBe(0);
        expect(tier1C.chatCalls).toBe(0);
        expect(tier1C.toolCalls).toBe(0);
        expect(tier1C.streamCalls).toBe(0);
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
    });

    it('fails immediately without lower-tier fallback or panic failover when primary tier is in cooldown, down, or saturated', async () => {
        const auditor = new BufferedAuditor();
        const router = new Router({
            auditor,
            retriesPerProvider: 0,
            maxFailures: 1,
            cooldownMs: 60_000,
            spillAfterMs: 500,
            saturationWaitMs: 5000,
            coldProbeTimeoutMs: 0,
        });

        let releasePrimary!: () => void;
        const primary = new MockClient('p', {
            chatFn: () => new Promise<LLMChatResponse>(resolve => {
                releasePrimary = () => resolve({ message: { role: 'assistant', content: 'ok' }, provider: 'p' });
            }),
        });
        const backup = new MockClient('b');

        router.addProvider({ id: 'p', client: primary, priority: 0, maxConcurrent: 1 });
        router.addProvider({ id: 'b', client: backup, priority: 1 });

        // Saturate primary tier
        const inflight = router.chat(MSG);
        await tick();

        const t0 = Date.now();
        await expect(router.chat(MSG, { disableFailover: true })).rejects.toThrow(/saturated/i);
        expect(Date.now() - t0).toBeLessThan(100);
        expect(backup.chatCalls).toBe(0);
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);

        releasePrimary();
        await inflight;

        // Now mark primary endpoint down and verify no fallback to backup
        const downRouter = new Router({ auditor, retriesPerProvider: 0, coldProbeTimeoutMs: 0 });
        const downPrimary = new MockClient('down-p');
        const downBackup = new MockClient('down-b');
        downRouter.addProvider({
            id: 'down-p',
            client: downPrimary,
            priority: 0,
            availability: { status: 'down', retryAfterMs: 60_000 },
        });
        downRouter.addProvider({ id: 'down-b', client: downBackup, priority: 1 });

        await expect(downRouter.chat(MSG, { disableFailover: true })).rejects.toThrow(/marked down/i);
        expect(downPrimary.chatCalls).toBe(0);
        expect(downBackup.chatCalls).toBe(0);
        expect(auditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
    });

    it('matches ordinary single-node execute() and executeStream() retry counts and failure/cooldown accounting', async () => {
        // Helper to build a pair: (1) 1-node ordinary router, (2) 2-node router called with disableFailover: true
        const makePair = (opts: {
            maxFailures: number;
            makePrimary: () => MockClient;
        }) => {
            const baseAuditor = new BufferedAuditor();
            const nfAuditor = new BufferedAuditor();
            let baseOnRetry = 0;
            let nfOnRetry = 0;

            const baseRouter = new Router({
                auditor: baseAuditor,
                retriesPerProvider: 2,
                maxFailures: opts.maxFailures,
                cooldownMs: 10_000,
                coldProbeTimeoutMs: 0,
                retry: { baseMs: 0, capMs: 0, onRetry: () => { baseOnRetry++; } },
            });
            const nfRouter = new Router({
                auditor: nfAuditor,
                retriesPerProvider: 2,
                maxFailures: opts.maxFailures,
                cooldownMs: 10_000,
                coldProbeTimeoutMs: 0,
                retry: { baseMs: 0, capMs: 0, onRetry: () => { nfOnRetry++; } },
            });

            const basePrimary = opts.makePrimary();
            const nfPrimary = opts.makePrimary();
            const nfBackup = new MockClient('backup');

            baseRouter.addProvider({ id: 'p', client: basePrimary, priority: 0 });
            nfRouter.addProvider({ id: 'p', client: nfPrimary, priority: 0 });
            nfRouter.addProvider({ id: 'b', client: nfBackup, priority: 1 });

            return {
                baseRouter,
                nfRouter,
                basePrimary,
                nfPrimary,
                nfBackup,
                baseAuditor,
                nfAuditor,
                getBaseOnRetry: () => baseOnRetry,
                getNfOnRetry: () => nfOnRetry,
            };
        };

        const snapshot = (r: Router) => {
            const s = r.getStatus().find(x => x.id === 'p')!;
            return {
                healthy: s.healthy,
                consecutiveFailures: s.consecutiveFailures,
                failures: s.failures,
                inCooldown: s.cooldownUntil !== undefined,
                inflight: s.inflight,
            };
        };

        // 1) Non-streaming retryable 503 x2 -> identical retries & cooldown on maxFailures === 2
        {
            const pair = makePair({
                maxFailures: 2,
                makePrimary: () => new MockClient('p', {
                    chatFn: async () => { throw new LLMHttpError(503, 'upstream busy'); },
                }),
            });

            await expect(pair.baseRouter.chat(MSG)).rejects.toThrow('HTTP 503');
            await expect(pair.nfRouter.chat(MSG, { disableFailover: true })).rejects.toThrow('HTTP 503');

            expect(pair.nfPrimary.chatCalls).toBe(pair.basePrimary.chatCalls);
            expect(pair.nfPrimary.chatCalls).toBe(3); // 1 initial + 2 retries
            expect(pair.getNfOnRetry()).toBe(pair.getBaseOnRetry());
            expect(pair.getNfOnRetry()).toBe(2);
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'retry').length).toBe(
                pair.baseAuditor.getEvents().filter(e => e.type === 'retry').length,
            );
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'error').length).toBe(
                pair.baseAuditor.getEvents().filter(e => e.type === 'error').length,
            );
            expect(snapshot(pair.nfRouter)).toEqual(snapshot(pair.baseRouter));
            expect(snapshot(pair.nfRouter)).toEqual({
                healthy: true,
                consecutiveFailures: 1,
                failures: 1,
                inCooldown: false,
                inflight: 0,
            });

            // Second failure trips maxFailures -> cooldown on both identically
            await expect(pair.baseRouter.chat(MSG)).rejects.toThrow('HTTP 503');
            await expect(pair.nfRouter.chat(MSG, { disableFailover: true })).rejects.toThrow('HTTP 503');

            expect(pair.nfPrimary.chatCalls).toBe(pair.basePrimary.chatCalls);
            expect(pair.nfPrimary.chatCalls).toBe(6);
            expect(pair.getNfOnRetry()).toBe(pair.getBaseOnRetry());
            expect(snapshot(pair.nfRouter)).toEqual(snapshot(pair.baseRouter));
            expect(snapshot(pair.nfRouter)).toEqual({
                healthy: false,
                consecutiveFailures: 2,
                failures: 2,
                inCooldown: true,
                inflight: 0,
            });
            expect(pair.nfBackup.chatCalls).toBe(0);
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
        }

        // 2) Non-streaming terminal 429 -> 0 retries and immediate cooldown on both
        {
            const pair = makePair({
                maxFailures: 5,
                makePrimary: () => new MockClient('p', {
                    chatFn: async () => { throw new LLMHttpError(429, 'rate limited'); },
                }),
            });

            await expect(pair.baseRouter.chat(MSG)).rejects.toThrow('HTTP 429');
            await expect(pair.nfRouter.chat(MSG, { disableFailover: true })).rejects.toThrow('HTTP 429');

            expect(pair.nfPrimary.chatCalls).toBe(pair.basePrimary.chatCalls);
            expect(pair.nfPrimary.chatCalls).toBe(1);
            expect(pair.getNfOnRetry()).toBe(0);
            expect(snapshot(pair.nfRouter)).toEqual(snapshot(pair.baseRouter));
            expect(snapshot(pair.nfRouter)).toEqual({
                healthy: false,
                consecutiveFailures: 1,
                failures: 1,
                inCooldown: true,
                inflight: 0,
            });
            expect(pair.nfBackup.chatCalls).toBe(0);
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
        }

        // 3) Streaming pre-stream 503 + mid-stream 500 -> identical retries, phase tagging, and cooldown
        {
            let streamMode: 'pre-503' | 'mid-500' = 'pre-503';
            const pair = makePair({
                maxFailures: 2,
                makePrimary: () => new MockClient('p', {
                    streamFn: async function* () {
                        if (streamMode === 'pre-503') {
                            throw new LLMHttpError(503, 'stream busy');
                        }
                        yield { type: 'text', content: 'chunk-1' };
                        throw new LLMHttpError(500, 'mid-stream drop');
                    },
                }),
            });

            const basePreErr = await drainStream(pair.baseRouter.chatStream(MSG)).catch(e => e);
            const nfPreErr = await drainStream(pair.nfRouter.chatStream(MSG, { disableFailover: true })).catch(e => e);
            expect(streamErrorPhase(nfPreErr)).toEqual(streamErrorPhase(basePreErr));
            expect(streamErrorPhase(nfPreErr)).toEqual({ afterFirstEvent: false });
            expect(pair.nfPrimary.streamCalls).toBe(pair.basePrimary.streamCalls);
            expect(pair.nfPrimary.streamCalls).toBe(3); // 1 initial + 2 retries
            expect(pair.getNfOnRetry()).toBe(pair.getBaseOnRetry());
            expect(pair.getNfOnRetry()).toBe(2);
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'retry').length).toBe(
                pair.baseAuditor.getEvents().filter(e => e.type === 'retry').length,
            );
            expect(snapshot(pair.nfRouter)).toEqual(snapshot(pair.baseRouter));
            expect(snapshot(pair.nfRouter)).toEqual({
                healthy: true,
                consecutiveFailures: 1,
                failures: 1,
                inCooldown: false,
                inflight: 0,
            });

            // Mid-stream error: 0 retries, phase === afterFirstEvent: true, increments failure -> cooldown at maxFailures === 2
            streamMode = 'mid-500';
            const baseMidErr = await drainStream(pair.baseRouter.chatStream(MSG)).catch(e => e);
            const nfMidErr = await drainStream(pair.nfRouter.chatStream(MSG, { disableFailover: true })).catch(e => e);
            expect(streamErrorPhase(nfMidErr)).toEqual(streamErrorPhase(baseMidErr));
            expect(streamErrorPhase(nfMidErr)).toEqual({ afterFirstEvent: true });
            expect(pair.nfPrimary.streamCalls).toBe(pair.basePrimary.streamCalls);
            expect(pair.nfPrimary.streamCalls).toBe(4);
            expect(pair.getNfOnRetry()).toBe(pair.getBaseOnRetry());
            expect(snapshot(pair.nfRouter)).toEqual(snapshot(pair.baseRouter));
            expect(snapshot(pair.nfRouter)).toEqual({
                healthy: false,
                consecutiveFailures: 2,
                failures: 2,
                inCooldown: true,
                inflight: 0,
            });
            expect(pair.nfBackup.streamCalls).toBe(0);
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
        }

        // 4) Streaming pre-stream terminal 429 -> 0 retries and immediate cooldown on both
        {
            const pair = makePair({
                maxFailures: 5,
                makePrimary: () => new MockClient('p', {
                    streamFn: async function* () { throw new LLMHttpError(429, 'stream rate limited'); },
                }),
            });

            const baseErr = await drainStream(pair.baseRouter.chatStream(MSG)).catch(e => e);
            const nfErr = await drainStream(pair.nfRouter.chatStream(MSG, { disableFailover: true })).catch(e => e);
            expect(streamErrorPhase(nfErr)).toEqual(streamErrorPhase(baseErr));
            expect(streamErrorPhase(nfErr)).toEqual({ afterFirstEvent: false });
            expect(pair.nfPrimary.streamCalls).toBe(pair.basePrimary.streamCalls);
            expect(pair.nfPrimary.streamCalls).toBe(1);
            expect(pair.getNfOnRetry()).toBe(0);
            expect(snapshot(pair.nfRouter)).toEqual(snapshot(pair.baseRouter));
            expect(snapshot(pair.nfRouter)).toEqual({
                healthy: false,
                consecutiveFailures: 1,
                failures: 1,
                inCooldown: true,
                inflight: 0,
            });
            expect(pair.nfBackup.streamCalls).toBe(0);
            expect(pair.nfAuditor.getEvents().filter(e => e.type === 'failover')).toHaveLength(0);
        }
    });
});

describe('AIModel pinNodeId & disableFailover wire isolation', () => {
    const originalFetch = globalThis.fetch;

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    it('routes to pinNodeId through AIModel and never leaks pinNodeId or disableFailover to provider wire payload', async () => {
        const seenRequests: Array<{ method: string; url: string; body: Record<string, unknown> }> = [];
        globalThis.fetch = mock(async (url: string | URL | Request, init?: RequestInit) => {
            const urlStr = typeof url === 'string' ? url : url instanceof URL ? url.toString() : url.url;
            const method = init?.method ?? 'GET';
            const body = init?.body ? (JSON.parse(String(init.body)) as Record<string, unknown>) : {};
            seenRequests.push({ method, url: urlStr, body });
            return new Response(
                JSON.stringify({
                    id: 'chatcmpl-pin',
                    object: 'chat.completion',
                    created: Date.now(),
                    model: 'test-model',
                    choices: [{
                        index: 0,
                        message: { role: 'assistant', content: 'from pinned openai-1' },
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

        const res = await model.chat(MSG, { pinNodeId: 'openai-1', disableFailover: true });
        expect(res.routerNodeId).toBe('openai-1');
        expect(seenRequests.every(r => r.url.includes('localhost:8080'))).toBe(true);
        const chatPosts = seenRequests.filter(r => r.url.includes('/chat/completions'));
        expect(chatPosts).toHaveLength(1);
        expect(chatPosts[0]!.body).not.toHaveProperty('pinNodeId');
        expect(chatPosts[0]!.body).not.toHaveProperty('disableFailover');
        expect(chatPosts[0]!.body).not.toHaveProperty('sessionKey');
    });
});
