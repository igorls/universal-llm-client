/**
 * Universal LLM Client v3 — Router (Internal Failover Engine)
 *
 * Manages the ordered provider chain with:
 *  - Priority ordering
 *  - Per-provider retries with full-jitter backoff (honouring `Retry-After`)
 *  - Health tracking with failure thresholds
 *  - Cooldown periods for unhealthy providers
 *  - Audit integration for every retry/failover event
 *
 * Not exposed publicly — AIModel delegates to it.
 */

import { BaseLLMClient } from './client.js';
import type { Auditor } from './auditor.js';
import { NoopAuditor } from './auditor.js';
import { classifyFailure, isEndpointUnreachable, tagStreamError, type FailureDisposition } from './errors.js';
import { classifyTransient, retryDelay, sleep, type RetryPolicy } from './retry.js';
import {
    applyEndpointAvailability,
    defaultConnectivityProbe,
    isEndpointDown,
    markEndpointDown,
    markEndpointUp,
    peekEndpointDown,
    type ConnectivityProbe,
    type EndpointAvailability,
} from './endpoint-health.js';
import {
    DecisionContextLimitError,
    assertDecisionQuestions,
    type DecideOptions,
    type DecisionQuestions,
    type DecisionResult,
    type DecisionState,
} from './decision.js';
import type {
    LLMChatMessage,
    LLMChatResponse,
    ChatOptions,
    ModelMetadata,
    OutputOptions,
} from './interfaces.js';
import type { DecodedEvent } from './stream-decoder.js';
import type { EmbeddingInput, EmbeddingResult, EmbedOptions } from './embeddings.js';
import {
    parseStructured,
    StructuredOutputError,
    StreamingJsonParser,
    getJsonSchemaFromConfig,
    type SchemaConfig,
    type StructuredOutputResult,
} from './structured-output.js';

// ============================================================================
// Types
// ============================================================================

export interface ProviderEntry {
    /** Unique identifier for this provider entry */
    id: string;
    /** The underlying LLM client */
    client: BaseLLMClient;
    /**
     * Priority (lower = tried first, defaults to insertion order). Entries
     * sharing a priority form a POOL: the router load-balances across the pool
     * (least-inflight + session affinity) and only moves to the next priority
     * tier on failure or saturation.
     */
    priority: number;
    /** Override model name for this provider */
    modelOverride?: string;
    /**
     * External signal that this endpoint is unreachable (for example from a
     * control plane). Shared with every router in the process; see
     * `endpoint-health.ts`.
     */
    availability?: EndpointAvailability;
    /**
     * Max concurrent in-flight requests on this node (default: unlimited).
     * At the cap the node is skipped; when a whole pool is capped the request
     * waits up to `spillAfterMs` for a slot, then spills to the next tier.
     */
    maxConcurrent?: number;
}

interface ProviderHealth {
    healthy: boolean;
    consecutiveFailures: number;
    lastFailure?: number;
    cooldownUntil?: number;
    /** Wall-clock of the last successful dispatch — freshness gate for the cold-node preflight. */
    lastSuccessAt?: number;
}

/** Per-node runtime routing metrics (inflight + lifetime counters). */
interface ProviderMetrics {
    inflight: number;
    requests: number;
    failures: number;
    lastLatencyMs?: number;
    /** Exponential moving average (α = 0.2) of successful-call latency. */
    avgLatencyMs?: number;
}

/** Per-priority-tier counters (a tier = one pool). */
interface PoolMetrics {
    /** Requests that left this saturated pool for a lower tier. */
    spills: number;
    /** Requests that waited (bounded) for a slot in this pool. */
    queueWaits: number;
}

/** Per-request routing hints threaded from ChatOptions. */
export interface RouteOptions {
    /**
     * Affinity key: within a pool, prefer a stable node per key (rendezvous
     * hashing) so a conversation keeps hitting the same node's prompt cache.
     * Preference only — busy/unhealthy nodes fall through to the next-best.
     */
    sessionKey?: string;
    /**
     * The caller's abort signal. Once it fires, the failure is the caller's:
     * it is rethrown without trying another provider or counting against one.
     */
    signal?: AbortSignal;
    /**
     * Pin routing to one specific node (`ProviderEntry.id`). Fails fast with
     * zero retries, zero fallback, zero concurrency-cap waiting, and isolated
     * health accounting (never mutates cooldown, failure counts, or shared
     * endpoint-down state).
     */
    pinNodeId?: string;
    /**
     * Restrict dispatch to a single primary-tier candidate with zero peer
     * fallback, zero lower-tier fallback, and zero `failover` audit events.
     */
    disableFailover?: boolean;
}

/**
 * A tier that has healthy nodes, all of them at their concurrency cap.
 * Distinct from `null` ("this tier has no usable node at all") so the dispatch
 * loop can tell backpressure from failure.
 */
const SATURATED = Symbol('pool-saturated');

/**
 * Attach the serving router node id to a chat response in place so the original
 * response object identity, prototype methods, and non-enumerable properties
 * are preserved. Falls back to a shallow copy only if the object is non-extensible.
 */
function attachRouterNodeId<T extends LLMChatResponse | void>(response: T, nodeId: string): T {
    if (response && typeof response === 'object') {
        if (Object.isExtensible(response)) {
            (response as LLMChatResponse).routerNodeId = nodeId;
        } else {
            return { ...(response as LLMChatResponse), routerNodeId: nodeId } as T;
        }
    }
    return response;
}

export interface RouterConfig {
    /** Max retries per provider before failover (default: 2) */
    retriesPerProvider?: number;
    /**
     * Backoff between those retries, and an `onRetry` hook. A retry waits
     * the provider's `Retry-After` / `retryDelay` when it sent one (up to
     * `retryAfterCapMs`; a longer one fails over instead), otherwise
     * full-jitter exponential backoff (`baseMs` 500, `capMs` 10000 by
     * default). `{ baseMs: 0 }` restores immediate retries.
     */
    retry?: RetryPolicy;
    /** Max consecutive failures before marking unhealthy (default: 3) */
    maxFailures?: number;
    /** Cooldown period in ms for unhealthy providers (default: 30000) */
    cooldownMs?: number;
    /**
     * How long (ms) to wait for a slot when every node of a pool is at its
     * `maxConcurrent` cap before spilling to the next tier (default: 750).
     */
    spillAfterMs?: number;
    /**
     * Last-resort wait (ms) when EVERY tier is saturated and nothing has
     * actually failed (default: 30000; 0 disables).
     *
     * `spillAfterMs` assumes there is somewhere to spill TO. With a
     * single-tier pool — or when every tier is busy at once — the request ran
     * out of tiers and was rejected with `All providers failed`, which is
     * simply untrue: no provider failed, they were BUSY. That turned a
     * concurrency cap into a hard outage (a caller with `maxConcurrent: 6` and
     * no cloud fallback lost the 7th request after 750ms, even though a slot
     * usually frees in well under a second) and, worse, the message maps to
     * "no provider is configured" in host error copy — sending operators to
     * debug a healthy deployment.
     *
     * Saturation is BACKPRESSURE, not failure: the right answer is to wait for
     * a slot. Only if none frees inside this budget does the request fail, and
     * then with an honest saturation error. Failures are unaffected — this
     * path is entered only when no provider errored.
     */
    saturationWaitMs?: number;
    /**
     * Time-box for the cold-node liveness preflight (default: 2500; 0
     * disables). A node with no recent success gets a cheap `getModels()`
     * probe raced against this timer before the real request commits to it —
     * a powered-off host blackholes TCP SYNs, and the OS retry budget alone
     * stalls the first request ~21s+ before failover (observed 26.7s live).
     * Only a probe TIMEOUT marks the node dead: an error reply proves the
     * host is reachable and defers to the real dispatch.
     */
    coldProbeTimeoutMs?: number;
    /** Success-freshness window that skips the preflight (default: 60000). */
    coldProbeAfterMs?: number;
    /** Delay between background recovery probes of an unreachable endpoint (default: 30000). */
    endpointRecoveryAfterMs?: number;
    /** Timeout of one recovery probe (default: 2500). */
    endpointRecoveryProbeTimeoutMs?: number;
    /** Recovery probe: true when anything answers. Default: a HEAD request to the endpoint URL. */
    connectivityProbe?: ConnectivityProbe;
    /** Auditor for observability */
    auditor?: Auditor;
}

export interface ProviderStatus {
    id: string;
    healthy: boolean;
    active: boolean;
    consecutiveFailures: number;
    cooldownUntil?: number;
    model: string;
    /** Endpoint base URL of this node (for telemetry labeling). */
    url: string;
    /** Priority tier (pool) this node belongs to. */
    priority: number;
    /** Requests currently in flight on this node. */
    inflight: number;
    /** Concurrency cap (undefined = unlimited). */
    maxConcurrent?: number;
    /** Lifetime successful+failed dispatches to this node. */
    requests: number;
    /** Lifetime failed dispatches (retries exhausted / terminal). */
    failures: number;
    /** EMA of successful-call latency in ms. */
    avgLatencyMs?: number;
    /** Latency of the most recent successful call in ms. */
    lastLatencyMs?: number;
    /** The endpoint is known to be unreachable across the process (deferred, not removed). */
    endpointDown: boolean;
}

/** Pool-level view for telemetry (one entry per priority tier). */
export interface PoolStatus {
    priority: number;
    /** Node ids in this pool. */
    nodes: string[];
    /** Sum of inflight across the pool. */
    inflight: number;
    /** Requests that spilled OUT of this pool because it was saturated. */
    spills: number;
    /** Requests that queued (bounded wait) on this pool. */
    queueWaits: number;
}

// ============================================================================
// Router
// ============================================================================

export class Router {
    private providers: ProviderEntry[] = [];
    private health: Map<string, ProviderHealth> = new Map();
    private metrics: Map<string, ProviderMetrics> = new Map();
    private poolMetrics: Map<number, PoolMetrics> = new Map();
    /** Wake-ups for requests waiting on a `maxConcurrent` slot. */
    private slotWaiters: Array<() => void> = [];
    private auditor: Auditor;
    private config: Required<Omit<RouterConfig, 'auditor' | 'retry'>>;
    private retryPolicy: RetryPolicy;

    constructor(config: RouterConfig = {}) {
        this.auditor = config.auditor ?? new NoopAuditor();
        this.retryPolicy = config.retry ?? {};
        this.config = {
            retriesPerProvider: config.retriesPerProvider ?? 2,
            maxFailures: config.maxFailures ?? 3,
            cooldownMs: config.cooldownMs ?? 30000,
            spillAfterMs: config.spillAfterMs ?? 750,
            saturationWaitMs: config.saturationWaitMs ?? 30000,
            coldProbeTimeoutMs: config.coldProbeTimeoutMs ?? 2500,
            coldProbeAfterMs: config.coldProbeAfterMs ?? 60000,
            endpointRecoveryAfterMs: config.endpointRecoveryAfterMs ?? 30000,
            endpointRecoveryProbeTimeoutMs: config.endpointRecoveryProbeTimeoutMs ?? 2500,
            connectivityProbe: config.connectivityProbe ?? defaultConnectivityProbe,
        };
    }

    // ========================================================================
    // Provider Management
    // ========================================================================

    addProvider(entry: ProviderEntry): void {
        this.providers.push(entry);
        if (entry.availability) {
            applyEndpointAvailability(entry.client.url, entry.availability, this.config.endpointRecoveryAfterMs);
        }
        this.health.set(entry.id, {
            healthy: true,
            consecutiveFailures: 0,
        });
        this.metrics.set(entry.id, {
            inflight: 0,
            requests: 0,
            failures: 0,
        });
        // Re-sort by priority
        this.providers.sort((a, b) => a.priority - b.priority);
    }

    removeProvider(id: string): void {
        this.providers = this.providers.filter(p => p.id !== id);
        this.health.delete(id);
        this.metrics.delete(id);
    }

    setAuditor(auditor: Auditor): void {
        this.auditor = auditor;
    }

    /** All registered provider clients, in priority order. */
    getClients(): BaseLLMClient[] {
        return this.providers.map(p => p.client);
    }

    /** Read-only snapshot of every provider node. Never mutates health state or starts probes. */
    getStatus(): ProviderStatus[] {
        return this.providers.map(p => {
            const h = this.health.get(p.id);
            const m = this.metrics.get(p.id);
            return {
                id: p.id,
                healthy: this.peekAvailable(p.id),
                endpointDown: peekEndpointDown(p.client.url),
                active: true,
                consecutiveFailures: h?.consecutiveFailures ?? 0,
                cooldownUntil: h?.cooldownUntil,
                model: p.modelOverride ?? p.client.model,
                url: p.client.url,
                priority: p.priority,
                inflight: m?.inflight ?? 0,
                maxConcurrent: p.maxConcurrent,
                requests: m?.requests ?? 0,
                failures: m?.failures ?? 0,
                avgLatencyMs: m?.avgLatencyMs,
                lastLatencyMs: m?.lastLatencyMs,
            };
        });
    }

    /** Pool-level (priority-tier) telemetry: membership, load, spill counters. */
    getPoolStatus(): PoolStatus[] {
        const pools = new Map<number, PoolStatus>();
        for (const p of this.providers) {
            let pool = pools.get(p.priority);
            if (!pool) {
                const pm = this.poolMetrics.get(p.priority);
                pool = {
                    priority: p.priority,
                    nodes: [],
                    inflight: 0,
                    spills: pm?.spills ?? 0,
                    queueWaits: pm?.queueWaits ?? 0,
                };
                pools.set(p.priority, pool);
            }
            pool.nodes.push(p.id);
            pool.inflight += this.metrics.get(p.id)?.inflight ?? 0;
        }
        return [...pools.values()].sort((a, b) => a.priority - b.priority);
    }

    // ========================================================================
    // Execution with Failover
    // ========================================================================

    /**
     * Execute a function against providers with automatic failover.
     *
     * Selection is pool-aware: available providers are grouped by priority
     * tier; within a tier the request goes to the session-affine node (when
     * `route.sessionKey` is set) or the least-loaded one, skipping nodes at
     * their `maxConcurrent` cap. A fully-capped tier is waited on (bounded by
     * `spillAfterMs`) before the request spills to the next tier. Failure
     * semantics per node (retries, terminal-error classification, cooldown)
     * are unchanged from the classic ordered chain.
     */
    async execute<T>(
        fn: (client: BaseLLMClient, nodeId: string) => Promise<T>,
        context: string = 'execute',
        route?: RouteOptions,
    ): Promise<T> {
        if (route?.pinNodeId !== undefined) {
            return this.executePinned(route.pinNodeId, fn, context);
        }
        if (route?.disableFailover === true) {
            return this.executeWithoutFailover(fn, context, route);
        }

        if (!this.ensureAnyAvailable(context)) {
            throw new Error('No available LLM providers. All providers are unhealthy or in cooldown.');
        }

        let lastError: Error | undefined;
        let sawSaturation = false;
        const tried = new Set<string>();

        for (const priority of this.poolPriorities()) {
            while (true) {
                const provider = await this.pickFromPool(priority, route?.sessionKey, tried);
                if (provider === SATURATED) {
                    sawSaturation = true;
                    break; // busy, not broken — spill to the next tier
                }
                if (!provider) break; // pool exhausted — spill

                tried.add(provider.id);
                if (this.needsColdProbe(provider) && !(await this.coldNodeAlive(provider, context))) {
                    lastError = new Error(`cold-node liveness probe timed out: ${provider.id}`);
                    continue;
                }
                this.acquireSlot(provider.id);
                const started = Date.now();
                let disposition: FailureDisposition = { retry: true, cooldown: false };
                // Keep retry & failure-accounting loop in step with executeWithoutFailover().
                try {
                    for (let attempt = 0; attempt <= this.config.retriesPerProvider; attempt++) {
                        try {
                            const result = await fn(provider.client, provider.id);
                            this.recordSuccess(provider.id, Date.now() - started);
                            return result;
                        } catch (error) {
                            lastError = error instanceof Error ? error : new Error(String(error));
                            this.noteUnreachable(provider, lastError);
                            if (route?.signal?.aborted) throw lastError;
                            disposition = classifyFailure(lastError);
                            this.auditor.record({
                                timestamp: Date.now(),
                                type: 'error',
                                provider: provider.id,
                                model: provider.modelOverride ?? provider.client.model,
                                error: lastError.message,
                                metadata: { attempt, context, retryable: disposition.retry },
                            });
                            // Terminal for this node (quota/auth/down/timeout) — stop burning
                            // retries on it and move on.
                            if (!disposition.retry) break;
                            if (attempt >= this.config.retriesPerProvider) break;
                            // Back off before the next try. A provider that asked for a
                            // longer wait than we honour is failed over instead.
                            if (!(await this.waitBeforeRetry(provider, lastError, attempt, context, false, route?.signal))) break;
                        }
                    }
                } finally {
                    this.releaseSlot(provider.id);
                }

                // Retries exhausted (or skipped) for this provider — record with the
                // classified disposition (cooldown terminal/unavailable nodes now).
                // A blameless failure says nothing about the node's health.
                if (!disposition.blameless) this.recordFailure(provider.id, { cooldown: disposition.cooldown });

                // Try next node (same pool first, then the next tier — the loop
                // structure IS the failover order).
                const next = this.peekNextCandidate(tried);
                if (next) {
                    this.auditor.record({
                        timestamp: Date.now(),
                        type: 'failover',
                        provider: provider.id,
                        metadata: {
                            from: provider.id,
                            nextProvider: next.id,
                            context,
                            reason: lastError?.message,
                        },
                    });
                }
            }
        }

        // Ran out of tiers with nothing having FAILED — every candidate was
        // merely busy. Wait for a slot instead of rejecting a request the pool
        // can serve; only give up once the budget is spent, and then say so
        // honestly rather than blaming a provider that never failed.
        if (!lastError && sawSaturation && this.config.saturationWaitMs > 0) {
            const provider = await this.waitForSaturatedSlot(route?.sessionKey, context);
            if (provider) return await this.dispatchTo(provider, fn, context);
            throw new Error(
                `All providers saturated: every node is at its concurrency cap and no slot freed within ${this.config.saturationWaitMs}ms`,
            );
        }

        throw lastError ?? new Error('All providers failed');
    }

    /**
     * Last-resort wait for a concurrency slot ANYWHERE, in tier order.
     * Returns the node that freed up, or null when the budget expires.
     */
    private async waitForSaturatedSlot(
        sessionKey: string | undefined,
        context: string,
    ): Promise<ProviderEntry | null> {
        const deadline = Date.now() + this.config.saturationWaitMs;
        this.auditor.record({
            timestamp: Date.now(),
            type: 'failover',
            provider: 'pool:all',
            metadata: { phase: 'saturation-wait', reason: 'every tier saturated', context },
        });
        while (Date.now() < deadline) {
            for (const priority of this.poolPriorities()) {
                const candidates = this.poolCandidates(priority, sessionKey, new Set());
                const freed = candidates.find(p => this.hasCapacity(p));
                if (freed) return freed;
            }
            if (!(await this.waitForSlot(deadline - Date.now()))) break;
        }
        return null;
    }

    /**
     * Wait before retrying `provider` after its 0-based `attempt` failed with
     * `error`. Records a `retry` audit event and calls `retry.onRetry`.
     * Returns false when the provider asked for a longer wait than the policy
     * honours: the caller should fail over instead. Throws `error` when the
     * caller's signal aborts during the wait.
     */
    private async waitBeforeRetry(
        provider: ProviderEntry,
        error: Error,
        attempt: number,
        context: string,
        stream: boolean,
        signal?: AbortSignal,
    ): Promise<boolean> {
        const plan = retryDelay(error, attempt, this.retryPolicy);
        const model = provider.modelOverride ?? provider.client.model;
        const kind = classifyTransient(error).kind;
        if (!plan.retry) {
            this.auditor.record({
                timestamp: Date.now(),
                type: 'error',
                provider: provider.id,
                model,
                error: error.message,
                metadata: { context, phase: 'retry-after-exceeds-cap', retryAfterMs: plan.retryAfterMs },
            });
            return false;
        }
        this.auditor.record({
            timestamp: Date.now(),
            type: 'retry',
            provider: provider.id,
            model,
            error: error.message,
            metadata: {
                attempt: attempt + 1,
                context,
                delayMs: plan.delayMs,
                providerRequested: plan.providerRequested,
                kind,
                ...(stream ? { phase: 'pre-stream' } : {}),
            },
        });
        try {
            this.retryPolicy.onRetry?.({
                attempt: attempt + 1,
                delayMs: plan.delayMs,
                providerRequested: plan.providerRequested,
                kind,
                error,
                provider: provider.id,
                model,
                context,
                stream,
                beforeFirstEvent: stream,
            });
        } catch {
            // A throwing observer must not change the retry.
        }
        try {
            await sleep(plan.delayMs, signal);
        } catch {
            throw error;
        }
        return true;
    }

    /** Run `fn` on one node with this router's retry/cooldown accounting. */
    private async dispatchTo<T>(
        provider: ProviderEntry,
        fn: (client: BaseLLMClient, nodeId: string) => Promise<T>,
        context: string,
    ): Promise<T> {
        this.acquireSlot(provider.id);
        const started = Date.now();
        try {
            const result = await fn(provider.client, provider.id);
            this.recordSuccess(provider.id, Date.now() - started);
            return result;
        } catch (error) {
            const failure = error instanceof Error ? error : new Error(String(error));
            this.auditor.record({
                timestamp: Date.now(),
                type: 'error',
                provider: provider.id,
                model: provider.modelOverride ?? provider.client.model,
                error: failure.message,
                metadata: { context, phase: 'saturation-retry' },
            });
            this.noteUnreachable(provider, failure);
            this.recordFailure(provider.id, { cooldown: classifyFailure(failure).cooldown });
            throw failure;
        } finally {
            this.releaseSlot(provider.id);
        }
    }

    /**
     * Execute a streaming function with failover — bounded by the first token.
     *
     * Failover for streaming is only safe BEFORE the first event reaches the
     * consumer: a provider that fails on connect / immediately (e.g. a quota
     * error, an unreachable node) can be transparently swapped for the next one.
     * Once any token has been yielded, re-streaming from another provider would
     * DUPLICATE the visible output, so a failure past that boundary is surfaced
     * to the caller instead of silently retried.
     */
    async *executeStream(
        fn: (client: BaseLLMClient) => AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>,
        context: string = 'stream',
        route?: RouteOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        if (route?.pinNodeId !== undefined) {
            return yield* this.executeStreamPinned(route.pinNodeId, fn, context);
        }
        if (route?.disableFailover === true) {
            return yield* this.executeStreamWithoutFailover(fn, context, route);
        }

        if (!this.ensureAnyAvailable(context)) {
            throw new Error('No available LLM providers for streaming.');
        }

        let lastError: Error | undefined;
        let sawSaturation = false;
        const tried = new Set<string>();

        for (const priority of this.poolPriorities()) {
            while (true) {
                const provider = await this.pickFromPool(priority, route?.sessionKey, tried);
                if (provider === SATURATED) {
                    sawSaturation = true;
                    break; // busy, not broken — spill to the next tier
                }
                if (!provider) break; // pool exhausted — spill to next tier

                tried.add(provider.id);
                if (this.needsColdProbe(provider) && !(await this.coldNodeAlive(provider, context))) {
                    lastError = new Error(`cold-node liveness probe timed out: ${provider.id}`);
                    continue;
                }
                // Has this attempt emitted anything yet? Once it has, we are past the
                // first-token boundary and can no longer retry or fail over without
                // duplicating.
                let emitted = false;
                this.acquireSlot(provider.id);
                const started = Date.now();
                // Keep retry & failure-accounting loop in step with executeStreamWithoutFailover().
                try {
                    for (let attempt = 0; ; attempt++) {
                        try {
                            const stream = fn(provider.client);
                            let returnValue: LLMChatResponse | void;

                            while (true) {
                                const result = await stream.next();
                                if (result.done) {
                                    returnValue = result.value;
                                    break;
                                }
                                emitted = true;
                                yield result.value;
                            }

                            this.recordSuccess(provider.id, Date.now() - started);
                            return attachRouterNodeId(returnValue, provider.id);
                        } catch (error) {
                            lastError = error instanceof Error ? error : new Error(String(error));

                            if (emitted) {
                                // A node that already streamed events is alive — the
                                // connection dropped, the node did not. Cooling it would take
                                // the only node of a single-node chain out for cooldownMs over
                                // one blip. Past the first-token boundary, re-streaming here
                                // or elsewhere would double the output: surface the error,
                                // tagged so a caller that retries knows to drop what it showed.
                                this.recordFailure(provider.id, { cooldown: false });
                                this.auditor.record({
                                    timestamp: Date.now(),
                                    type: 'error',
                                    provider: provider.id,
                                    error: lastError.message,
                                    metadata: { context, phase: 'mid-stream', failedOver: false },
                                });
                                throw tagStreamError(lastError, true);
                            }

                            // Only a failure before the first event says anything about the endpoint.
                            this.noteUnreachable(provider, lastError);
                            // The caller cancelled: rethrow without retrying or failing over.
                            if (route?.signal?.aborted) throw tagStreamError(lastError, false);

                            const disposition = classifyFailure(lastError);
                            if (
                                disposition.retry
                                && attempt < this.config.retriesPerProvider
                                && (await this.waitBeforeRetry(provider, lastError, attempt, context, true, route?.signal))
                            ) {
                                continue; // same node, nothing emitted yet: safe to re-stream
                            }
                            this.recordFailure(provider.id, { cooldown: disposition.cooldown });
                            break;
                        }
                    }

                    // Nothing emitted yet — safe to fail over to the next provider.
                    this.auditor.record({
                        timestamp: Date.now(),
                        type: 'failover',
                        provider: provider.id,
                        error: lastError?.message,
                        metadata: { context, phase: 'pre-stream' },
                    });
                } finally {
                    // Slot is held for the FULL stream lifetime (also released when
                    // the consumer abandons the generator early — gen.return() runs
                    // finally blocks).
                    this.releaseSlot(provider.id);
                }
            }
        }

        // Nothing failed — every tier was merely busy. Same reasoning as
        // `execute`: wait for a slot rather than reject a servable request.
        // Safe to (re)dispatch here because no event has reached the consumer
        // yet, which is the same boundary streaming failover already respects.
        if (!lastError && sawSaturation && this.config.saturationWaitMs > 0) {
            const provider = await this.waitForSaturatedSlot(route?.sessionKey, context);
            if (provider) {
                this.acquireSlot(provider.id);
                const started = Date.now();
                let emitted = false;
                let finished = false;
                const stream = fn(provider.client);
                try {
                    while (true) {
                        const result = await stream.next();
                        if (result.done) {
                            finished = true;
                            this.recordSuccess(provider.id, Date.now() - started);
                            return attachRouterNodeId(result.value, provider.id);
                        }
                        emitted = true;
                        yield result.value;
                    }
                } catch (error) {
                    finished = true;
                    const failure = error instanceof Error ? error : new Error(String(error));
                    this.recordFailure(provider.id, { cooldown: !emitted && classifyFailure(failure).cooldown });
                    throw tagStreamError(failure, emitted);
                } finally {
                    // The consumer stopped early: close the provider stream, as `yield*` did.
                    if (!finished) await stream.return?.(undefined);
                    this.releaseSlot(provider.id);
                }
            }
            throw new Error(
                `All providers saturated: every node is at its concurrency cap and no slot freed within ${this.config.saturationWaitMs}ms`,
            );
        }

        throw tagStreamError(lastError ?? new Error('All providers failed for streaming'), false);
    }

    // ========================================================================
    // Isolated Pinned & No-Failover Dispatch (early branches)
    // ========================================================================

    private routeOptionsFromChat(options?: ChatOptions): RouteOptions | undefined {
        if (!options) return undefined;
        const hasPin = options.pinNodeId !== undefined;
        const disableFailover = options.disableFailover === true;
        if (options.sessionKey === undefined && !hasPin && !disableFailover) {
            return undefined;
        }
        return {
            ...(options.sessionKey !== undefined ? { sessionKey: options.sessionKey } : {}),
            ...(hasPin ? { pinNodeId: options.pinNodeId } : {}),
            ...(disableFailover ? { disableFailover: true } : {}),
            ...(disableFailover && options.signal !== undefined ? { signal: options.signal } : {}),
        };
    }

    /**
     * Route options for structured convenience paths (`chatWithStructuredOutput`,
     * `generateStructured`, `generateStructuredStream`). Intentionally omits
     * `sessionKey` so un-pinned structured calls preserve their exact pre-pinning
     * routing behavior even when `options.sessionKey` is set.
     */
    private structuredRouteOptionsFromChat(options?: ChatOptions): RouteOptions | undefined {
        if (!options) return undefined;
        const hasPin = options.pinNodeId !== undefined;
        const disableFailover = options.disableFailover === true;
        if (!hasPin && !disableFailover) {
            return undefined;
        }
        return {
            ...(hasPin ? { pinNodeId: options.pinNodeId } : {}),
            ...(disableFailover ? { disableFailover: true } : {}),
            ...(disableFailover && options.signal !== undefined ? { signal: options.signal } : {}),
        };
    }

    private resolvePinnedProvider(pinNodeId: string, stream: boolean): ProviderEntry {
        const wrap = (message: string): Error => {
            const err = new Error(message);
            return stream ? tagStreamError(err, false) : err;
        };

        const provider = this.providers.find(p => p.id === pinNodeId);
        if (!provider) {
            throw wrap(`Pinned provider node "${pinNodeId}" is not configured.`);
        }
        if (!this.peekAvailable(provider.id)) {
            throw wrap(`Pinned provider node "${pinNodeId}" is unavailable or in cooldown.`);
        }
        if (peekEndpointDown(provider.client.url)) {
            throw wrap(`Pinned provider node "${pinNodeId}" endpoint is currently marked down.`);
        }
        if (!this.hasCapacity(provider)) {
            throw wrap(
                `Pinned provider node "${pinNodeId}" is saturated at its concurrency cap (${this.inflight(provider.id)}/${provider.maxConcurrent}).`,
            );
        }
        return provider;
    }

    /**
     * Best-effort pinned dispatch: hits only `pinNodeId`, fails fast with zero
     * retries/fallback/queueing, and never mutates health, cooldown, or shared
     * endpoint-down state.
     */
    private async executePinned<T>(
        pinNodeId: string,
        fn: (client: BaseLLMClient, nodeId: string) => Promise<T>,
        context: string,
    ): Promise<T> {
        const provider = this.resolvePinnedProvider(pinNodeId, false);
        this.acquireSlot(provider.id);
        try {
            return await fn(provider.client, provider.id);
        } catch (error) {
            const failure = error instanceof Error ? error : new Error(String(error));
            this.auditor.record({
                timestamp: Date.now(),
                type: 'error',
                provider: provider.id,
                model: provider.modelOverride ?? provider.client.model,
                error: failure.message,
                metadata: { context, pinned: true, retryable: false },
            });
            throw failure;
        } finally {
            this.releaseSlot(provider.id);
        }
    }

    /**
     * Streaming counterpart of `executePinned`: same fail-fast and health-accounting
     * isolation guarantees, with clean stream close and slot release in `finally`.
     */
    private async *executeStreamPinned(
        pinNodeId: string,
        fn: (client: BaseLLMClient) => AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>,
        context: string,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        const provider = this.resolvePinnedProvider(pinNodeId, true);
        this.acquireSlot(provider.id);
        let emitted = false;
        let finished = false;
        let stream: AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> | undefined;
        try {
            stream = fn(provider.client);
            while (true) {
                const result = await stream.next();
                if (result.done) {
                    finished = true;
                    return attachRouterNodeId(result.value, provider.id);
                }
                emitted = true;
                yield result.value;
            }
        } catch (error) {
            finished = true;
            const failure = error instanceof Error ? error : new Error(String(error));
            this.auditor.record({
                timestamp: Date.now(),
                type: 'error',
                provider: provider.id,
                model: provider.modelOverride ?? provider.client.model,
                error: failure.message,
                metadata: {
                    context,
                    pinned: true,
                    phase: emitted ? 'mid-stream' : 'pre-stream',
                    failedOver: false,
                },
            });
            throw tagStreamError(failure, emitted);
        } finally {
            try {
                if (!finished && stream) await stream.return?.(undefined);
            } finally {
                this.releaseSlot(provider.id);
            }
        }
    }

    /** Select a single candidate from the primary tier with zero peer/tier fallback. */
    private selectPrimaryCandidate(
        sessionKey: string | undefined,
        stream: boolean,
    ): ProviderEntry {
        const wrap = (message: string): Error => {
            const err = new Error(message);
            return stream ? tagStreamError(err, false) : err;
        };

        const priorities = this.poolPriorities();
        if (priorities.length === 0) {
            throw wrap(
                stream
                    ? 'No available LLM providers for streaming.'
                    : 'No available LLM providers. All providers are unhealthy or in cooldown.',
            );
        }

        const primaryPriority = priorities[0]!;
        const healthy = this.providers.filter(
            p => p.priority === primaryPriority && this.isAvailable(p.id),
        );
        if (healthy.length === 0) {
            throw wrap('No available primary-tier LLM provider (failover is disabled).');
        }

        const reachable = healthy.filter(p => !this.endpointDown(p));
        if (reachable.length === 0) {
            throw wrap('Primary-tier LLM provider endpoint is currently marked down (failover is disabled).');
        }

        const ordered = sessionKey && reachable.length > 1
            ? [...reachable].sort(
                (a, b) => Router.affinityScore(sessionKey, b.id) - Router.affinityScore(sessionKey, a.id),
            )
            : [...reachable].sort((a, b) => this.inflight(a.id) - this.inflight(b.id));

        const candidate = ordered.find(p => this.hasCapacity(p));
        if (!candidate) {
            throw wrap('Primary-tier LLM providers are saturated at their concurrency cap (failover is disabled).');
        }
        return candidate;
    }

    /**
     * Single-candidate primary-tier dispatch with failover disabled.
     * Keep the retry & failure-accounting loop in step with `execute()`.
     */
    private async executeWithoutFailover<T>(
        fn: (client: BaseLLMClient, nodeId: string) => Promise<T>,
        context: string,
        route: RouteOptions,
    ): Promise<T> {
        const provider = this.selectPrimaryCandidate(route.sessionKey, false);
        if (this.needsColdProbe(provider) && !(await this.coldNodeAlive(provider, context))) {
            throw new Error(`cold-node liveness probe timed out: ${provider.id}`);
        }

        this.acquireSlot(provider.id);
        const started = Date.now();
        let lastError: Error | undefined;
        let disposition: FailureDisposition = { retry: true, cooldown: false };
        try {
            for (let attempt = 0; attempt <= this.config.retriesPerProvider; attempt++) {
                try {
                    const result = await fn(provider.client, provider.id);
                    this.recordSuccess(provider.id, Date.now() - started);
                    return result;
                } catch (error) {
                    lastError = error instanceof Error ? error : new Error(String(error));
                    this.noteUnreachable(provider, lastError);
                    if (route.signal?.aborted) throw lastError;
                    disposition = classifyFailure(lastError);
                    this.auditor.record({
                        timestamp: Date.now(),
                        type: 'error',
                        provider: provider.id,
                        model: provider.modelOverride ?? provider.client.model,
                        error: lastError.message,
                        metadata: { attempt, context, retryable: disposition.retry },
                    });
                    if (!disposition.retry) break;
                    if (attempt >= this.config.retriesPerProvider) break;
                    if (!(await this.waitBeforeRetry(provider, lastError, attempt, context, false, route.signal))) break;
                }
            }
        } finally {
            this.releaseSlot(provider.id);
        }

        if (!disposition.blameless) this.recordFailure(provider.id, { cooldown: disposition.cooldown });
        throw lastError ?? new Error('Primary provider failed');
    }

    /**
     * Streaming single-candidate primary-tier dispatch with failover disabled.
     * Keep the retry & failure-accounting loop in step with `executeStream()`.
     */
    private async *executeStreamWithoutFailover(
        fn: (client: BaseLLMClient) => AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown>,
        context: string,
        route: RouteOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        const provider = this.selectPrimaryCandidate(route.sessionKey, true);
        if (this.needsColdProbe(provider) && !(await this.coldNodeAlive(provider, context))) {
            throw tagStreamError(new Error(`cold-node liveness probe timed out: ${provider.id}`), false);
        }

        this.acquireSlot(provider.id);
        const started = Date.now();
        let emitted = false;
        let activeStream: AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> | undefined;
        let streamFinished = false;
        let lastError: Error | undefined;
        try {
            for (let attempt = 0; ; attempt++) {
                activeStream = undefined;
                streamFinished = false;
                try {
                    const stream = fn(provider.client);
                    activeStream = stream;
                    let returnValue: LLMChatResponse | void;

                    while (true) {
                        const result = await stream.next();
                        if (result.done) {
                            streamFinished = true;
                            returnValue = result.value;
                            break;
                        }
                        emitted = true;
                        yield result.value;
                    }

                    this.recordSuccess(provider.id, Date.now() - started);
                    return attachRouterNodeId(returnValue, provider.id);
                } catch (error) {
                    streamFinished = true;
                    lastError = error instanceof Error ? error : new Error(String(error));

                    if (emitted) {
                        this.recordFailure(provider.id, { cooldown: false });
                        this.auditor.record({
                            timestamp: Date.now(),
                            type: 'error',
                            provider: provider.id,
                            error: lastError.message,
                            metadata: { context, phase: 'mid-stream', failedOver: false },
                        });
                        throw tagStreamError(lastError, true);
                    }

                    this.noteUnreachable(provider, lastError);
                    if (route.signal?.aborted) throw tagStreamError(lastError, false);

                    const disposition = classifyFailure(lastError);
                    if (
                        disposition.retry
                        && attempt < this.config.retriesPerProvider
                        && (await this.waitBeforeRetry(provider, lastError, attempt, context, true, route.signal))
                    ) {
                        continue;
                    }
                    if (!disposition.blameless) {
                        this.recordFailure(provider.id, { cooldown: disposition.cooldown });
                    }
                    throw tagStreamError(lastError, false);
                }
            }
        } finally {
            try {
                if (!streamFinished && activeStream) await activeStream.return?.(undefined);
            } finally {
                this.releaseSlot(provider.id);
            }
        }
    }

    // ========================================================================
    // Convenience Methods
    // ========================================================================

    /**
     * @deprecated No longer needed — structured output and tools can now be used together.
     */
    private validateOutputAndTools(_options?: ChatOptions): void {
        // Structured output and tools are now allowed together.
    }

    /**
     * Extract schema from output options.
     * Returns a SchemaConfig or a bare jsonSchema object.
     */
    private getSchemaFromOutput<T>(output: OutputOptions<T>): { config: SchemaConfig<T>; name?: string; description?: string } | { jsonSchema: Record<string, unknown>; name?: string; description?: string } {
        if (output.schema) {
            return {
                config: output.schema,
                name: output.name,
                description: output.description,
            };
        }
        if (output.jsonSchema) {
            return {
                jsonSchema: output.jsonSchema as Record<string, unknown>,
                name: output.name,
                description: output.description,
            };
        }
        throw new Error('output must have either schema or jsonSchema');
    }

    async chat(messages: LLMChatMessage[], options?: ChatOptions): Promise<LLMChatResponse> {
        // Validate that output and tools are not used together (VAL-API-005)
        this.validateOutputAndTools(options);

        // If output parameter is provided, use structured output flow (VAL-API-004)
        if (options?.output) {
            // Type assertion: we know output is defined at this point
            return this.chatWithStructuredOutput(messages, options as ChatOptions & { output: OutputOptions });
        }

        return this.execute(
            async (client, nodeId) => attachRouterNodeId(await client.chat(messages, options), nodeId),
            'chat',
            this.routeOptionsFromChat(options),
        );
    }

    /**
     * Chat with structured output using the output parameter.
     * Validates response against the schema and returns structured property.
     */
    private async chatWithStructuredOutput<T>(
        messages: LLMChatMessage[],
        options: ChatOptions & { output: OutputOptions<T> },
    ): Promise<LLMChatResponse<T>> {
        const { output } = options;
        const schemaInfo = this.getSchemaFromOutput(output);
        const schemaName = schemaInfo.name ?? 'response';

        // Emit structured_request event
        this.auditor.record({
            timestamp: Date.now(),
            type: 'structured_request',
            provider: 'router',
            schemaName,
        });

        // Build ChatOptions with schema for the provider
        // Keep tools if provided — structured output and tools can work together
        const { output: _, ...restOptions } = options;
        const structuredOptions: ChatOptions = {
            ...restOptions,
            // Use jsonSchema for the provider
            jsonSchema: 'config' in schemaInfo
                ? getJsonSchemaFromConfig(schemaInfo.config)
                : schemaInfo.jsonSchema,
            schemaName: schemaInfo.name,
            schemaDescription: schemaInfo.description,
        };

        const start = Date.now();

        // Get response from provider
        const response = await this.execute(
            async (client, nodeId) => attachRouterNodeId(await client.chat(messages, structuredOptions), nodeId),
            'chatWithStructuredOutput',
            this.structuredRouteOptionsFromChat(options),
        );

        // If the response contains tool calls, skip validation and return as-is
        if (response.message.tool_calls && response.message.tool_calls.length > 0) {
            return response as LLMChatResponse<T>;
        }

        // Extract text content from response
        const content = typeof response.message.content === 'string'
            ? response.message.content
            : response.message.content
                .filter((part): part is { type: 'text'; text: string } => part.type === 'text')
                .map(part => part.text)
                .join('');

        // Get the SchemaConfig for validation
        const schemaConfig: SchemaConfig<T> | null = 'config' in schemaInfo ? schemaInfo.config : null;

        if (!schemaConfig || !schemaConfig.validate) {
            // No validator — return parsed JSON without validation
            try {
                const structured = JSON.parse(content) as T;
                // Emit structured_response event on success
                this.auditor.record({
                    timestamp: Date.now(),
                    type: 'structured_response',
                    provider: response.provider ?? 'router',
                    model: response.message.role,
                    duration: Date.now() - start,
                    schemaName,
                    usage: response.usage,
                });
                return {
                    ...response,
                    structured,
                };
            } catch (error) {
                // JSON parse failed
                const rawOutput = content;
                this.auditor.record({
                    timestamp: Date.now(),
                    type: 'structured_validation_error',
                    provider: response.provider ?? 'router',
                    schemaName,
                    error: error instanceof Error ? error.message : 'JSON parse failed',
                    rawOutput,
                });
                throw new StructuredOutputError(
                    `Failed to parse JSON: ${rawOutput}`,
                    { rawOutput: rawOutput, cause: error instanceof Error ? error : undefined },
                );
            }
        }

        // Parse and validate against SchemaConfig
        try {
            const validated = parseStructured(schemaConfig, content);
            // Emit structured_response event on success
            this.auditor.record({
                timestamp: Date.now(),
                type: 'structured_response',
                provider: response.provider ?? 'router',
                duration: Date.now() - start,
                schemaName,
                usage: response.usage,
            });
            return {
                ...response,
                structured: validated,
            };
        } catch (error) {
            // Emit structured_validation_error event
            const rawOutput = content;
            this.auditor.record({
                timestamp: Date.now(),
                type: 'structured_validation_error',
                provider: response.provider ?? 'router',
                schemaName,
                error: error instanceof Error ? error.message : 'Validation failed',
                rawOutput,
            });
            throw error;
        }
    }

    async chatWithTools(
        messages: LLMChatMessage[],
        options?: ChatOptions & { maxIterations?: number },
    ): Promise<LLMChatResponse> {
        return this.execute(
            async (client, nodeId) => attachRouterNodeId(await client.chatWithTools(messages, options), nodeId),
            'chatWithTools',
            this.routeOptionsFromChat(options),
        );
    }

    async *chatStream(
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): AsyncGenerator<DecodedEvent, LLMChatResponse | void, unknown> {
        // Structured output via output parameter is not supported on streaming
        // Use generateStructuredStream() instead
        if (options?.output) {
            throw new Error(
                'The "output" parameter is not supported with chatStream(). '
                + 'Use generateStructuredStream() for streaming structured output.',
            );
        }

        return yield* this.executeStream(
            client => client.chatStream(messages, options),
            'chatStream',
            this.routeOptionsFromChat(options),
        );
    }

    async embed(text: string): Promise<number[]> {
        return this.execute(
            client => client.embed(text),
            'embed',
        );
    }

    async embedArray(texts: string[]): Promise<number[][]> {
        return this.execute(
            client => client.embedArray(texts),
            'embedArray',
        );
    }

    /** Embed many inputs for a task, with failover. See `BaseLLMClient.embedMany`. */
    async embedMany(inputs: readonly (string | EmbeddingInput)[], options?: EmbedOptions): Promise<EmbeddingResult> {
        return this.execute(
            client => client.embedMany(inputs, options),
            'embedMany',
        );
    }

    /**
     * Decide with failover. A request one provider refuses as too large for
     * its context still goes to the others, which may have room. The caller
     * gets the context-limit error only when every provider that answered
     * refused for size; an outage among them is reported as the outage.
     */
    async decide<const Questions extends DecisionQuestions>(
        state: DecisionState,
        questions: Questions,
        options?: DecideOptions,
    ): Promise<DecisionResult<Questions>> {
        assertDecisionQuestions(questions);
        const failures: unknown[] = [];
        try {
            return await this.execute(
                async client => {
                    try {
                        return await client.decide(state, questions, options);
                    } catch (error) {
                        failures.push(error);
                        throw error;
                    }
                },
                'decide',
                { sessionKey: options?.sessionKey, signal: options?.signal },
            );
        } catch (error) {
            if (options?.signal?.aborted) throw error;
            const tooLarge = (failure: unknown) => failure instanceof DecisionContextLimitError;
            // A provider skipped without a call (cold probe, cooldown) was not asked.
            const outage = failures.findLast(failure => !tooLarge(failure))
                ?? (failures.includes(error) || tooLarge(error) ? undefined : error);
            throw outage ?? failures.find(tooLarge) ?? error;
        }
    }

    async getModels(): Promise<string[]> {
        // Aggregate models from all providers
        const allModels: string[] = [];
        for (const provider of this.providers) {
            try {
                const models = await provider.client.getModels();
                allModels.push(...models);
            } catch {
                // Skip unavailable providers
            }
        }
        return [...new Set(allModels)];
    }

    async getModelInfo(): Promise<ModelMetadata> {
        return this.execute(
            client => client.getModelInfo(),
            'getModelInfo',
        );
    }

    // ========================================================================
    // Structured Output Methods
    // ========================================================================

    /**
     * Generate structured output from the LLM with automatic failover.
     * Validates the response against the provided SchemaConfig.
     * Throws StructuredOutputError on validation failure.
     *
     * @template T The output type
     * @param config Schema configuration (JSON Schema + optional validator)
     * @param messages Chat messages to send
     * @param options Additional options (temperature, maxTokens, etc.)
     * @returns Validated structured output
     * @throws StructuredOutputError if validation fails
     */
    async generateStructured<T>(
        config: SchemaConfig<T>,
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): Promise<T> {
        // Get JSON Schema from config
        const jsonSchema = getJsonSchemaFromConfig(config);
        const schemaName = options?.schemaName ?? config.name ?? 'response';

        // Emit structured_request event
        this.auditor.record({
            timestamp: Date.now(),
            type: 'structured_request',
            provider: 'router',
            schemaName,
        });

        // Build ChatOptions with schema
        const structuredOptions: ChatOptions = {
            ...options,
            jsonSchema,
        };

        const start = Date.now();

        // Execute with failover
        const response = await this.execute(
            client => client.chat(messages, structuredOptions),
            'generateStructured',
            this.structuredRouteOptionsFromChat(options),
        );

        // Parse and validate the response
        const content = typeof response.message.content === 'string'
            ? response.message.content
            : response.message.content
                .filter((part): part is { type: 'text'; text: string } => part.type === 'text')
                .map(part => part.text)
                .join('');

        try {
            const result = parseStructured(config, content);
            // Emit structured_response event on success
            this.auditor.record({
                timestamp: Date.now(),
                type: 'structured_response',
                provider: response.provider ?? 'router',
                duration: Date.now() - start,
                schemaName,
                usage: response.usage,
            });
            return result;
        } catch (error) {
            // Emit structured_validation_error event
            this.auditor.record({
                timestamp: Date.now(),
                type: 'structured_validation_error',
                provider: response.provider ?? 'router',
                schemaName,
                error: error instanceof Error ? error.message : 'Validation failed',
                rawOutput: content,
            });
            throw error;
        }
    }

    /**
     * Try to generate structured output, returning a result object instead of throwing.
     *
     * @template T The output type
     * @param config Schema configuration (JSON Schema + optional validator)
     * @param messages Chat messages to send
     * @param options Additional options (temperature, maxTokens, etc.)
     * @returns StructuredOutputResult<T>
     */
    async tryParseStructured<T>(
        config: SchemaConfig<T>,
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): Promise<StructuredOutputResult<T>> {
        try {
            const value = await this.generateStructured(config, messages, options);
            return { ok: true, value };
        } catch (error) {
            // If error is already a StructuredOutputError, use it directly
            if (error instanceof Error && 'rawOutput' in error) {
                return {
                    ok: false,
                    error: error as unknown as import('./structured-output.js').StructuredOutputError,
                    rawOutput: (error as unknown as { rawOutput: string }).rawOutput,
                };
            }

            // Unexpected error - re-throw
            throw error;
        }
    }

    /**
     * Stream structured output with partial validated objects.
     *
     * @template T The output type
     * @param config Schema configuration (JSON Schema + optional validator)
     * @param messages Chat messages to send
     * @param options Additional options (temperature, maxTokens, etc.)
     * @yields Partial validated objects as the JSON stream progresses
     * @returns Complete validated object on stream completion
     * @throws StructuredOutputError if final validation fails
     */
    async *generateStructuredStream<T>(
        config: SchemaConfig<T>,
        messages: LLMChatMessage[],
        options?: ChatOptions,
    ): AsyncGenerator<T, T, unknown> {
        // Get JSON Schema from config
        const jsonSchema = getJsonSchemaFromConfig(config);
        const schemaName = options?.schemaName ?? config.name ?? 'response';

        // Emit structured_request event
        this.auditor.record({
            timestamp: Date.now(),
            type: 'structured_request',
            provider: 'router',
            schemaName,
        });

        // Build ChatOptions with schema
        const structuredOptions: ChatOptions = {
            ...options,
            jsonSchema,
        };

        const start = Date.now();

        // Stream with failover
        const stream = this.executeStream(
            client => client.chatStream(messages, structuredOptions),
            'generateStructuredStream',
            this.structuredRouteOptionsFromChat(options),
        );

        // Accumulate text and yield partial validated objects
        const parser = new StreamingJsonParser<T>(config);
        let fullContent = '';
        let lastYielded: T | undefined;

        try {
            for await (const event of stream) {
                // Only process text events
                if (event.type !== 'text') continue;

                fullContent += event.content;

                // Try to parse partial JSON
                const result = parser.feed(event.content);

                // Yield if we got a valid partial and it's different from last
                if (result.partial !== undefined) {
                    // Only yield if different from last (avoid duplicate yields)
                    if (lastYielded === undefined || JSON.stringify(result.partial) !== JSON.stringify(lastYielded)) {
                        lastYielded = result.partial;
                        yield result.partial;
                    }
                }
            }

            // Parse and validate the complete content
            const complete = parseStructured(config, fullContent);

            // Emit structured_response event on success
            this.auditor.record({
                timestamp: Date.now(),
                type: 'structured_response',
                provider: 'router',
                schemaName,
                duration: Date.now() - start,
            });

            // Return the complete validated object
            return complete;
        } catch (error) {
            // Emit structured_validation_error event
            this.auditor.record({
                timestamp: Date.now(),
                type: 'structured_validation_error',
                provider: 'router',
                schemaName,
                error: error instanceof Error ? error.message : 'Validation failed',
                rawOutput: fullContent,
            });
            throw error;
        }
    }

    // ========================================================================
    // Tool Registration (broadcast to all providers)
    // ========================================================================

    registerTool(
        name: string,
        description: string,
        parameters: import('./interfaces.js').LLMFunction['parameters'],
        handler: import('./interfaces.js').ToolHandler,
    ): void {
        for (const provider of this.providers) {
            provider.client.registerTool(name, description, parameters, handler);
        }
    }

    registerTools(
        tools: Array<{
            name: string;
            description: string;
            parameters: import('./interfaces.js').LLMFunction['parameters'];
            handler: import('./interfaces.js').ToolHandler;
        }>,
    ): void {
        for (const provider of this.providers) {
            provider.client.registerTools(tools);
        }
    }

    // ========================================================================
    // Health Management
    // ========================================================================

    /** Read-only availability check — never clears expired cooldowns or mutates health state. */
    private peekAvailable(id: string): boolean {
        const h = this.health.get(id);
        if (!h) return false;
        if (h.healthy) return true;
        return h.cooldownUntil !== undefined && Date.now() >= h.cooldownUntil;
    }

    private isAvailable(id: string): boolean {
        const h = this.health.get(id);
        if (!h) return false;
        if (h.healthy) return true;
        // Check if cooldown has expired
        if (h.cooldownUntil && Date.now() >= h.cooldownUntil) {
            // Reset for re-testing
            h.healthy = true;
            h.consecutiveFailures = 0;
            h.cooldownUntil = undefined;
            return true;
        }
        return false;
    }

    /** Whether the node's endpoint is known unreachable; may start a background recovery probe. */
    private endpointDown(provider: ProviderEntry): boolean {
        return isEndpointDown(provider.client.url, {
            probe: this.config.connectivityProbe,
            timeoutMs: this.config.endpointRecoveryProbeTimeoutMs,
            retryAfterMs: this.config.endpointRecoveryAfterMs,
        });
    }

    /** An untried, healthy node whose endpoint is not known to be down, in any tier. */
    private hasReachableAlternative(tried: Set<string>): boolean {
        return this.providers.some(p => !tried.has(p.id) && this.isAvailable(p.id) && !this.endpointDown(p));
    }

    /** Share an unreachable endpoint with every router; timeouts and HTTP errors stay local. */
    private noteUnreachable(provider: ProviderEntry, error: unknown): void {
        if (isEndpointUnreachable(error)) markEndpointDown(provider.client.url, this.config.endpointRecoveryAfterMs);
    }

    private getAvailableProviders(): ProviderEntry[] {
        return this.providers.filter(p => this.isAvailable(p.id));
    }

    /**
     * Panic routing. Cooldown exists to skip a broken node in favor of a healthy
     * one; when EVERY node is cooling there is no healthy one to prefer, and
     * rejecting outright turns a single blip on a single-node chain into an
     * outage for the whole cooldown. Re-admit the node whose cooldown ends
     * soonest instead. Returns false only when no providers are configured.
     */
    private ensureAnyAvailable(context: string): boolean {
        if (this.getAvailableProviders().length > 0) return true;
        let soonest: { id: string; until: number } | undefined;
        for (const p of this.providers) {
            const until = this.health.get(p.id)?.cooldownUntil ?? 0;
            if (!soonest || until < soonest.until) soonest = { id: p.id, until };
        }
        if (!soonest) return false;
        const h = this.health.get(soonest.id)!;
        h.healthy = true;
        h.consecutiveFailures = 0;
        h.cooldownUntil = undefined;
        this.auditor.record({
            timestamp: Date.now(),
            type: 'failover',
            provider: soonest.id,
            metadata: { context, phase: 'panic', cooldownRemainingMs: Math.max(0, soonest.until - Date.now()) },
        });
        return true;
    }

    // ========================================================================
    // Pool Selection (priority tiers, load, affinity, bounded queue)
    // ========================================================================

    /** Distinct priority values in ascending order — the tier iteration order. */
    private poolPriorities(): number[] {
        return [...new Set(this.providers.map(p => p.priority))].sort((a, b) => a - b);
    }

    private inflight(id: string): number {
        return this.metrics.get(id)?.inflight ?? 0;
    }

    private hasCapacity(p: ProviderEntry): boolean {
        return this.inflight(p.id) < (p.maxConcurrent ?? Infinity);
    }

    /**
     * FNV-1a 32-bit — rendezvous-hash score for (sessionKey, node). Stable per
     * pair, so each key gets a consistent node ranking that only shifts for
     * keys whose top node actually changed when membership changes.
     */
    private static affinityScore(sessionKey: string, nodeId: string): number {
        let h = 0x811c9dc5;
        const s = `${sessionKey} ${nodeId}`;
        for (let i = 0; i < s.length; i++) {
            h ^= s.charCodeAt(i);
            h = Math.imul(h, 0x01000193);
        }
        return h >>> 0;
    }

    /**
     * Nodes of one tier that are healthy and not yet tried, in dispatch-preference
     * order: session-affine ranking when a key is given, else least-inflight
     * (ties broken by declaration order, already priority-sorted).
     */
    private poolCandidates(priority: number, sessionKey: string | undefined, tried: Set<string>): ProviderEntry[] {
        const healthy = this.providers.filter(
            p => p.priority === priority && !tried.has(p.id) && this.isAvailable(p.id),
        );
        // Defer nodes whose endpoint is known unreachable while any other node,
        // in this tier or a later one, can take the request. When none can, they
        // stay in: the request itself is then the probe, and nothing fails fast.
        const reachable = healthy.filter(p => !this.endpointDown(p));
        const nodes = reachable.length > 0 || !this.hasReachableAlternative(tried) ? (reachable.length > 0 ? reachable : healthy) : [];
        if (sessionKey && nodes.length > 1) {
            return [...nodes].sort(
                (a, b) => Router.affinityScore(sessionKey, b.id) - Router.affinityScore(sessionKey, a.id),
            );
        }
        return [...nodes].sort((a, b) => this.inflight(a.id) - this.inflight(b.id));
    }

    /**
     * Pick the node to dispatch to within one tier, or null to spill.
     * Returns immediately when a candidate has a free slot; when every
     * candidate is at its cap, waits (bounded by `spillAfterMs`) for a slot to
     * free anywhere and re-evaluates, then gives up (spill) at the deadline.
     */
    private async pickFromPool(
        priority: number,
        sessionKey: string | undefined,
        tried: Set<string>,
        waitMs: number = this.config.spillAfterMs,
    ): Promise<ProviderEntry | typeof SATURATED | null> {
        let candidates = this.poolCandidates(priority, sessionKey, tried);
        if (candidates.length === 0) return null;

        const withSlot = candidates.find(p => this.hasCapacity(p));
        if (withSlot) return withSlot;

        // Whole tier is at its concurrency caps — bounded queue, then spill.
        this.bumpPool(priority, 'queueWaits');
        const deadline = Date.now() + waitMs;
        while (Date.now() < deadline) {
            const woke = await this.waitForSlot(deadline - Date.now());
            if (!woke) break;
            candidates = this.poolCandidates(priority, sessionKey, tried);
            if (candidates.length === 0) return null;
            const freed = candidates.find(p => this.hasCapacity(p));
            if (freed) return freed;
        }
        this.bumpPool(priority, 'spills');
        this.auditor.record({
            timestamp: Date.now(),
            type: 'failover',
            provider: `pool:${priority}`,
            metadata: {
                phase: 'spill',
                reason: `pool saturated for ${waitMs}ms`,
                nodes: candidates.map(p => p.id),
            },
        });
        // SATURATED, not empty: this tier has healthy nodes that are merely
        // busy. The caller needs the distinction — spilling past a busy tier is
        // normal, but running out of tiers because everything was busy must not
        // be reported as "all providers failed" when nothing failed.
        return SATURATED;
    }

    /** Cheap lookahead for failover audit events — next untried healthy node. */
    private peekNextCandidate(tried: Set<string>): ProviderEntry | undefined {
        return this.providers.find(p => !tried.has(p.id) && this.isAvailable(p.id));
    }

    private acquireSlot(id: string): void {
        const m = this.metrics.get(id);
        if (!m) return;
        m.inflight++;
        m.requests++;
    }

    private releaseSlot(id: string): void {
        const m = this.metrics.get(id);
        if (m && m.inflight > 0) m.inflight--;
        // Wake one queued request per freed slot; it re-checks capacity itself.
        const waiter = this.slotWaiters.shift();
        if (waiter) waiter();
    }

    /** Resolves true when a slot frees somewhere, false at the timeout. */
    private waitForSlot(ms: number): Promise<boolean> {
        if (ms <= 0) return Promise.resolve(false);
        return new Promise<boolean>(resolve => {
            const waiter = (): void => {
                clearTimeout(timer);
                resolve(true);
            };
            const timer = setTimeout(() => {
                const idx = this.slotWaiters.indexOf(waiter);
                if (idx >= 0) this.slotWaiters.splice(idx, 1);
                resolve(false);
            }, ms);
            this.slotWaiters.push(waiter);
        });
    }

    private bumpPool(priority: number, counter: keyof PoolMetrics): void {
        let pm = this.poolMetrics.get(priority);
        if (!pm) {
            pm = { spills: 0, queueWaits: 0 };
            this.poolMetrics.set(priority, pm);
        }
        pm[counter]++;
    }

    /**
     * Cold-node liveness preflight. A node with no success inside
     * `coldProbeAfterMs` gets a cheap `getModels()` probe raced against
     * `coldProbeTimeoutMs` before the real request commits to it — bounding
     * the SYN-blackhole case (powered-off host) to the probe budget instead
     * of the OS TCP retry stall. Only a TIMEOUT counts as dead: an error
     * reply (auth, not-found, refused) proves the host answers and defers to
     * the real dispatch. On timeout the node is failure-recorded with
     * cooldown so subsequent requests skip it without probing.
     *
     * `needsColdProbe` is a SYNCHRONOUS gate the call sites check first: the
     * warm path must stay await-free, because the pool queue's wake→dispatch
     * handoff relies on running in the same microtask chain as releaseSlot.
     */
    private needsColdProbe(provider: ProviderEntry): boolean {
        if (this.config.coldProbeTimeoutMs <= 0) return false;
        const h = this.health.get(provider.id);
        return Date.now() - (h?.lastSuccessAt ?? 0) >= this.config.coldProbeAfterMs;
    }

    private async coldNodeAlive(provider: ProviderEntry, context: string): Promise<boolean> {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const outcome = await Promise.race([
            provider.client.getModels().then(
                () => 'ok' as const,
                () => 'error' as const,
            ),
            new Promise<'timeout'>((resolve) => {
                timer = setTimeout(() => resolve('timeout'), this.config.coldProbeTimeoutMs);
            }),
        ]).finally(() => clearTimeout(timer));
        if (outcome !== 'timeout') return true;

        this.auditor.record({
            timestamp: Date.now(),
            type: 'error',
            provider: provider.id,
            model: provider.modelOverride ?? provider.client.model,
            error: `cold-node liveness probe timed out after ${this.config.coldProbeTimeoutMs}ms`,
            metadata: { context, probe: true, retryable: false },
        });
        this.recordFailure(provider.id, { cooldown: true });
        return false;
    }

    private recordSuccess(id: string, latencyMs?: number): void {
        const succeeded = this.providers.find(p => p.id === id);
        if (succeeded) markEndpointUp(succeeded.client.url);
        const h = this.health.get(id);
        if (h) {
            h.healthy = true;
            h.consecutiveFailures = 0;
            h.cooldownUntil = undefined;
            h.lastSuccessAt = Date.now();
        }
        if (latencyMs !== undefined) {
            const m = this.metrics.get(id);
            if (m) {
                m.lastLatencyMs = latencyMs;
                m.avgLatencyMs = m.avgLatencyMs === undefined
                    ? latencyMs
                    : Math.round(m.avgLatencyMs * 0.8 + latencyMs * 0.2);
            }
        }
    }

    private recordFailure(id: string, opts?: { cooldown?: boolean }): void {
        const m = this.metrics.get(id);
        if (m) m.failures++;
        const h = this.health.get(id);
        if (!h) return;

        h.consecutiveFailures++;
        h.lastFailure = Date.now();

        // Cool down when the caller classified the failure as
        // provider-unavailable, OR once the consecutive-failure threshold trips.
        if (opts?.cooldown || h.consecutiveFailures >= this.config.maxFailures) {
            h.healthy = false;
            h.cooldownUntil = Date.now() + this.config.cooldownMs;
        }
    }
}
