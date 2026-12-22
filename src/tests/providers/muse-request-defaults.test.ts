/**
 * Muse Glimmer reasoning effort on OpenAI-compatible servers.
 *
 * Its chat template reasons at `xhigh` when no effort is named, so a `thinking`
 * level that never reaches the wire silently runs at the slowest setting.
 */

import { describe, test, expect, mock, beforeEach, afterEach } from 'bun:test';
import {
    OpenAICompatibleClient,
    applyMuseRequestDefaults,
    isMuseGlimmerModelId,
} from '../../providers/openai.js';
import { AIModelApiType } from '../../interfaces.js';
import type { LLMClientOptions } from '../../interfaces.js';

const SELF_HOSTED = 'http://localhost:8010/v1';

function apply(
    thinking: { enabled: boolean; level?: string } | undefined,
    { body = {}, model = 'muse-glimmer', url = SELF_HOSTED }: {
        body?: Record<string, unknown>;
        model?: string;
        url?: string;
    } = {},
): Record<string, unknown> {
    applyMuseRequestDefaults({ model, url, body, thinking });
    return body;
}

describe('isMuseGlimmerModelId', () => {
    test('matches served ids and variants only', () => {
        for (const id of ['muse-glimmer', 'muse-glimmer:unbound', 'Muse-Glimmer-1.5-30B', 'org/Muse_Glimmer-1.5']) {
            expect(isMuseGlimmerModelId(id)).toBe(true);
        }
        for (const id of ['muse', 'glimmer', 'Qwen4-35B-A3B', 'gemma-4-26b']) {
            expect(isMuseGlimmerModelId(id)).toBe(false);
        }
    });
});

describe('applyMuseRequestDefaults', () => {
    test('maps levels onto the efforts the template accepts', () => {
        const cases = [
            ['minimal', 'low'],
            ['low', 'low'],
            ['medium', 'medium'],
            ['high', 'high'],
            ['xhigh', 'xhigh'],
            ['max', 'xhigh'],
        ] as const;
        for (const [level, want] of cases) {
            const body = apply({ enabled: true, level });
            expect(body['reasoning_effort']).toBe(want);
            expect(body['chat_template_kwargs']).toEqual({ reasoning_effort: want });
        }
    });

    test('adds nothing without an explicit level, or with thinking off or unset', () => {
        expect(apply({ enabled: true })).toEqual({});
        expect(apply({ enabled: false })).toEqual({});
        expect(apply(undefined)).toEqual({});
    });

    test('never overrides an effort or a thinking switch the caller set', () => {
        expect(apply({ enabled: true, level: 'low' }, { body: { reasoning_effort: 'high' } }))
            .toEqual({ reasoning_effort: 'high' });
        const nested = { chat_template_kwargs: { reasoning_effort: 'medium' } };
        expect(apply({ enabled: true, level: 'low' }, { body: structuredClone(nested) })).toEqual(nested);
        const off = { chat_template_kwargs: { enable_thinking: false } };
        expect(apply({ enabled: true, level: 'low' }, { body: structuredClone(off) })).toEqual(off);
    });

    test('leaves other models and strict hosted gateways alone', () => {
        expect(apply({ enabled: true, level: 'low' }, { model: 'llama-4' })).toEqual({});
        expect(apply({ enabled: true, level: 'low' }, { url: 'https://openrouter.ai/api/v1' })).toEqual({});
    });

    test('Ollama /v1 has no xhigh, so it gets high', () => {
        const body = apply({ enabled: true, level: 'xhigh' }, { url: 'http://localhost:11434/v1' });
        expect(body['reasoning_effort']).toBe('high');
    });
});

describe('Muse Glimmer requests on the wire', () => {
    let originalFetch: typeof globalThis.fetch;
    beforeEach(() => {
        originalFetch = globalThis.fetch;
    });
    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    /** Records chat bodies from a server whose model card says it is NInfer. */
    function ninfer(): Record<string, unknown>[] {
        const bodies: Record<string, unknown>[] = [];
        globalThis.fetch = mock(async (input: string | URL | Request, init?: RequestInit) => {
            if (!String(input).includes('/chat/completions')) {
                return Response.json({
                    data: ['muse-glimmer', 'muse-glimmer:unbound'].map(id => ({
                        id, max_model_len: 262144, owned_by: 'ninfer',
                    })),
                });
            }
            const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
            bodies.push(body);
            if (body['stream']) {
                return new Response(
                    'data: {"choices":[{"index":0,"delta":{"content":"oi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
                    { headers: { 'content-type': 'text/event-stream' } },
                );
            }
            return Response.json({
                choices: [{ index: 0, message: { role: 'assistant', content: 'oi' }, finish_reason: 'stop' }],
            });
        }) as unknown as typeof globalThis.fetch;
        return bodies;
    }

    function client(host: string, options: Partial<LLMClientOptions>): OpenAICompatibleClient {
        return new OpenAICompatibleClient({
            model: 'muse-glimmer',
            url: `http://${host}.test:8010/v1`,
            apiType: AIModelApiType.OpenAI,
            ...options,
        });
    }

    test('chat and chatStream send the configured level at the top level only', async () => {
        const bodies = ninfer();
        const muse = client('muse-config', { thinking: 'low' });
        await muse.chat([{ role: 'user', content: 'oi' }]);
        for await (const _ of muse.chatStream([{ role: 'user', content: 'oi' }])) { /* drain */ }
        expect(bodies).toHaveLength(2);
        for (const body of bodies) {
            expect(body['reasoning_effort']).toBe('low');
            // NInfer refuses the nested copy, so it is dropped before sending.
            expect(body['chat_template_kwargs']).toEqual({ enable_thinking: true });
        }
    });

    test('a per-call level wins over the configured one', async () => {
        const bodies = ninfer();
        await client('muse-call', { thinking: 'low' })
            .chat([{ role: 'user', content: 'oi' }], { thinking: 'medium' });
        expect(bodies[0]!['reasoning_effort']).toBe('medium');
    });

    test('the `default` alias follows the model the server loaded', async () => {
        const bodies = ninfer();
        await client('muse-alias', { model: 'default', thinking: 'low' })
            .chat([{ role: 'user', content: 'oi' }]);
        expect(bodies[0]!['reasoning_effort']).toBe('low');
    });

    test('thinking off sends no effort', async () => {
        const bodies = ninfer();
        await client('muse-off', { thinking: false }).chat([{ role: 'user', content: 'oi' }]);
        expect(bodies[0]!['reasoning_effort']).toBeUndefined();
        expect(bodies[0]!['chat_template_kwargs']).toEqual({ enable_thinking: false });
    });
});
