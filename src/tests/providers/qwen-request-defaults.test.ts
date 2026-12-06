/**
 * Qwen3 / 3.8 request defaults for OpenAI-compat / vLLM.
 *
 * Pins enable_thinking + official sampling so visitor turns don't inherit
 * the thinking-checkpoint default (CoT on) or Gemma's 1.0 / 0.95 recipe.
 */

import { describe, test, expect, mock, beforeEach, afterEach } from 'bun:test';
import {
    OpenAICompatibleClient,
    applyQwenRequestDefaults,
    inferOpenAICompatCapabilities,
    isQwen3ModelId,
    isQwen36PlusModelId,
    isQwen4ModelId,
} from '../../providers/openai.js';
import type { LLMClientOptions } from '../../interfaces.js';
import { AIModelApiType } from '../../interfaces.js';

const VLLM_URL = 'http://localhost:8015/v1';

function createClient(overrides?: Partial<LLMClientOptions>): OpenAICompatibleClient {
    return new OpenAICompatibleClient({
        model: 'qwen3.8-27b-nvfp4',
        url: VLLM_URL,
        apiType: AIModelApiType.OpenAI,
        ...overrides,
    });
}

describe('isQwen3ModelId / isQwen36PlusModelId', () => {
    test('matches served ids', () => {
        expect(isQwen3ModelId('qwen3.8-27b-nvfp4')).toBe(true);
        expect(isQwen3ModelId('Qwen/Qwen3-32B')).toBe(true);
        expect(isQwen3ModelId('qwen3:4b')).toBe(true);
        expect(isQwen3ModelId('gemma-4-26b-a4b-nvfp4')).toBe(false);
        expect(isQwen36PlusModelId('qwen3.8-27b-nvfp4')).toBe(true);
        expect(isQwen36PlusModelId('qwen3.6-nvfp4')).toBe(true);
        expect(isQwen36PlusModelId('qwen3.5:cloud')).toBe(true);
        expect(isQwen36PlusModelId('qwen3:4b')).toBe(false);
        expect(isQwen36PlusModelId('Qwen/Qwen3-32B')).toBe(false);
    });

    test('isQwen4ModelId matches Qwen4 ids only', () => {
        expect(isQwen4ModelId('Qwen4-35B-A3B')).toBe(true);
        expect(isQwen4ModelId('qwen4-27b-nvfp4')).toBe(true);
        expect(isQwen4ModelId('qwen4:35b')).toBe(true);
        expect(isQwen4ModelId('Qwen/Qwen4-35B-A3B')).toBe(true);
        expect(isQwen4ModelId('qwen3:4b')).toBe(false);
        expect(isQwen4ModelId('qwen3.8-27b')).toBe(false);
        expect(isQwen4ModelId('qwen42-test')).toBe(false);
        expect(isQwen3ModelId('Qwen4-35B-A3B')).toBe(false);
    });

    test('inferOpenAICompatCapabilities includes vision for Qwen4 and Qwen3.5+ but not Qwen3 text', () => {
        expect(inferOpenAICompatCapabilities('Qwen4-35B-A3B')).toContain('vision');
        expect(inferOpenAICompatCapabilities('qwen4-35b-a3b')).toContain('vision');
        expect(inferOpenAICompatCapabilities('qwen3.8-27b')).toContain('vision');
        expect(inferOpenAICompatCapabilities('qwen3:8b')).not.toContain('vision');
    });
});

describe('applyQwenRequestDefaults', () => {
    test('thinking OFF (3.8): official instruct recipe + enable_thinking false', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: false },
        });
        expect(body['temperature']).toBe(0.7);
        expect(body['top_p']).toBe(0.8);
        expect(body['top_k']).toBe(20);
        expect(body['presence_penalty']).toBe(1.5);
        expect(body['repetition_penalty']).toBe(1.1);
        expect((body['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(false);
    });

    // presence_penalty (the official card knob) scores only the CURRENT
    // completion, so it cannot stop the model copying its own previous reply
    // out of the prompt. repetition_penalty scores prompt tokens too — without
    // it, a long thread with a content-free newest turn repeats verbatim.
    test('thinking OFF pins repetition_penalty — the cross-turn anti-copy knob', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: false },
        });
        expect(body['repetition_penalty']).toBe(1.1);
    });

    test('thinking ON uses a gentler repetition_penalty so CoT can restate', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: true },
        });
        expect(body['repetition_penalty']).toBe(1.05);
    });

    test('caller-supplied repetition_penalty always wins', () => {
        const body: Record<string, unknown> = { repetition_penalty: 1.25 };
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: false },
        });
        expect(body['repetition_penalty']).toBe(1.25);
    });

    test('thinking ON (3.8): official 3.6+ thinking recipe + default xhigh effort', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: true },
        });
        expect(body['temperature']).toBe(1.0);
        expect(body['top_p']).toBe(0.95);
        expect(body['top_k']).toBe(20);
        expect(body['presence_penalty']).toBe(0);
        expect(body['reasoning_effort']).toBe('xhigh');
        expect(body['chat_template_kwargs']).toEqual({
            enable_thinking: true,
            preserve_thinking: true,
            reasoning_effort: 'xhigh',
        });
    });

    test('thinking ON (3.8) maps levels onto official Qwen efforts', () => {
        const cases = [
            { level: 'minimal', want: 'low' },
            { level: 'low', want: 'low' },
            { level: 'medium', want: 'medium' },
            { level: 'high', want: 'xhigh' },
            { level: 'xhigh', want: 'xhigh' },
        ] as const;
        for (const { level, want } of cases) {
            const body: Record<string, unknown> = {};
            applyQwenRequestDefaults({
                model: 'qwen3.8-27b-nvfp4',
                url: VLLM_URL,
                body,
                thinking: { enabled: true, level },
            });
            expect(body['reasoning_effort']).toBe(want);
            expect((body['chat_template_kwargs'] as { reasoning_effort: string }).reasoning_effort).toBe(want);
        }
    });

    test('thinking OFF (3.8) does not send reasoning_effort (vLLM rejects none)', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: false },
        });
        expect(body['reasoning_effort']).toBeUndefined();
        expect((body['chat_template_kwargs'] as { reasoning_effort?: string }).reasoning_effort).toBeUndefined();
    });

    test('thinking OFF (3.8) on Ollama /v1 sends reasoning_effort none', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8:27b-mtp-q4_K_M',
            url: 'http://gpu-host:11434/v1',
            body,
            thinking: { enabled: false },
        });
        expect(body['reasoning_effort']).toBe('none');
        expect((body['chat_template_kwargs'] as { reasoning_effort: string }).reasoning_effort).toBe('none');
        expect((body['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(false);
    });

    test('thinking ON (original Qwen3): temp 0.6', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3:4b',
            url: VLLM_URL,
            body,
            thinking: { enabled: true },
        });
        expect(body['temperature']).toBe(0.6);
        expect(body['top_p']).toBe(0.95);
        expect(body['presence_penalty']).toBeUndefined();
    });

    test('unset thinking defaults to enable_thinking false + instruct recipe', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
        });
        expect((body['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(false);
        expect(body['temperature']).toBe(0.7);
        expect(body['presence_penalty']).toBe(1.5);
    });

    test('does not overwrite caller-supplied sampling or enable_thinking', () => {
        const body: Record<string, unknown> = {
            temperature: 0.2,
            top_p: 0.5,
            top_k: 10,
            presence_penalty: 0.1,
            chat_template_kwargs: { enable_thinking: true, other: 1 },
        };
        applyQwenRequestDefaults({
            model: 'qwen3.8-27b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: false },
        });
        expect(body['temperature']).toBe(0.2);
        expect(body['top_p']).toBe(0.5);
        expect(body['top_k']).toBe(10);
        expect(body['presence_penalty']).toBe(0.1);
        expect(body['chat_template_kwargs']).toEqual({ enable_thinking: true, other: 1 });
        expect(body['reasoning_effort']).toBeUndefined();
    });

    // Qwen4 thinks by default (effort `high`); an unpinned request runs CoT on
    // every visitor turn. Its efforts are low/high/xhigh: `medium` is a 400.
    test('Qwen4 thinking OFF: card instruct recipe + enable_thinking false, no effort', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({ model: 'Qwen4-35B-A3B', url: VLLM_URL, body, thinking: { enabled: false } });
        expect(body['temperature']).toBe(0.7);
        expect(body['top_p']).toBe(0.8);
        expect(body['top_k']).toBe(20);
        expect(body['presence_penalty']).toBe(1.5);
        expect(body['reasoning_effort']).toBeUndefined();
        expect(body['chat_template_kwargs']).toEqual({ enable_thinking: false });
    });

    test('Qwen4 unset thinking defaults to enable_thinking false', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({ model: 'Qwen4-35B-A3B', url: VLLM_URL, body });
        expect((body['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(false);
    });

    test('Qwen4 thinking ON maps levels onto low/high/xhigh, default high', () => {
        const cases = [
            { level: undefined, want: 'high' },
            { level: 'minimal', want: 'low' },
            { level: 'low', want: 'low' },
            { level: 'medium', want: 'high' },
            { level: 'high', want: 'high' },
            { level: 'xhigh', want: 'xhigh' },
        ] as const;
        for (const { level, want } of cases) {
            const body: Record<string, unknown> = {};
            applyQwenRequestDefaults({
                model: 'Qwen4-35B-A3B',
                url: VLLM_URL,
                body,
                thinking: { enabled: true, ...(level ? { level } : {}) },
            });
            expect(body['temperature']).toBe(1.0);
            expect(body['presence_penalty']).toBe(0);
            expect(body['reasoning_effort']).toBe(want);
            expect(body['chat_template_kwargs']).toEqual({
                enable_thinking: true,
                preserve_thinking: true,
                reasoning_effort: want,
            });
        }
    });

    test('no-ops for non-Qwen models', () => {
        const body: Record<string, unknown> = {};
        applyQwenRequestDefaults({
            model: 'gemma-4-26b-a4b-nvfp4',
            url: VLLM_URL,
            body,
            thinking: { enabled: true },
        });
        expect(body['chat_template_kwargs']).toBeUndefined();
        expect(body['temperature']).toBeUndefined();
    });
});

describe('OpenAICompatibleClient qwen3.8 wire body', () => {
    let originalFetch: typeof globalThis.fetch;
    let lastBody: Record<string, unknown> | null = null;

    beforeEach(() => {
        originalFetch = globalThis.fetch;
        lastBody = null;
        globalThis.fetch = mock(async (_url: RequestInfo | URL, init?: RequestInit) => {
            if (init?.body && typeof init.body === 'string') {
                lastBody = JSON.parse(init.body) as Record<string, unknown>;
            }
            return new Response(
                JSON.stringify({
                    id: 'x',
                    object: 'chat.completion',
                    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
                    usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 },
                }),
                { status: 200, headers: { 'content-type': 'application/json' } },
            );
        }) as unknown as typeof globalThis.fetch;
    });

    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    test('qwen3.8 + thinking unset → instruct recipe + enable_thinking false', async () => {
        const client = createClient();
        await client.chat([{ role: 'user', content: 'hi' }]);
        expect(lastBody).not.toBeNull();
        expect((lastBody!['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(false);
        expect(lastBody!['temperature']).toBe(0.7);
        expect(lastBody!['top_p']).toBe(0.8);
        expect(lastBody!['presence_penalty']).toBe(1.5);
    });

    test('qwen3.8 + thinking true → 3.6+ thinking recipe + xhigh effort', async () => {
        const client = createClient({ thinking: true });
        await client.chat([{ role: 'user', content: 'hi' }]);
        expect((lastBody!['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(true);
        expect(lastBody!['temperature']).toBe(1.0);
        expect(lastBody!['top_p']).toBe(0.95);
        expect(lastBody!['reasoning_effort']).toBe('xhigh');
    });

    test('qwen3.8 + thinking medium → reasoning_effort medium', async () => {
        const client = createClient({ thinking: 'medium' });
        await client.chat([{ role: 'user', content: 'hi' }]);
        expect(lastBody!['reasoning_effort']).toBe('medium');
        expect((lastBody!['chat_template_kwargs'] as { reasoning_effort: string }).reasoning_effort).toBe('medium');
    });

    test('Qwen4 + thinking unset → enable_thinking false on the wire', async () => {
        const client = createClient({ model: 'Qwen4-35B-A3B' });
        await client.chat([{ role: 'user', content: 'hi' }]);
        expect((lastBody!['chat_template_kwargs'] as { enable_thinking: boolean }).enable_thinking).toBe(false);
        expect(lastBody!['temperature']).toBe(0.7);
        expect(lastBody!['reasoning_effort']).toBeUndefined();
    });

    test('Qwen4 + thinking medium → reasoning_effort high (Qwen4 has no medium)', async () => {
        const client = createClient({ model: 'Qwen4-35B-A3B', thinking: 'medium' });
        await client.chat([{ role: 'user', content: 'hi' }]);
        expect(lastBody!['reasoning_effort']).toBe('high');
    });

    test('caller defaultParameters win over family defaults', async () => {
        const client = createClient({
            defaultParameters: { temperature: 0.4, top_p: 0.9, presence_penalty: 0.2 },
        });
        await client.chat([{ role: 'user', content: 'hi' }]);
        expect(lastBody!['temperature']).toBe(0.4);
        expect(lastBody!['top_p']).toBe(0.9);
        expect(lastBody!['presence_penalty']).toBe(0.2);
    });
});
