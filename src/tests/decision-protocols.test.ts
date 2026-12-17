/**
 * One class, three vendors' decision APIs: the same questions asked through
 * `AIModel.decide()` reach TypeSafe (System One), OpenAI's Decisions API and
 * Gemini's Decisions API in each one's wire format, and come back in the same
 * System One answer shapes.
 *
 * Every test runs against a fetch double built from the vendors' documented
 * request and response shapes; no model is contacted.
 */

import { afterEach, describe, expect, test } from 'bun:test';
import { AIModel } from '../ai-model.js';
import { DecisionResponseError, DecisionUnsupportedError } from '../decision.js';
import { base64ImageMime } from '../decision-protocols.js';
import type { AIModelApiType } from '../interfaces.js';
import { GoogleClient } from '../providers/google.js';

const QUESTIONS = {
    team: {
        type: 'choice',
        instructions: 'Which team should handle this ticket?',
        criteria: { billing: 'Payments and refunds', technical: 'Bugs and integrations', other: null },
    },
    refund: {
        type: 'noul',
        instructions: 'Does the customer ask for a refund?',
        criteria: { true: 'An explicit refund request', false: 'No refund request' },
    },
    urgency: { type: 'score', instructions: 'How urgent is this ticket?', criteria: ['Routine', 'Soon', 'Urgent'] },
} as const;

/** What every vendor's answer must become. */
const EXPECTED = {
    team: { type: 'choice', choice: 'billing', confidence: 0.9, probabilities: { billing: 0.9, technical: 0.06, other: 0.04 } },
    refund: 0.97,
    urgency: { type: 'score', score: 1.5, confidence: 0.6, probabilities: [0.1, 0.3, 0.6] },
};

interface Call {
    readonly url: string;
    readonly headers: Record<string, string>;
    readonly body: Record<string, unknown>;
}

const realFetch = globalThis.fetch;
afterEach(() => {
    globalThis.fetch = realFetch;
});

function serve(reply: unknown, status = 200): Call[] {
    const calls: Call[] = [];
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
        const url = String(input);
        if (!/\/(systemone|decisions)$/.test(new URL(url).pathname)) return Response.json({});
        calls.push({
            url,
            headers: Object.fromEntries(new Headers(init?.headers).entries()),
            body: JSON.parse(String(init?.body)),
        });
        return Response.json(reply, { status });
    }) as typeof fetch;
    return calls;
}

function ai(provider: ConstructorParameters<typeof AIModel>[0]['providers'][number], model: string): AIModel {
    return new AIModel({ model, retries: 0, providers: [provider] });
}

const TYPESAFE_REPLY = {
    model: 'jev-1.14.0',
    answers: {
        team: EXPECTED.team,
        refund: { type: 'noul', noul: 0.97 },
        urgency: {
            type: 'score',
            score: 1.5,
            confidence: 0.6,
            legend: { 0: 'Routine', 1: 'Soon', 2: 'Urgent' },
            probabilities: { 0: 0.1, 1: 0.3, 2: 0.6 },
        },
    },
    usage: { input_tokens: 120, output_tokens: 0 },
};

const OPENAI_REPLY = {
    model: 'gpt-6-luna',
    answers: [
        {
            type: 'choice',
            name: 'team',
            choice: 'billing',
            confidence: 0.9,
            probabilities: [
                { value: 'billing', probability: 0.9 },
                { value: 'technical', probability: 0.06 },
                { value: 'other', probability: 0.04 },
            ],
        },
        { type: 'predicate', name: 'refund', probability: 0.97 },
        {
            type: 'score',
            name: 'urgency',
            score: 1.5,
            confidence: 0.6,
            probabilities: [
                { value: 0, label: 'Routine', probability: 0.1 },
                { value: 1, label: 'Soon', probability: 0.3 },
                { value: 2, label: 'Urgent', probability: 0.6 },
            ],
        },
    ],
    usage: {
        input_tokens: 42,
        input_tokens_details: { cached_tokens: 0, cache_write_tokens: 0 },
        output_tokens: 0,
        output_tokens_details: { reasoning_tokens: 0 },
        total_tokens: 42,
    },
};

const GEMINI_REPLY = {
    answers: {
        // Gemini sorts option keys before evaluating; the order it returns must not matter.
        team: { type: 'choice', choice: 'billing', confidence: 0.9, probabilities: { billing: 0.9, other: 0.04, technical: 0.06 } },
        refund: { type: 'noul', noul: 0.97, confidence: 0.97 },
        urgency: {
            type: 'score',
            score: 1.5,
            confidence: 0.6,
            legend: { 0: 'Routine', 1: 'Soon', 2: 'Urgent' },
            probabilities: { 0: 0.1, 1: 0.3, 2: 0.6 },
        },
    },
    usage: { total_input_tokens: 324, input_tokens_by_modality: [{ modality: 'text', tokens: 324 }], total_output_tokens: 0, total_tokens: 324 },
};

describe('one class, three decision APIs', () => {
    test('TypeSafe: System One at api.typesafe.ai with a Bearer key', async () => {
        const calls = serve(TYPESAFE_REPLY);
        const result = await ai({ type: 'typesafe', apiKey: 'ts-key' }, 'jev-latest').decide('I was charged twice.', QUESTIONS);
        expect(calls[0]!.url).toBe('https://api.typesafe.ai/v1/systemone');
        expect(calls[0]!.headers['authorization']).toBe('Bearer ts-key');
        expect(calls[0]!.body).toEqual({ model: 'jev-latest', state: 'I was charged twice.', questions: QUESTIONS });
        expect(result.answers).toEqual(EXPECTED as never);
        expect(result.model).toBe('jev-1.14.0');
        expect(result.usage?.inputTokens).toBe(120);
    });

    test('OpenAI: the Decisions API on api.openai.com, questions as an ordered list', async () => {
        const calls = serve(OPENAI_REPLY);
        const result = await ai({ type: 'openai', apiKey: 'sk-key' }, 'gpt-6-luna').decide('I was charged twice.', QUESTIONS);
        expect(calls[0]!.url).toBe('https://api.openai.com/v1/decisions');
        expect(calls[0]!.headers['authorization']).toBe('Bearer sk-key');
        expect(calls[0]!.body).toEqual({
            model: 'gpt-6-luna',
            input: 'I was charged twice.',
            questions: [
                {
                    type: 'choice',
                    name: 'team',
                    instructions: 'Which team should handle this ticket?',
                    choices: [
                        { value: 'billing', description: 'Payments and refunds' },
                        { value: 'technical', description: 'Bugs and integrations' },
                        { value: 'other' },
                    ],
                },
                {
                    type: 'predicate',
                    name: 'refund',
                    instructions: 'Does the customer ask for a refund?\nYes: An explicit refund request\nNo: No refund request',
                },
                {
                    type: 'score',
                    name: 'urgency',
                    instructions: 'How urgent is this ticket?',
                    levels: [{ label: 'Routine' }, { label: 'Soon' }, { label: 'Urgent' }],
                },
            ],
        });
        expect(result.answers).toEqual(EXPECTED as never);
        expect(result.model).toBe('gpt-6-luna');
        expect(result.usage?.inputTokens).toBe(42);
    });

    test('Gemini: the Decisions API with an x-goog-api-key, criteria renamed for yes/no', async () => {
        const calls = serve(GEMINI_REPLY);
        const result = await ai({ type: 'google', apiKey: 'g-key' }, 'gemini-decision-1').decide(
            'I was charged twice.',
            QUESTIONS,
        );
        expect(calls[0]!.url).toBe('https://generativelanguage.googleapis.com/v1beta/decisions');
        expect(calls[0]!.headers['x-goog-api-key']).toBe('g-key');
        expect(calls[0]!.body).toEqual({
            model: 'gemini-decision-1',
            input: 'I was charged twice.',
            questions: {
                team: {
                    type: 'choice',
                    instructions: 'Which team should handle this ticket?',
                    criteria: { billing: 'Payments and refunds', technical: 'Bugs and integrations', other: '' },
                },
                refund: {
                    type: 'noul',
                    instructions: 'Does the customer ask for a refund?',
                    criteria: { true_description: 'An explicit refund request', false_description: 'No refund request' },
                },
                urgency: { type: 'score', instructions: 'How urgent is this ticket?', criteria: ['Routine', 'Soon', 'Urgent'] },
            },
        });
        expect(result.answers).toEqual(EXPECTED as never);
        // Gemini names no model: the requested one is reported.
        expect(result.model).toBe('gemini-decision-1');
        expect(result.url).toBe('https://generativelanguage.googleapis.com/v1beta');
        expect(result.usage?.inputTokens).toBe(324);
    });

    test('a provider list mixing the three fails over like any other chain', async () => {
        const calls: string[] = [];
        globalThis.fetch = (async (input: string | URL | Request) => {
            const url = new URL(String(input));
            if (!/\/(systemone|decisions)$/.test(url.pathname)) return Response.json({});
            calls.push(url.host);
            if (url.host === 'api.typesafe.ai') return new Response('', { status: 503 });
            return Response.json(OPENAI_REPLY);
        }) as typeof fetch;
        const mixed = new AIModel({
            model: 'unused',
            retries: 0,
            providers: [
                { type: 'typesafe', apiKey: 'ts', model: 'jev-latest' },
                { type: 'openai', apiKey: 'sk', model: 'gpt-6-luna' },
                { type: 'google', apiKey: 'g', model: 'gemini-decision-1' },
            ],
        });
        const result = await mixed.decide('I was charged twice.', QUESTIONS);
        expect(calls).toEqual(['api.typesafe.ai', 'api.openai.com']);
        expect(result.answers).toEqual(EXPECTED as never);
    });
});

describe('state, images and refusals', () => {
    const PNG = 'iVBORw0KGgo=';
    const JPEG = '/9j/4AAQ';

    test('images: TypeSafe as assets named in the state, OpenAI as data URLs, Gemini as image blocks', async () => {
        expect(base64ImageMime(JPEG)).toBe('image/jpeg');
        const ts = serve(TYPESAFE_REPLY);
        await ai({ type: 'typesafe', apiKey: 'k' }, 'jev-latest').decide('Photo of the box', QUESTIONS, { images: [PNG] });
        expect(ts[0]!.headers['typesafe-danger-zone-images']).toBe('true');
        expect(ts[0]!.body['state']).toBe('Photo of the box\n\nimage-1');
        expect(ts[0]!.body['assets']).toEqual({ 'image-1': { type: 'image', format: 'png', data_base64: PNG } });

        const oa = serve(OPENAI_REPLY);
        await ai({ type: 'openai', apiKey: 'k' }, 'gpt-6-luna').decide('Photo of the box', QUESTIONS, { images: [JPEG] });
        expect(oa[0]!.body['input']).toEqual([
            {
                role: 'user',
                content: [
                    { type: 'input_text', text: 'Photo of the box' },
                    { type: 'input_image', image_url: `data:image/jpeg;base64,${JPEG}` },
                ],
            },
        ]);

        const gm = serve(GEMINI_REPLY);
        await ai({ type: 'google', apiKey: 'k' }, 'gemini-decision-1').decide('Photo of the box', QUESTIONS, { images: [PNG] });
        expect(gm[0]!.body['input']).toEqual([
            { type: 'text', text: 'Photo of the box' },
            { type: 'image', data: PNG, mime_type: 'image/png' },
        ]);
    });

    test('a JSON state: OpenAI input_json, Gemini serialised text, TypeSafe as is', async () => {
        const state = { ticket: 'I was charged twice.' };
        const oa = serve(OPENAI_REPLY);
        await ai({ type: 'openai', apiKey: 'k' }, 'gpt-6-luna').decide(state, QUESTIONS);
        expect(oa[0]!.body['input']).toEqual([{ role: 'user', content: [{ type: 'input_json', data: state }] }]);
        const gm = serve(GEMINI_REPLY);
        await ai({ type: 'google', apiKey: 'k' }, 'gemini-decision-1').decide(state, QUESTIONS);
        expect(gm[0]!.body['input']).toBe(JSON.stringify(state));
        const ts = serve(TYPESAFE_REPLY);
        await ai({ type: 'typesafe', apiKey: 'k' }, 'jev-latest').decide(state, QUESTIONS);
        expect(ts[0]!.body['state']).toEqual(state);
    });

    test('an OpenAI refusal for any question rejects the whole decision', async () => {
        serve({ ...OPENAI_REPLY, answers: [OPENAI_REPLY.answers[0], { type: 'refusal', name: 'refund' }, OPENAI_REPLY.answers[2]] });
        const error = await ai({ type: 'openai', apiKey: 'k' }, 'gpt-6-luna')
            .decide('x', QUESTIONS)
            .catch((caught: unknown) => caught);
        expect(error).toBeInstanceOf(DecisionResponseError);
    });

    test('an OpenAI-compatible server elsewhere keeps System One; decisionApi overrides the default', async () => {
        const local = serve(TYPESAFE_REPLY);
        await ai({ type: 'openai', url: 'http://gpu.test:8010', apiKey: 'k' }, 'qwen').decide('x', QUESTIONS);
        expect(local[0]!.url).toBe('http://gpu.test:8010/v1/systemone');
        const proxied = serve(OPENAI_REPLY);
        await ai({ type: 'openai', url: 'http://gateway.test', apiKey: 'k', decisionApi: 'openai' }, 'gpt-6-luna').decide(
            'x',
            QUESTIONS,
        );
        expect(proxied[0]!.url).toBe('http://gateway.test/v1/decisions');
    });

    test('Vertex has no decision endpoint', async () => {
        const vertex = new GoogleVertex();
        await expect(vertex.decide('x', QUESTIONS)).rejects.toBeInstanceOf(DecisionUnsupportedError);
    });

    test('box questions are rejected as unsupported on OpenAI and Gemini and fail over blamelessly to System One', async () => {
        const BOX_Q = { target: { type: 'box', target: 'the Save button' } } as const;
        const BOX_REPLY = {
            model: 'qwen4-35b',
            answers: { target: { type: 'box', box: { top: 0.1, bottom: 0.2, left: 0.3, right: 0.4 }, confidence: 0.88 } },
        };
        const calls: string[] = [];
        globalThis.fetch = (async (input: string | URL | Request) => {
            const url = new URL(String(input));
            if (!/\/(systemone|decisions)$/.test(url.pathname)) return Response.json({});
            calls.push(url.host);
            return Response.json(BOX_REPLY);
        }) as typeof fetch;

        const mixed = new AIModel({
            model: 'unused',
            retries: 0,
            providers: [
                { type: 'openai', apiKey: 'sk', model: 'gpt-6-luna', priority: 0 },
                { type: 'google', apiKey: 'g', model: 'gemini-decision-1', priority: 1 },
                { type: 'openai', url: 'http://ninfer.test:8010', model: 'qwen4-35b', priority: 2 },
            ],
        });
        const result = await mixed.decide('Desktop', BOX_Q, { images: [PNG], boxConfidence: 'greedy_path' });
        expect(calls).toEqual(['ninfer.test:8010']);
        expect(result.answers.target.bbox2d).toEqual([300, 100, 400, 200]);
        expect(mixed.getProviderStatus().map(status => [status.healthy, status.consecutiveFailures])).toEqual([
            [true, 0],
            [true, 0],
            [true, 0],
        ]);
    });

    test('TypeSafe supports box questions without NInfer extensions and OpenAI/Gemini accept binary Uint8Array images', async () => {
        const pngBytes = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
        const pngB64 = Buffer.from(pngBytes).toString('base64');
        const tsCalls = serve({
            model: 'jev-1.14.0',
            answers: { btn: { type: 'box', box: { top: 0.2, bottom: 0.3, left: 0.4, right: 0.5 }, confidence: null } },
        });
        const tsResult = await ai({ type: 'typesafe', apiKey: 'k' }, 'jev-latest').decide(
            'Screen',
            { btn: { type: 'box', target: 'OK button' } },
            { images: [PNG], readout: 'single', boxConfidence: 'none', promptCacheKey: 'ignored-on-typesafe' },
        );
        expect(tsCalls[0]!.headers['typesafe-danger-zone-images']).toBe('true');
        expect(tsCalls[0]!.headers['x-prompt-cache-key']).toBeUndefined();
        expect(tsCalls[0]!.body['policy']).toBeUndefined();
        expect(tsCalls[0]!.body['questions']).toEqual({ btn: { type: 'box', instructions: 'OK button' } });
        expect(tsResult.answers.btn.confidence).toBeNull();

        const oa = serve(OPENAI_REPLY);
        await ai({ type: 'openai', apiKey: 'k' }, 'gpt-6-luna').decide('Photo', QUESTIONS, { images: [pngBytes] });
        expect(oa[0]!.body['input']).toEqual([
            {
                role: 'user',
                content: [
                    { type: 'input_text', text: 'Photo' },
                    { type: 'input_image', image_url: `data:image/png;base64,${pngB64}` },
                ],
            },
        ]);

        const gm = serve(GEMINI_REPLY);
        await ai({ type: 'google', apiKey: 'k' }, 'gemini-decision-1').decide('Photo', QUESTIONS, {
            images: [{ data: pngBytes, reference: 'shot-1' }],
        });
        expect(gm[0]!.body['input']).toEqual([
            { type: 'text', text: 'Photo' },
            { type: 'image', data: pngB64, mime_type: 'image/png' },
        ]);
    });
});

class GoogleVertex extends GoogleClient {
    constructor() {
        super({ model: 'gemini-decision-1', url: '', apiType: 'vertex' as AIModelApiType, apiKey: 'k' });
    }
}
