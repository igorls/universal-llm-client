/**
 * The one place that picks a decision API (decisionApiFor), the client factory
 * that follows it (createDecisionClient), and System One served from any API
 * by a proxy (translateSystemOneRequest + toSystemOneResponse). Fetch is a
 * double built from each vendor's documented shapes; no model is contacted.
 */

import { afterEach, describe, expect, test } from 'bun:test';
import { createDecisionClient } from '../decision-client.js';
import { DecisionUnsupportedError, parseDecisionResponse, toSystemOneResponse } from '../decision.js';
import { decisionApiFor, translateSystemOneRequest } from '../decision-protocols.js';

const QUESTIONS = {
    team: {
        type: 'choice',
        instructions: 'Which team should handle this ticket?',
        criteria: { billing: 'Payments and refunds', technical: 'Bugs and integrations', other: null },
    },
    refund: { type: 'noul', instructions: 'Does the customer ask for a refund?' },
    urgency: { type: 'score', instructions: 'How urgent is this ticket?', criteria: ['Routine', 'Soon', 'Urgent'] },
} as const;

const SYSTEM_ONE_REPLY = {
    model: 'm',
    answers: {
        team: { type: 'choice', choice: 'billing', confidence: 0.9, probabilities: { billing: 0.9, technical: 0.06, other: 0.04 } },
        refund: { type: 'noul', noul: 0.97 },
        urgency: {
            type: 'score',
            score: 1.5,
            confidence: 0.6,
            probabilities: { '0': 0.1, '1': 0.3, '2': 0.6 },
            legend: { '0': 'Routine', '1': 'Soon', '2': 'Urgent' },
        },
    },
    usage: { input_tokens: 42 },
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
    usage: { input_tokens: 42 },
};

const realFetch = globalThis.fetch;
afterEach(() => {
    globalThis.fetch = realFetch;
});

describe('decisionApiFor', () => {
    test('the vendors are known by host or provider kind; every other server speaks System One', () => {
        expect(decisionApiFor('https://api.openai.com/v1')).toBe('openai');
        expect(decisionApiFor('https://api.typesafe.ai')).toBe('typesafe');
        expect(decisionApiFor('https://generativelanguage.googleapis.com/v1beta')).toBe('gemini');
        expect(decisionApiFor('https://anything.test', 'gemini')).toBe('gemini');
        expect(decisionApiFor('https://proxy.test', 'typesafe')).toBe('typesafe');
        expect(decisionApiFor('http://gpu.test:8010/v1')).toBe('systemone');
        expect(decisionApiFor('not a url')).toBe('systemone');
    });
});

describe('createDecisionClient', () => {
    const cases = [
        ['NInfer', { url: 'http://gpu.test:8010/v1', model: 'qwen' }, 'http://gpu.test:8010/v1/systemone', SYSTEM_ONE_REPLY],
        ['OpenAI', { url: 'https://api.openai.com/v1', model: 'gpt-6-luna', apiKey: 'k' }, 'https://api.openai.com/v1/decisions', OPENAI_REPLY],
        ['TypeSafe', { url: 'https://api.typesafe.ai/v1', model: 'jev-latest', apiKey: 'k' }, 'https://api.typesafe.ai/v1/systemone', SYSTEM_ONE_REPLY],
        [
            'Gemini',
            { url: 'https://ignored.test', model: 'gemini-decision-1', apiKey: 'k', provider: 'google' },
            'https://generativelanguage.googleapis.com/v1beta/decisions',
            { answers: SYSTEM_ONE_REPLY.answers },
        ],
        ['Ollama', { url: 'http://ollama.test:11434/v1', model: 'decider', provider: 'ollama' }, 'http://ollama.test:11434/v1/systemone', SYSTEM_ONE_REPLY],
    ] as const;
    for (const [label, options, endpoint, reply] of cases) {
        test(`${label}: the same questions reach its endpoint and come back in the same shapes`, async () => {
            const urls: string[] = [];
            globalThis.fetch = (async (input: string | URL | Request) => {
                urls.push(String(input));
                return Response.json(reply);
            }) as typeof fetch;
            const { client } = createDecisionClient(options);
            const result = await client.decide('I was charged twice.', QUESTIONS);
            expect(urls).toEqual([endpoint]);
            expect(result.answers.refund).toBe(0.97);
            expect(result.answers.team.choice).toBe('billing');
            expect(result.answers.urgency.probabilities).toEqual([0.1, 0.3, 0.6]);
        });
    }

    test('headers reach System One servers (a gateway class header)', async () => {
        let header: string | null = null;
        globalThis.fetch = (async (_input: string | URL | Request, init?: RequestInit) => {
            header = new Headers(init?.headers).get('x-inference-class');
            return Response.json(SYSTEM_ONE_REPLY);
        }) as typeof fetch;
        await createDecisionClient({ url: 'http://broker.test/pool/p', model: 'm', headers: { 'X-Inference-Class': 'bulk' } })
            .client.decide('x', QUESTIONS);
        expect(header).toBe('bulk');
    });
});

describe('System One served from another API', () => {
    const BODY = { model: 'caller', state: 'I was charged twice.', questions: QUESTIONS, policy: { readout: 'single' } };

    test('OpenAI: posted to /v1/decisions without NInfer extensions, answered back as System One', () => {
        const t = translateSystemOneRequest('openai', BODY, 'gpt-6-luna');
        expect(t.path).toBe('/v1/decisions');
        expect(t.auth).toBe('bearer');
        expect(t.body['policy']).toBeUndefined();
        expect(t.body['model']).toBe('gpt-6-luna');
        expect(t.reply(OPENAI_REPLY)).toEqual({ ...SYSTEM_ONE_REPLY, model: 'gpt-6-luna' });
    });

    test('Gemini: /v1beta/decisions with its key header; the requested model is reported', () => {
        const t = translateSystemOneRequest('gemini', BODY, 'gemini-decision-1');
        expect(t.path).toBe('/v1beta/decisions');
        expect(t.auth).toBe('x-goog-api-key');
        expect(t.reply({ answers: SYSTEM_ONE_REPLY.answers, usage: { total_input_tokens: 42 } })).toMatchObject({
            model: 'gemini-decision-1',
            answers: SYSTEM_ONE_REPLY.answers,
        });
    });

    test('TypeSafe: System One without extensions; images as assets with the images header', () => {
        const t = translateSystemOneRequest('typesafe', { ...BODY, images: ['iVBORw0KGgo='] }, 'jev-latest');
        expect(t.path).toBe('/v1/systemone');
        expect(t.body['policy']).toBeUndefined();
        expect(t.body['assets']).toBeDefined();
        expect(t.headers).toEqual({ 'TypeSafe-Danger-Zone-Images': 'true' });
    });

    test('System One servers get the body as sent, extensions included', () => {
        const t = translateSystemOneRequest('systemone', BODY, 'upstream');
        expect(t.body).toEqual({ ...BODY, model: 'upstream' });
        expect(t.headers).toEqual({});
        expect(t.reply(SYSTEM_ONE_REPLY)).toEqual(SYSTEM_ONE_REPLY);
    });

    test('System One proxy translates top-level images to assets with the images header and preserves policy', () => {
        const t = translateSystemOneRequest(
            'systemone',
            { ...BODY, images: ['iVBORw0KGgo='], policy: { readout: 'single', box_confidence: 'greedy_path' } },
            'upstream',
        );
        expect(Object.hasOwn(t.body, 'images')).toBe(false);
        expect(t.body['assets']).toEqual({
            'image-1': { type: 'image', format: 'png', data_base64: 'iVBORw0KGgo=' },
        });
        expect(t.body['state']).toBe('I was charged twice.\n\nimage-1');
        expect(t.body['policy']).toEqual({ readout: 'single', box_confidence: 'greedy_path' });
        expect(t.headers).toEqual({ 'TypeSafe-Danger-Zone-Images': 'true' });
    });

    test('System One proxy maps box.target -> instructions and rejects box on OpenAI/Gemini', () => {
        const boxBody = { ...BODY, questions: { btn: { type: 'box', target: 'Submit button' } } };
        const t = translateSystemOneRequest('systemone', boxBody, 'upstream');
        expect(t.body['questions']).toEqual({ btn: { type: 'box', instructions: 'Submit button' } });
        expect(t.headers).toEqual({ 'TypeSafe-Danger-Zone-Images': 'true' });
        expect(() => translateSystemOneRequest('openai', boxBody, 'gpt-6-luna')).toThrow(DecisionUnsupportedError);
        expect(() => translateSystemOneRequest('gemini', boxBody, 'gemini-decision-1')).toThrow(DecisionUnsupportedError);
    });

    test('toSystemOneResponse is the inverse of parseDecisionResponse', () => {
        const parsed = parseDecisionResponse(QUESTIONS, SYSTEM_ONE_REPLY, '');
        expect(toSystemOneResponse(QUESTIONS, parsed)).toEqual(SYSTEM_ONE_REPLY);
    });
});
