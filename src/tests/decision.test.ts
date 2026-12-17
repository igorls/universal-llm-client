/**
 * Decisions (the System One protocol): request shape per protocol, answer
 * validation, failover across tiers and the context-limit rule.
 *
 * Every test runs against a fetch double; no model is contacted, so these
 * prove the contract, not any model's accuracy.
 */

import { afterEach, describe, expect, test } from 'bun:test';
import { AIModel } from '../ai-model.js';
import { classifyFailure, LLMHttpError } from '../errors.js';
import {
    DecisionContextLimitError,
    DecisionResponseError,
    DecisionUnsupportedError,
    isDecisionContextLimit,
    parseDecisionResponse,
    toSystemOneResponse,
} from '../decision.js';

const QUESTIONS = {
    team: {
        type: 'choice',
        instructions: 'Which team should handle this ticket?',
        criteria: { billing: 'Payments and refunds', technical: 'Bugs and integrations', other: null },
    },
    refund: { type: 'noul', instructions: 'Does the customer explicitly ask for a refund?' },
    urgency: { type: 'score', instructions: 'How urgent is this ticket?', criteria: ['Routine', 'Soon', 'Urgent'] },
} as const;

const TEAM = {
    type: 'choice',
    choice: 'billing',
    confidence: 0.9,
    probabilities: { billing: 0.9, technical: 0.06, other: 0.04 },
} as const;
const URGENCY = {
    type: 'score',
    score: 1.5,
    confidence: 0.4,
    legend: { 0: 'Routine', 1: 'Soon', 2: 'Urgent' },
    probabilities: { 0: 0.1, 1: 0.3, 2: 0.6 },
} as const;

function body(overrides: Record<string, unknown> = {}, model = 'decider') {
    return {
        model,
        answers: { team: TEAM, refund: { type: 'noul', noul: 0.97 }, urgency: URGENCY, ...overrides },
        usage: { input_tokens: 250, output_tokens: 0 },
    };
}

interface Call {
    readonly url: string;
    readonly headers: Record<string, string>;
    readonly body: Record<string, unknown>;
    readonly formData?: FormData;
}

const realFetch = globalThis.fetch;
afterEach(() => {
    globalThis.fetch = realFetch;
});

/**
 * Replies per host for `/systemone`. A number is that HTTP status with an
 * empty body; a `Response` is sent as is; anything else is a JSON 200. Every
 * other path (the router's liveness probe) gets an empty JSON object.
 */
function hosts(replies: Record<string, unknown>): Call[] {
    const calls: Call[] = [];
    globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
        const url = String(input);
        if (!url.includes('/systemone')) return Response.json({});
        let parsedBody: Record<string, unknown>;
        let formData: FormData | undefined;
        if (init?.body instanceof FormData) {
            formData = init.body;
            const requestPart = formData.get('request');
            const text =
                typeof requestPart === 'string'
                    ? requestPart
                    : requestPart instanceof Blob
                        ? await requestPart.text()
                        : '{}';
            parsedBody = JSON.parse(text);
        } else {
            parsedBody = JSON.parse(String(init?.body));
        }
        calls.push({
            url,
            headers: Object.fromEntries(new Headers(init?.headers).entries()),
            body: parsedBody,
            ...(formData ? { formData } : {}),
        });
        if (init?.signal?.aborted) throw new DOMException('aborted', 'AbortError');
        const reply = replies[new URL(url).host];
        if (typeof reply === 'number') return new Response('', { status: reply });
        if (reply instanceof Response) return reply.clone();
        return Response.json(reply);
    }) as typeof fetch;
    return calls;
}

function model(providers: ConstructorParameters<typeof AIModel>[0]['providers']): AIModel {
    return new AIModel({ model: 'decider', retries: 0, providers });
}

describe('request shape', () => {
    test('the Ollama protocol posts to /v1/systemone with the protocol fields only', async () => {
        const calls = hosts({ 'ollama.test:11434': body() });
        const ai = new AIModel({
            model: 'decider:9b',
            retries: 0,
            defaultParameters: { keep_alive: '10m' },
            providers: [{ type: 'ollama', url: 'http://ollama.test:11434/' }],
        });
        await ai.decide({ ticket: 'I was charged twice.' }, QUESTIONS, {
            images: ['aGVsbG8='],
            extraBody: { temperature: 2 },
        });
        expect(calls).toHaveLength(1);
        expect(calls[0]!.url).toBe('http://ollama.test:11434/v1/systemone');
        expect(calls[0]!.body).toEqual({
            model: 'decider:9b',
            state: { ticket: 'I was charged twice.' },
            questions: QUESTIONS,
            images: ['aGVsbG8='],
            keep_alive: '10m',
        });
    });

    test('the OpenAI-compatible protocol posts beside its other routes, with auth and extra fields', async () => {
        const calls = hosts({ 'server.test': body() });
        const ai = model([{ type: 'openai', url: 'http://server.test', apiKey: 'k' }]);
        await ai.decide('I was charged twice.', QUESTIONS, {
            model: 'other',
            extraBody: { temperature: 2, model: 'ignored', state: 'ignored' },
        });
        expect(calls[0]!.url).toBe('http://server.test/v1/systemone');
        expect(calls[0]!.headers['authorization']).toBe('Bearer k');
        expect(calls[0]!.body).toEqual({
            temperature: 2,
            model: 'other',
            state: 'I was charged twice.',
            questions: QUESTIONS,
        });
    });

    test.each([
        ['no question', {}],
        ['a choice without options', { q: { type: 'choice', instructions: '?', criteria: {} } }],
        ['a score without levels', { q: { type: 'score', instructions: '?', criteria: [] } }],
        [
            'more levels than the protocol allows',
            { q: { type: 'score', instructions: '?', criteria: Array.from({ length: 11 }, (_, i) => `L${i}`) } },
        ],
    ])('%s is rejected before anything is sent', async (_name, questions) => {
        const calls = hosts({ 'server.test': body() });
        const ai = model([{ type: 'openai', url: 'http://server.test' }]);
        await expect(ai.decide('state', questions as never)).rejects.toThrow(/needs (1 to|at least)/);
        expect(calls).toHaveLength(0);
    });
});

describe('answers', () => {
    test('each question type keeps its own answer shape, model, endpoint and usage', async () => {
        hosts({ 'server.test': body() });
        const result = await model([{ type: 'openai', url: 'http://server.test' }]).decide('state', QUESTIONS);
        expect(result.answers.team).toEqual({
            type: 'choice',
            choice: 'billing',
            confidence: 0.9,
            probabilities: { billing: 0.9, technical: 0.06, other: 0.04 },
        });
        expect(result.answers.refund).toBe(0.97);
        expect(result.answers.urgency).toEqual({
            type: 'score',
            score: 1.5,
            confidence: 0.4,
            probabilities: [0.1, 0.3, 0.6],
        });
        expect(result.model).toBe('decider');
        expect(result.url).toBe('http://server.test/v1');
        expect(result.usage).toEqual({ inputTokens: 250, details: { input_tokens: 250, output_tokens: 0 } });
        // Compile-time contract: only the declared option ids exist.
        const winner: 'billing' | 'technical' | 'other' = result.answers.team.choice;
        const yes: number = result.answers.refund;
        expect([winner, yes]).toEqual(['billing', 0.97]);
        // @ts-expect-error not a declared option
        void result.answers.team.probabilities.sales;
    });

    test('a response without model or usage reports null and no usage', () => {
        const result = parseDecisionResponse(
            { refund: QUESTIONS.refund },
            { answers: { refund: { noul: 0.5 } } },
            'http://server.test',
        );
        expect(result.model).toBeNull();
        expect(Object.hasOwn(result, 'usage')).toBe(false);
    });

    test('Ollama probabilities rounded to four decimals are renormalised; elsewhere they are rejected', async () => {
        const rounded = { ...TEAM, probabilities: { billing: 0.6667, technical: 0.3333, other: 0.0001 } };
        hosts({ 'ollama.test:11434': body({ team: rounded }), 'server.test': body({ team: rounded }) });
        const viaOllama = await model([{ type: 'ollama', url: 'http://ollama.test:11434' }]).decide('s', QUESTIONS);
        const { probabilities } = viaOllama.answers.team;
        expect(probabilities.billing + probabilities.technical + probabilities.other).toBeCloseTo(1, 12);
        expect(probabilities.billing).toBeCloseTo(0.6667 / 1.0001, 12);
        await expect(
            model([{ type: 'openai', url: 'http://server.test' }]).decide('s', QUESTIONS),
        ).rejects.toBeInstanceOf(DecisionResponseError);
    });

    test.each([
        ['a missing answer', { team: undefined }],
        ['the wrong type', { team: { ...TEAM, type: 'noul' } }],
        ['a winner outside the options', { team: { ...TEAM, choice: 'sales' } }],
        ['a winner that is not the maximum', { team: { ...TEAM, choice: 'technical' } }],
        ['a missing option', { team: { ...TEAM, probabilities: { billing: 0.9, technical: 0.1 } } }],
        ['an extra option', { team: { ...TEAM, probabilities: { ...TEAM.probabilities, sales: 0 } } }],
        ['a negative probability', { team: { ...TEAM, probabilities: { billing: 1, technical: 0.1, other: -0.1 } } }],
        ['a distribution that does not sum to one', { team: { ...TEAM, probabilities: { billing: 0.6, technical: 0.3, other: 0.3 } } }],
        ['a confidence above one', { team: { ...TEAM, confidence: 1.1 } }],
        ['a yes/no answer that is not a probability', { refund: { type: 'noul', noul: 1.2 } }],
        ['a score outside its levels', { urgency: { ...URGENCY, score: 2.5 } }],
        ['a score with a missing level', { urgency: { ...URGENCY, probabilities: { 0: 0.4, 1: 0.6 } } }],
    ])('%s rejects the whole response', async (_name, overrides) => {
        hosts({ 'ollama.test:11434': body(overrides), 'server.test': body(overrides) });
        for (const provider of [
            { type: 'ollama', url: 'http://ollama.test:11434' },
            { type: 'openai', url: 'http://server.test' },
        ] as const) {
            await expect(model([provider]).decide('s', QUESTIONS)).rejects.toBeInstanceOf(DecisionResponseError);
        }
    });

    test('a malformed answer names the type of the question it belonged to', async () => {
        const kinds: string[] = [];
        for (const overrides of [
            { team: { ...TEAM, choice: 'sales' } },
            { urgency: { ...URGENCY, score: 9 } },
            { refund: { type: 'noul' } },
        ]) {
            hosts({ 'server.test': body(overrides) });
            const failure = await model([{ type: 'openai', url: 'http://server.test' }])
                .decide('s', QUESTIONS)
                .catch(error => error);
            kinds.push((failure as DecisionResponseError).answer);
        }
        expect(kinds).toEqual(['choice', 'score', 'noul']);
    });

    test('a call can bring its own transport', async () => {
        const calls = hosts({});
        const seen: string[] = [];
        const result = await model([{ type: 'openai', url: 'http://server.test' }]).decide('s', QUESTIONS, {
            fetch: (async (input: string | URL | Request) => {
                seen.push(String(input));
                return Response.json(body());
            }) as typeof fetch,
        });
        expect(result.answers.refund).toBe(0.97);
        expect(seen).toEqual(['http://server.test/v1/systemone']);
        expect(calls).toHaveLength(0);
    });

    test('a tie is returned as the server sent it', async () => {
        const tie = { ...TEAM, confidence: 0.25, probabilities: { billing: 0.5, technical: 0.5, other: 0 } };
        hosts({ 'server.test': body({ team: tie }) });
        const result = await model([{ type: 'openai', url: 'http://server.test' }]).decide('s', QUESTIONS);
        expect(result.answers.team.choice).toBe('billing');
        expect(result.answers.team.probabilities.technical).toBe(0.5);
    });
});

describe('failover', () => {
    const TIERS = [
        { type: 'openai', url: 'http://primary.test', priority: 0 },
        { type: 'ollama', url: 'http://standby.test:11434', model: 'small:9b', priority: 1 },
    ] as const;

    test('a lower tier is not asked while the tier above answers', async () => {
        const calls = hosts({ 'primary.test': body(), 'standby.test:11434': body({}, 'small:9b') });
        const ai = model([...TIERS]);
        for (let i = 0; i < 3; i++) expect((await ai.decide('s', QUESTIONS)).url).toBe('http://primary.test/v1');
        expect(calls.map(call => new URL(call.url).host)).toEqual(['primary.test', 'primary.test', 'primary.test']);
    });

    test('the lower tier answers an outage, with its own model, and the result says which endpoint it was', async () => {
        const calls = hosts({ 'primary.test': 503, 'standby.test:11434': body({}, 'small:9b') });
        const result = await model([...TIERS]).decide('s', QUESTIONS, { extraBody: { temperature: 2 } });
        expect(result.url).toBe('http://standby.test:11434');
        expect(result.model).toBe('small:9b');
        expect(calls.map(call => call.body['model'])).toEqual(['decider', 'small:9b']);
        expect(Object.hasOwn(calls[1]!.body, 'temperature')).toBe(false);
    });

    test('an invalid answer moves to the next provider and leaves the first one healthy', async () => {
        hosts({ 'primary.test': body({ team: { ...TEAM, choice: 'sales' } }), 'standby.test:11434': body() });
        const ai = model([...TIERS]);
        expect((await ai.decide('s', QUESTIONS)).url).toBe('http://standby.test:11434');
        expect(ai.getProviderStatus().map(status => status.healthy)).toEqual([true, true]);
    });

    test('a provider whose protocol has no decision endpoint is passed over without a call', async () => {
        const calls = hosts({ 'server.test': body() });
        const ai = model([
            { type: 'anthropic', url: 'http://messages.test', apiKey: 'k', priority: 0 },
            { type: 'openai', url: 'http://server.test', priority: 1 },
        ]);
        expect((await ai.decide('s', QUESTIONS)).url).toBe('http://server.test/v1');
        expect(calls).toHaveLength(1);
        expect(ai.getProviderStatus()[0]!.healthy).toBe(true);
        await expect(
            model([{ type: 'anthropic', url: 'http://messages.test', apiKey: 'k' }]).decide('s', QUESTIONS),
        ).rejects.toBeInstanceOf(DecisionUnsupportedError);
    });

    test('an aborted call rejects without trying another provider', async () => {
        const calls = hosts({ 'primary.test': body(), 'standby.test:11434': body() });
        const controller = new AbortController();
        controller.abort();
        const ai = model([...TIERS]);
        await expect(ai.decide('s', QUESTIONS, { signal: controller.signal })).rejects.toThrow();
        expect(calls.length).toBeLessThanOrEqual(1);
        expect(ai.getProviderStatus().map(status => status.consecutiveFailures)).toEqual([0, 0]);
    });
});

describe('context limit', () => {
    const tooLarge = () =>
        Response.json({ detail: { error_type: 'max_tokens_exceeded' } }, { status: 400 });
    const PROVIDERS = [
        { type: 'openai', url: 'http://a.test', priority: 0 },
        { type: 'ollama', url: 'http://b.test:11434', priority: 1 },
    ] as const;

    test('a request one provider finds too large still goes to the next', async () => {
        const calls = hosts({ 'a.test': tooLarge(), 'b.test:11434': body() });
        expect((await model([...PROVIDERS]).decide('s', QUESTIONS)).url).toBe('http://b.test:11434');
        expect(calls).toHaveLength(2);
    });

    test('refused for size by every provider is the context-limit error', async () => {
        hosts({
            'a.test': tooLarge(),
            'b.test:11434': Response.json(
                { error: 'request (11683 tokens) exceeds the available context size (8448 tokens), try increasing it' },
                { status: 400 },
            ),
        });
        const ai = model([...PROVIDERS]);
        // More refusals than the consecutive-failure threshold: a run of long documents.
        for (let i = 0; i < 4; i++) {
            await expect(ai.decide('s', QUESTIONS)).rejects.toBeInstanceOf(DecisionContextLimitError);
        }
        expect(ai.getProviderStatus().map(status => [status.healthy, status.consecutiveFailures])).toEqual([
            [true, 0],
            [true, 0],
        ]);
    });

    test('an outage among the refusals is reported as the outage, whatever the order', async () => {
        for (const replies of [
            { 'a.test': tooLarge(), 'b.test:11434': 503 },
            { 'a.test': 503, 'b.test:11434': tooLarge() },
        ]) {
            hosts(replies);
            const failure = await model([...PROVIDERS]).decide('s', QUESTIONS).catch(error => error);
            expect(failure).toBeInstanceOf(LLMHttpError);
            expect(failure).not.toBeInstanceOf(DecisionContextLimitError);
            expect((failure as LLMHttpError).status).toBe(503);
        }
    });

    test.each([
        [413, '', true],
        [400, '{"detail":{"error_type":"max_tokens_exceeded"}}', true],
        [400, '{"error":{"type":"max_tokens_exceeded","message":"too long"}}', true],
        [400, '{"error":"request (9000 tokens) exceeds the available context size (8448 tokens)"}', true],
        [400, '{"error":"the question and its options (791 tokens) are too large to process"}', false],
        [400, '{"error":"model does not support decisions"}', false],
        [400, 'not json', false],
        [500, '{"detail":{"error_type":"max_tokens_exceeded"}}', false],
    ])('HTTP %i %s → context limit: %p', (status, payload, expected) => {
        expect(isDecisionContextLimit(new LLMHttpError(status, payload))).toBe(expected);
    });
});

describe('failure disposition', () => {
    test('an error that states its disposition is classified by it', () => {
        expect(classifyFailure(new DecisionResponseError('bad'))).toEqual({ retry: false, cooldown: false });
        expect(classifyFailure(new DecisionUnsupportedError('anthropic'))).toEqual({
            retry: false,
            cooldown: false,
            blameless: true,
        });
        expect(classifyFailure(new DecisionContextLimitError(413, ''))).toEqual({
            retry: false,
            cooldown: false,
            blameless: true,
        });
        expect(classifyFailure(Object.assign(new Error('x'), { failover: { retry: true, cooldown: true } }))).toEqual({
            retry: true,
            cooldown: true,
        });
        // A malformed statement is ignored: the historical classification applies.
        expect(classifyFailure(Object.assign(new Error('x'), { failover: { retry: 'yes' } }))).toEqual({
            retry: true,
            cooldown: false,
        });
    });
});

describe('NInfer System One images & multipart transport', () => {
    const PNG_B64 = 'iVBORw0KGgo=';
    const JPEG_B64 = '/9j/4AAQ';
    const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    const JPEG_BYTES = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);

    test('systemone sends TypeSafe assets and TypeSafe-Danger-Zone-Images header instead of top-level images', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        await model([{ type: 'openai', url: 'http://ninfer.test', apiKey: 'k' }]).decide(
            'Inspect this screen',
            QUESTIONS,
            {
                images: [PNG_B64, `data:image/jpeg;base64,${JPEG_B64}`],
                extraBody: { images: ['legacy-ignored'] },
            },
        );
        expect(calls).toHaveLength(1);
        expect(calls[0]!.headers['typesafe-danger-zone-images']).toBe('true');
        expect(calls[0]!.headers['content-type']).toBe('application/json');
        expect(Object.hasOwn(calls[0]!.body, 'images')).toBe(false);
        expect(calls[0]!.body['state']).toBe('Inspect this screen\n\nimage-1\nimage-2');
        expect(calls[0]!.body['assets']).toEqual({
            'image-1': { type: 'image', format: 'png', data_base64: PNG_B64 },
            'image-2': { type: 'image', format: 'jpeg', data_base64: JPEG_B64 },
        });
    });

    test('named asset already referenced in state or question instructions is not duplicated', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide(
            { desktop: 'screen-1', title: 'Browser' },
            QUESTIONS,
            {
                images: [{ data: PNG_B64, reference: 'screen-1' }],
            },
        );
        expect(calls[0]!.body['state']).toEqual({ desktop: 'screen-1', title: 'Browser' });
        expect(calls[0]!.body['assets']).toEqual({
            'screen-1': { type: 'image', format: 'png', data_base64: PNG_B64 },
        });

        // Object keys stay text in NInfer, so a reference appearing only as a key must still be embedded.
        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide(
            { 'screen-1': 'no ref in value' },
            QUESTIONS,
            {
                images: [{ data: PNG_B64, reference: 'screen-1' }],
            },
        );
        expect(calls[1]!.body['state']).toEqual({ state: { 'screen-1': 'no ref in value' }, images: ['screen-1'] });
    });

    test('raw binary Uint8Array / ArrayBuffer images use multipart/form-data without Content-Type: application/json', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        await model([{ type: 'openai', url: 'http://ninfer.test', apiKey: 'k' }]).decide(
            'Screenshot',
            QUESTIONS,
            {
                images: [PNG_BYTES, JPEG_BYTES.buffer],
            },
        );
        expect(calls).toHaveLength(1);
        const call = calls[0]!;
        expect(call.formData).toBeInstanceOf(FormData);
        expect(call.headers['typesafe-danger-zone-images']).toBe('true');
        expect(call.headers['authorization']).toBe('Bearer k');
        // Content-Type must be omitted so fetch sets multipart/form-data with its boundary.
        expect(call.headers['content-type']).toBeUndefined();
        expect(Object.hasOwn(call.body, 'images')).toBe(false);
        expect(call.body['state']).toBe('Screenshot\n\nimage-1\nimage-2');
        expect(call.body['assets']).toEqual({
            'image-1': { type: 'image', format: 'png', part: 'image-1' },
            'image-2': { type: 'image', format: 'jpg', part: 'image-2' },
        });

        const part1 = call.formData!.get('image-1') as Blob;
        const part2 = call.formData!.get('image-2') as Blob;
        expect(part1.type).toBe('image/png');
        expect(new Uint8Array(await part1.arrayBuffer())).toEqual(PNG_BYTES);
        expect(part2.type).toBe('image/jpeg');
        expect(new Uint8Array(await part2.arrayBuffer())).toEqual(JPEG_BYTES);
    });

    test('multipart avoids colliding with the reserved "request" part name', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('See request', QUESTIONS, {
            images: [{ data: PNG_BYTES, reference: 'request' }],
        });
        expect(calls[0]!.formData).toBeInstanceOf(FormData);
        expect(calls[0]!.body['assets']).toEqual({
            request: { type: 'image', format: 'png', part: 'asset-1' },
        });
        const uploaded = calls[0]!.formData!.get('asset-1') as Blob;
        expect(new Uint8Array(await uploaded.arrayBuffer())).toEqual(PNG_BYTES);
    });

    test('imageTransport forces json or multipart explicitly', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('JSON bytes', QUESTIONS, {
            images: [PNG_BYTES],
            imageTransport: 'json',
        });
        expect(calls[0]!.formData).toBeUndefined();
        expect(calls[0]!.body['assets']).toEqual({
            'image-1': { type: 'image', format: 'png', data_base64: Buffer.from(PNG_BYTES).toString('base64') },
        });

        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('Multipart b64', QUESTIONS, {
            images: [PNG_B64],
            imageTransport: 'multipart',
        });
        expect(calls[1]!.formData).toBeInstanceOf(FormData);
        const part = calls[1]!.formData!.get('image-1') as Blob;
        expect(new Uint8Array(await part.arrayBuffer())).toEqual(new Uint8Array(Buffer.from(PNG_B64, 'base64')));
    });

    test('Ollama still receives plain base64 strings when given binary Uint8Array images', async () => {
        const calls = hosts({ 'ollama.test:11434': body() });
        await model([{ type: 'ollama', url: 'http://ollama.test:11434' }]).decide('state', QUESTIONS, {
            images: [PNG_BYTES],
        });
        expect(calls[0]!.body['images']).toEqual([Buffer.from(PNG_BYTES).toString('base64')]);
    });

    test('duplicate or empty image asset references reject before sending', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        const ai = model([{ type: 'openai', url: 'http://ninfer.test' }]);
        await expect(
            ai.decide('state', QUESTIONS, {
                images: [
                    { data: PNG_B64, reference: 'dup' },
                    { data: JPEG_B64, reference: 'dup' },
                ],
            }),
        ).rejects.toThrow(/Duplicate image asset reference/);
        await expect(
            ai.decide('state', QUESTIONS, { images: [{ data: PNG_B64, reference: '   ' }] }),
        ).rejects.toThrow(/must not be empty/);
        expect(calls).toHaveLength(0);
    });
});

describe('box questions, policy, and X-Prompt-Cache-Key', () => {
    const BOX_QUESTIONS = {
        submit: { type: 'box', target: 'the blue Submit button' },
        close: { type: 'box', instructions: 'the window close X icon' },
        main: { type: 'box' },
    } as const;

    const BOX_REPLY = {
        model: 'qwen4-35b',
        answers: {
            submit: { type: 'box', box: { top: 0.4, bottom: 0.5, left: 0.25, right: 0.35 }, confidence: 0.91 },
            close: { type: 'box', box: { top: 0.01, bottom: 0.04, left: 0.96, right: 0.99 }, confidence: null },
            main: { type: 'box', box: { top: 0.125, bottom: 0.875, left: 0.1, right: 0.9 }, confidence: 0.5 },
        },
        usage: { input_tokens: 1800, output_tokens: 0, vision_tokens: 1620 },
    };

    test('serializes box questions (mapping target -> instructions), policy, readout, boxConfidence, and X-Prompt-Cache-Key', async () => {
        const calls = hosts({ 'ninfer.test': BOX_REPLY });
        const result = await model([{ type: 'openai', url: 'http://ninfer.test', apiKey: 'k' }]).decide(
            'Desktop frame screen-1',
            BOX_QUESTIONS,
            {
                images: [{ data: 'iVBORw0KGgo=', reference: 'screen-1' }],
                readout: 'single',
                boxConfidence: 'greedy_path',
                promptCacheKey: 'desktop-voice-frame-7',
                temperature: 0.5,
                policy: { reasoningBudget: 0, escalateEntropy: 0.4, answerWeight: 0.75 },
            },
        );

        expect(calls).toHaveLength(1);
        const call = calls[0]!;
        expect(call.headers['typesafe-danger-zone-images']).toBe('true');
        expect(call.headers['x-prompt-cache-key']).toBe('desktop-voice-frame-7');
        expect(call.body).toEqual({
            model: 'decider',
            state: 'Desktop frame screen-1',
            temperature: 0.5,
            questions: {
                submit: { type: 'box', instructions: 'the blue Submit button' },
                close: { type: 'box', instructions: 'the window close X icon' },
                main: { type: 'box' },
            },
            assets: {
                'screen-1': { type: 'image', format: 'png', data_base64: 'iVBORw0KGgo=' },
            },
            policy: {
                readout: 'single',
                box_confidence: 'greedy_path',
                reasoning_budget: 0,
                escalate_entropy: 0.4,
                answer_weight: 0.75,
            },
        });

        expect(result.answers.submit).toEqual({
            type: 'box',
            box: { top: 0.4, bottom: 0.5, left: 0.25, right: 0.35 },
            bbox2d: [250, 400, 350, 500],
            confidence: 0.91,
        });
        expect(result.answers.close).toEqual({
            type: 'box',
            box: { top: 0.01, bottom: 0.04, left: 0.96, right: 0.99 },
            bbox2d: [960, 10, 990, 40],
            confidence: null,
        });
        expect(result.answers.main.bbox2d).toEqual([100, 125, 900, 875]);
        // Compile-time check: confidence is nullable, bbox2d is a 4-tuple.
        const conf: number | null = result.answers.close.confidence;
        const [x1, y1, x2, y2]: readonly [number, number, number, number] = result.answers.submit.bbox2d;
        expect([conf, x1, y1, x2, y2]).toEqual([null, 250, 400, 350, 500]);
    });

    test.each(['tree', 'greedy_path', 'none'] as const)(
        'boxConfidence=%s maps to policy.box_confidence without adding extra keys',
        async mode => {
            const calls = hosts({ 'ninfer.test': BOX_REPLY });
            await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('screen-1', BOX_QUESTIONS, {
                images: [{ data: 'iVBORw0KGgo=', reference: 'screen-1' }],
                boxConfidence: mode,
            });
            expect(calls[0]!.body['policy']).toEqual({ box_confidence: mode });
        },
    );

    test('policy and readout merge with extraBody.policy with typed options winning; empty policy is omitted', async () => {
        const calls = hosts({ 'ninfer.test': body() });
        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('text', QUESTIONS, {
            readout: 'single',
            extraBody: { policy: { readout: 'averaged', reasoning_budget: 128 }, temperature: 2 },
            temperature: 0.8,
            promptCacheKey: '   ',
        });
        expect(calls[0]!.body['policy']).toEqual({ readout: 'single', reasoning_budget: 128 });
        expect(calls[0]!.body['temperature']).toBe(0.8);
        expect(calls[0]!.headers['x-prompt-cache-key']).toBeUndefined();

        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('text', QUESTIONS);
        expect(Object.hasOwn(calls[1]!.body, 'policy')).toBe(false);
    });

    test('box questions set TypeSafe-Danger-Zone-Images even when assets come from extraBody', async () => {
        const calls = hosts({ 'ninfer.test': BOX_REPLY });
        await model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('img', BOX_QUESTIONS, {
            extraBody: { assets: { img: { type: 'image', format: 'png', data_base64: 'iVBORw0KGgo=' } } },
        });
        expect(calls[0]!.headers['typesafe-danger-zone-images']).toBe('true');
    });

    test('more than 64 box questions is rejected before anything is sent', async () => {
        const calls = hosts({ 'ninfer.test': BOX_REPLY });
        const tooMany = Object.fromEntries(
            Array.from({ length: 65 }, (_, i) => [`b${i}`, { type: 'box' as const, target: `item ${i}` }]),
        );
        await expect(model([{ type: 'openai', url: 'http://ninfer.test' }]).decide('s', tooMany)).rejects.toThrow(
            /at most 64 box questions/,
        );
        expect(calls).toHaveLength(0);
    });

    test.each([
        ['missing box object', { type: 'box', confidence: 0.5 }],
        ['wrong answer type', { type: 'noul', box: { top: 0.1, bottom: 0.2, left: 0.1, right: 0.2 }, confidence: 0.5 }],
        ['left >= right', { type: 'box', box: { top: 0.1, bottom: 0.2, left: 0.5, right: 0.5 }, confidence: 0.5 }],
        ['top >= bottom', { type: 'box', box: { top: 0.6, bottom: 0.2, left: 0.1, right: 0.5 }, confidence: 0.5 }],
        ['out-of-range edge', { type: 'box', box: { top: -0.1, bottom: 0.2, left: 0.1, right: 0.5 }, confidence: 0.5 }],
        ['edge > 1', { type: 'box', box: { top: 0.1, bottom: 1.01, left: 0.1, right: 0.5 }, confidence: 0.5 }],
        ['confidence > 1', { type: 'box', box: { top: 0.1, bottom: 0.2, left: 0.1, right: 0.5 }, confidence: 1.2 }],
        ['confidence undefined', { type: 'box', box: { top: 0.1, bottom: 0.2, left: 0.1, right: 0.5 } }],
    ])('malformed box answer (%s) throws DecisionResponseError with answer="box"', (_label, badAnswer) => {
        const err = (() => {
            try {
                parseDecisionResponse(
                    { b: { type: 'box', target: 'x' } },
                    { answers: { b: badAnswer } },
                    'http://ninfer.test',
                );
                return null;
            } catch (caught) {
                return caught;
            }
        })();
        expect(err).toBeInstanceOf(DecisionResponseError);
        expect((err as DecisionResponseError).answer).toBe('box');
    });

    test('toSystemOneResponse round-trips box answers including confidence: null', () => {
        const parsed = parseDecisionResponse(BOX_QUESTIONS, BOX_REPLY, 'http://ninfer.test');
        expect(toSystemOneResponse(BOX_QUESTIONS, parsed)).toEqual(BOX_REPLY);
    });
});
