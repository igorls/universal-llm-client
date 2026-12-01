/**
 * The model on the wire: a per-call `ChatOptions.model` wins, the client's own
 * model is the default, and a request with neither is refused before it is sent.
 */
import { afterEach, beforeEach, describe, expect, mock, test } from 'bun:test';
import { OpenAICompatibleClient } from '../../providers/openai.js';
import { AIModelApiType } from '../../interfaces.js';
import { requestModel } from '../../request-model.js';

const RESPONSE = {
    id: 'r',
    object: 'chat.completion',
    created: 1700000000,
    model: 'm',
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
};

describe('requestModel', () => {
    test('per-call wins, own is the default, neither is refused', () => {
        expect(requestModel('own', 'per-call', 'x')).toBe('per-call');
        expect(requestModel('own', undefined, 'x')).toBe('own');
        expect(requestModel('', ' per-call ', 'x')).toBe('per-call');
        expect(() => requestModel('', '', 'http://host/v1')).toThrow('No model selected for http://host/v1');
    });
});

describe('OpenAICompatibleClient model on the wire', () => {
    let originalFetch: typeof globalThis.fetch;
    let sent: Record<string, unknown>[] = [];
    beforeEach(() => {
        originalFetch = globalThis.fetch;
        sent = [];
        globalThis.fetch = mock(async (_input: string | URL | Request, init?: RequestInit) => {
            if (String(_input instanceof Request ? _input.url : _input).endsWith('/chat/completions')) {
                sent.push(JSON.parse(String(init?.body ?? '{}')));
            }
            return new Response(JSON.stringify(RESPONSE), { status: 200, headers: { 'content-type': 'application/json' } });
        }) as unknown as typeof globalThis.fetch;
    });
    afterEach(() => {
        globalThis.fetch = originalFetch;
    });

    const client = (model: string) =>
        new OpenAICompatibleClient({ model, url: 'http://127.0.0.1:9/v1', apiType: AIModelApiType.OpenAI });

    test('a client built without a model sends the model the call names', async () => {
        await client('').chat([{ role: 'user', content: 'hi' }], { model: 'served-model' });
        expect(sent[0]?.['model']).toBe('served-model');
    });

    test('a per-call model overrides the client model', async () => {
        await client('own-model').chat([{ role: 'user', content: 'hi' }], { model: 'other-model' });
        expect(sent[0]?.['model']).toBe('other-model');
    });

    test('no model anywhere fails before any request is sent', async () => {
        await expect(client('').chat([{ role: 'user', content: 'hi' }])).rejects.toThrow('No model selected');
        expect(sent.length).toBe(0);
    });
});
