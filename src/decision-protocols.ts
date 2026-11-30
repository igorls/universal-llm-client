/**
 * Universal LLM Client — other vendors' decision APIs
 *
 * The library's decision shape is the System One protocol (decision.ts):
 * named `noul`, `choice` and `score` questions about one state, answered with
 * probabilities. OpenAI's Decisions API (`POST /v1/decisions`) and Gemini's
 * (`POST /v1beta/decisions`) answer the same three kinds of question with
 * their own wire formats. The adapters here translate a request to each wire
 * format and the answer back to System One's, which `parseDecisionResponse`
 * then validates. The same questions therefore get the same answer shapes,
 * whichever API serves them.
 *
 * | System One | OpenAI Decisions                   | Gemini Decisions                        |
 * | ---------- | ---------------------------------- | --------------------------------------- |
 * | `state`    | `input` (text, `input_json`)       | `input` (text; JSON is sent as text)    |
 * | `noul`     | `predicate` (criteria in the text) | `noul` (`true_`/`false_description`)    |
 * | `choice`   | `choices: [{ value, description }]`| `criteria: { id: description }`         |
 * | `score`    | `levels: [{ label }]`              | `criteria: [description]`               |
 * | answers    | array, in question order           | object keyed by question id             |
 *
 * Zero dependencies — pure TypeScript.
 */

import {
    DecisionResponseError,
    parseDecisionResponse,
    toSystemOneResponse,
    type DecisionQuestion,
    type DecisionQuestions,
    type DecisionResult,
    type DecisionState,
} from './decision.js';

/**
 * The decision API a client speaks. `systemone` is `POST /v1/systemone` as
 * NInfer and Ollama serve it, `typesafe` is the same protocol at TypeSafe
 * (Jev), which takes images as `assets`, `openai` is OpenAI's
 * `POST /v1/decisions`, and `gemini` is Gemini's `POST /v1beta/decisions`.
 */
export type DecisionApi = 'systemone' | 'typesafe' | 'openai' | 'gemini';

export const TYPESAFE_URL = 'https://api.typesafe.ai';

function hostOf(url: string): string | null {
    try {
        return new URL(url).hostname;
    } catch {
        return null;
    }
}

/**
 * The decision API a server speaks: the one place that decides. The vendors'
 * own hosts speak their own API (`api.openai.com`, `api.typesafe.ai`,
 * `generativelanguage.googleapis.com`), as does a `google`/`gemini`/`typesafe`
 * provider kind; every other server (NInfer, Ollama, any OpenAI-compatible
 * server) speaks System One.
 */
export function decisionApiFor(url: string, provider?: string): DecisionApi {
    const kind = provider?.trim().toLowerCase();
    const host = hostOf(url);
    if (kind === 'google' || kind === 'gemini' || host === 'generativelanguage.googleapis.com') return 'gemini';
    if (kind === 'typesafe' || host === 'api.typesafe.ai') return 'typesafe';
    if (host === 'api.openai.com') return 'openai';
    return 'systemone';
}

/** OpenAI's own API host serves the Decisions API; an OpenAI-compatible server serves System One. */
export function defaultOpenAIDecisionApi(url: string): 'systemone' | 'openai' {
    return decisionApiFor(url) === 'openai' ? 'openai' : 'systemone';
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/** The MIME type of a base64 image, read from its first bytes. */
export function base64ImageMime(base64: string): string {
    if (base64.startsWith('/9j/')) return 'image/jpeg';
    if (base64.startsWith('R0lGOD')) return 'image/gif';
    if (base64.startsWith('UklGR')) return 'image/webp';
    return 'image/png';
}

/** A state that is not text, as text: both APIs read JSON from a string. */
function stateText(state: DecisionState): string {
    return typeof state === 'string' ? state : JSON.stringify(state);
}

/** A yes/no question's criteria, written into the question for an API that has no field for them. */
function withCriteria(question: Extract<DecisionQuestion, { type: 'noul' }>): string {
    return question.criteria
        ? `${question.instructions}\nYes: ${question.criteria.true}\nNo: ${question.criteria.false}`
        : question.instructions;
}

// ============================================================================
// TypeSafe (System One with assets)
// ============================================================================

/**
 * A System One request as TypeSafe takes it. The protocol is the same; images
 * travel as `assets`, each named by a placeholder that must appear in the
 * state, so the placeholders are added to it. Requests with images also need
 * {@link TYPESAFE_IMAGES_HEADER}.
 */
export function typesafeDecisionRequest(
    model: string,
    state: DecisionState,
    questions: DecisionQuestions,
    images: readonly string[] = [],
): Record<string, unknown> {
    if (images.length === 0) return { model, state, questions };
    const names = images.map((_, index) => `image-${index + 1}`);
    const assets = Object.fromEntries(
        images.map((data, index) => [
            names[index],
            { type: 'image', format: base64ImageMime(data) === 'image/jpeg' ? 'jpg' : 'png', data_base64: data },
        ]),
    );
    const withImages =
        typeof state === 'string'
            ? `${state}\n\n${names.join('\n')}`
            : { state, images: names };
    return { model, state: withImages, questions, assets };
}

/** Sent with a TypeSafe request that carries images. */
export const TYPESAFE_IMAGES_HEADER = { 'TypeSafe-Danger-Zone-Images': 'true' } as const;

// ============================================================================
// OpenAI Decisions
// ============================================================================

export function openAIDecisionRequest(
    model: string,
    state: DecisionState,
    questions: DecisionQuestions,
    images: readonly string[] = [],
): Record<string, unknown> {
    // `input_json` takes an object or a list of objects; anything else goes as text.
    const json =
        isRecord(state) || (Array.isArray(state) && state.length > 0 && state.every(isRecord));
    const content = [
        json ? { type: 'input_json', data: state } : { type: 'input_text', text: stateText(state) },
        ...images.map(image => ({
            type: 'input_image',
            image_url: `data:${base64ImageMime(image)};base64,${image}`,
        })),
    ];
    return {
        model,
        input: typeof state === 'string' && images.length === 0 ? state : [{ role: 'user', content }],
        questions: Object.entries(questions).map(([name, question]) => {
            if (question.type === 'choice') {
                return {
                    type: 'choice',
                    name,
                    instructions: question.instructions,
                    choices: Object.entries(question.criteria).map(([value, description]) =>
                        description == null ? { value } : { value, description },
                    ),
                };
            }
            if (question.type === 'score') {
                return {
                    type: 'score',
                    name,
                    instructions: question.instructions,
                    levels: question.criteria.map(label => ({ label })),
                };
            }
            return { type: 'predicate', name, instructions: withCriteria(question) };
        }),
    };
}

/**
 * An OpenAI Decisions response, validated as System One answers. Answers come
 * back in question order; a `refusal` for any question rejects the response,
 * since a decision is never half-returned.
 */
export function parseOpenAIDecisionResponse<const Questions extends DecisionQuestions>(
    questions: Questions,
    body: unknown,
    url: string,
): DecisionResult<Questions> {
    const list = isRecord(body) && Array.isArray(body['answers']) ? body['answers'] : [];
    const answers: Record<string, unknown> = {};
    Object.entries(questions).forEach(([id, question], index) => {
        const named = list.find(item => isRecord(item) && item['name'] === id);
        const answer = named ?? list[index];
        if (!isRecord(answer)) return;
        if (answer['type'] === 'refusal') {
            throw new DecisionResponseError(question.type, `The server declined to answer "${id}"`);
        }
        const byValue = (key: string) =>
            Object.fromEntries(
                (Array.isArray(answer['probabilities']) ? answer['probabilities'] : [])
                    .filter(isRecord)
                    .map(entry => [String(entry[key]), entry['probability']]),
            );
        if (question.type === 'choice' && answer['type'] === 'choice') {
            answers[id] = {
                type: 'choice',
                choice: String(answer['choice']),
                confidence: answer['confidence'],
                probabilities: byValue('value'),
            };
        } else if (question.type === 'score' && answer['type'] === 'score') {
            answers[id] = {
                type: 'score',
                score: answer['score'],
                confidence: answer['confidence'],
                probabilities: byValue('value'),
            };
        } else if (question.type === 'noul' && answer['type'] === 'predicate') {
            answers[id] = { type: 'noul', noul: answer['probability'] };
        }
    });
    return parseDecisionResponse(
        questions,
        { answers, model: isRecord(body) ? body['model'] : undefined, usage: isRecord(body) ? body['usage'] : undefined },
        url,
        { roundedProbabilities: true },
    );
}

// ============================================================================
// Gemini Decisions
// ============================================================================

/** Gemini's decision API base; `result.url` reports it, as other providers report theirs. */
export const GEMINI_DECISIONS_BASE = 'https://generativelanguage.googleapis.com/v1beta';
export const GEMINI_DECISIONS_URL = `${GEMINI_DECISIONS_BASE}/decisions`;

export function geminiDecisionRequest(
    model: string,
    state: DecisionState,
    questions: DecisionQuestions,
    images: readonly string[] = [],
): Record<string, unknown> {
    const text = stateText(state);
    return {
        model,
        input:
            images.length === 0
                ? text
                : [
                    { type: 'text', text },
                    ...images.map(data => ({ type: 'image', data, mime_type: base64ImageMime(data) })),
                ],
        questions: Object.fromEntries(
            Object.entries(questions).map(([id, question]) => {
                if (question.type === 'choice') {
                    // An empty description lets the option id describe itself.
                    const criteria = Object.fromEntries(
                        Object.entries(question.criteria).map(([option, description]) => [option, description ?? '']),
                    );
                    return [id, { type: 'choice', instructions: question.instructions, criteria }];
                }
                if (question.type === 'score') {
                    return [id, { type: 'score', instructions: question.instructions, criteria: question.criteria }];
                }
                return [
                    id,
                    {
                        type: 'noul',
                        instructions: question.instructions,
                        ...(question.criteria
                            ? {
                                criteria: {
                                    true_description: question.criteria.true,
                                    false_description: question.criteria.false,
                                },
                            }
                            : {}),
                    },
                ];
            }),
        ),
    };
}

/**
 * A Gemini Decisions response, validated as System One answers. Its answers
 * already have System One's shape; it names no model, so the requested one is
 * reported, and its usage block names input tokens `total_input_tokens`.
 */
export function parseGeminiDecisionResponse<const Questions extends DecisionQuestions>(
    questions: Questions,
    body: unknown,
    url: string,
    requestedModel: string,
): DecisionResult<Questions> {
    const usage = isRecord(body) && isRecord(body['usage']) ? body['usage'] : null;
    const inputTokens = usage?.['total_input_tokens'];
    return parseDecisionResponse(
        questions,
        {
            answers: isRecord(body) ? body['answers'] : undefined,
            model: isRecord(body) && typeof body['model'] === 'string' ? body['model'] : requestedModel,
            ...(usage && typeof inputTokens === 'number' ? { usage: { ...usage, input_tokens: inputTokens } } : {}),
        },
        url,
        { roundedProbabilities: true },
    );
}

// ============================================================================
// Serving System One from another API (proxies)
// ============================================================================

/** How a proxy forwards one System One request to a server, and reads the answer back. */
export interface SystemOneTranslation {
    /** Path to post to, beside the server's base URL (the URL without any `/v1`). */
    readonly path: string;
    readonly body: Record<string, unknown>;
    /** Headers this API needs beyond content type and auth. */
    readonly headers: Readonly<Record<string, string>>;
    /** How the server takes its key: `Authorization: Bearer`, or Gemini's `x-goog-api-key`. */
    readonly auth: 'bearer' | 'x-goog-api-key';
    /**
     * The server's answer as the System One reply the caller expects. Validated
     * like a client would: a refusal or a malformed answer throws.
     */
    readonly reply: (json: unknown) => Record<string, unknown>;
}

/**
 * A System One request body (`POST /v1/systemone`: `model`, `state`,
 * `questions`, optional `images` and NInfer's extensions) as `api` takes it.
 * NInfer's extensions (`policy`, `temperature`) go only to a System One
 * server; the vendors have no counterpart and never see them.
 */
export function translateSystemOneRequest(
    api: DecisionApi,
    body: Readonly<Record<string, unknown>>,
    model: string,
): SystemOneTranslation {
    const questions = (isRecord(body['questions']) ? body['questions'] : {}) as DecisionQuestions;
    const state = (body['state'] ?? '') as DecisionState;
    const images = Array.isArray(body['images'])
        ? (body['images'] as unknown[]).filter((image): image is string => typeof image === 'string')
        : [];
    if (api === 'openai') {
        return {
            path: '/v1/decisions',
            body: openAIDecisionRequest(model, state, questions, images),
            headers: {},
            auth: 'bearer',
            reply: json => toSystemOneResponse(questions, parseOpenAIDecisionResponse(questions, json, '')),
        };
    }
    if (api === 'gemini') {
        return {
            path: '/v1beta/decisions',
            body: geminiDecisionRequest(model, state, questions, images),
            headers: {},
            auth: 'x-goog-api-key',
            reply: json => toSystemOneResponse(questions, parseGeminiDecisionResponse(questions, json, '', model)),
        };
    }
    if (api === 'typesafe') {
        return {
            path: '/v1/systemone',
            body: typesafeDecisionRequest(model, state, questions, images),
            headers: images.length ? { ...TYPESAFE_IMAGES_HEADER } : {},
            auth: 'bearer',
            reply: json => toSystemOneResponse(questions, parseDecisionResponse(questions, json, '')),
        };
    }
    return {
        path: '/v1/systemone',
        body: { ...body, model },
        headers: {},
        auth: 'bearer',
        reply: json => (isRecord(json) ? json : {}),
    };
}
