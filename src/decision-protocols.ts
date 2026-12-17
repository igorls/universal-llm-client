/**
 * Universal LLM Client — decision protocol adapters
 *
 * The library's decision shape is the System One protocol (decision.ts):
 * named `noul`, `choice`, `score` and `box` questions about one state,
 * answered with probabilities (or grounded bounding boxes). NInfer and
 * TypeSafe (Jev) speak System One with image `assets` (JSON base64 or
 * multipart binary); OpenAI's Decisions API (`POST /v1/decisions`) and
 * Gemini's (`POST /v1beta/decisions`) answer `noul`, `choice` and `score`
 * with their own wire formats. The adapters here translate requests to each
 * wire format and answers back to System One's, which `parseDecisionResponse`
 * then validates.
 *
 * | System One | OpenAI Decisions                   | Gemini Decisions                        |
 * | ---------- | ---------------------------------- | --------------------------------------- |
 * | `state`    | `input` (text, `input_json`)       | `input` (text; JSON is sent as text)    |
 * | `noul`     | `predicate` (criteria in the text) | `noul` (`true_`/`false_description`)    |
 * | `choice`   | `choices: [{ value, description }]`| `criteria: { id: description }`         |
 * | `score`    | `levels: [{ label }]`              | `criteria: [description]`               |
 * | `box`      | unsupported (`DecisionUnsupported`) | unsupported (`DecisionUnsupported`)    |
 * | answers    | array, in question order           | object keyed by question id             |
 *
 * Zero dependencies — pure TypeScript.
 */

import {
    DecisionResponseError,
    DecisionUnsupportedError,
    hasBoxQuestions,
    parseDecisionResponse,
    toSystemOneResponse,
    type DecisionBoxConfidence,
    type DecisionImage,
    type DecisionImageAsset,
    type DecisionImageFormat,
    type DecisionImageTransport,
    type DecisionPolicy,
    type DecisionQuestion,
    type DecisionQuestions,
    type DecisionReadout,
    type DecisionResult,
    type DecisionState,
} from './decision.js';

/**
 * The decision API a client speaks. `systemone` is `POST /v1/systemone` as
 * NInfer and Ollama serve it, `typesafe` is the same protocol at TypeSafe
 * (Jev), `openai` is OpenAI's `POST /v1/decisions`, and `gemini` is Gemini's
 * `POST /v1beta/decisions`.
 */
export type DecisionApi = 'systemone' | 'typesafe' | 'openai' | 'gemini';

export const TYPESAFE_URL = 'https://api.typesafe.ai';

/** Sent with a System One / TypeSafe request that carries image assets or `box` questions. */
export const TYPESAFE_IMAGES_HEADER = { 'TypeSafe-Danger-Zone-Images': 'true' } as const;

/** Optional prompt-cache key header for NInfer System One requests (truncated to 64 bytes server-side). */
export const PROMPT_CACHE_KEY_HEADER = 'X-Prompt-Cache-Key';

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

// ============================================================================
// Image normalisation (base64, data URI, raw PNG/JPEG bytes, named assets)
// ============================================================================

const DATA_URI_IMAGE_RE = /^data:image\/([a-z0-9.+-]+);base64,([\s\S]*)$/i;

/** The MIME type of a base64 image, read from its first bytes. */
export function base64ImageMime(base64: string): string {
    const stripped = stripDataUri(base64);
    if (stripped.mime) return stripped.mime;
    if (stripped.base64.startsWith('/9j/')) return 'image/jpeg';
    if (stripped.base64.startsWith('R0lGOD')) return 'image/gif';
    if (stripped.base64.startsWith('UklGR')) return 'image/webp';
    return 'image/png';
}

function stripDataUri(input: string): { base64: string; mime?: string; format?: DecisionImageFormat } {
    const match = DATA_URI_IMAGE_RE.exec(input.trim());
    if (!match) return { base64: input };
    const subtype = match[1]!.toLowerCase();
    const base64 = match[2]!.trim();
    const mime = subtype === 'jpg' ? 'image/jpeg' : `image/${subtype}`;
    const format: DecisionImageFormat | undefined =
        subtype === 'png'
            ? 'png'
            : subtype === 'jpg'
                ? 'jpg'
                : subtype === 'jpeg'
                    ? 'jpeg'
                    : undefined;
    return { base64, mime, ...(format ? { format } : {}) };
}

function detectImageFormatFromBytes(bytes: Uint8Array): DecisionImageFormat {
    if (bytes.length >= 4 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
        return 'png';
    }
    if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
        return 'jpg';
    }
    return 'png';
}

function formatToMime(format: DecisionImageFormat): string {
    return format === 'png' ? 'image/png' : 'image/jpeg';
}

function formatToExtension(format: DecisionImageFormat): string {
    return format === 'png' ? 'png' : 'jpg';
}

function bytesToBase64(bytes: Uint8Array): string {
    // Chunked conversion avoids call-stack limits on large images across Node, Bun, and browsers.
    let binary = '';
    const chunkSize = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += chunkSize) {
        const chunk = bytes.subarray(offset, offset + chunkSize);
        binary += String.fromCharCode(...chunk);
    }
    return btoa(binary);
}

function base64ToBytes(base64: string): Uint8Array<ArrayBuffer> {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
}

function toArrayBufferBytes(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    return copy;
}

function isImageAsset(image: DecisionImage): image is DecisionImageAsset {
    return (
        typeof image === 'object'
        && image !== null
        && !(image instanceof Uint8Array)
        && !(image instanceof ArrayBuffer)
        && 'data' in image
    );
}

interface NormalizedDecisionImage {
    readonly reference: string;
    readonly format: DecisionImageFormat;
    readonly mime: string;
    readonly isBinary: boolean;
    readonly base64?: string;
    readonly bytes?: Uint8Array;
}

function normalizeDecisionImages(images: readonly DecisionImage[]): NormalizedDecisionImage[] {
    if (images.length === 0) return [];
    const explicitRefs = new Set<string>();
    for (const image of images) {
        if (!isImageAsset(image) || image.reference === undefined) continue;
        const ref = image.reference.trim();
        if (!ref) throw new Error('Image asset reference must not be empty');
        if (explicitRefs.has(ref)) throw new Error(`Duplicate image asset reference "${ref}"`);
        explicitRefs.add(ref);
    }

    const usedRefs = new Set<string>(explicitRefs);
    const allocateDefaultRef = (index: number): string => {
        let n = index + 1;
        while (usedRefs.has(`image-${n}`)) n++;
        const ref = `image-${n}`;
        usedRefs.add(ref);
        return ref;
    };

    return images.map((image, index) => {
        if (typeof image === 'string') {
            const stripped = stripDataUri(image);
            const mime = stripped.mime ?? base64ImageMime(stripped.base64);
            const format: DecisionImageFormat = stripped.format ?? (mime === 'image/jpeg' ? 'jpg' : 'png');
            return {
                reference: allocateDefaultRef(index),
                format,
                mime,
                isBinary: false,
                base64: stripped.base64,
            };
        }
        if (image instanceof Uint8Array || image instanceof ArrayBuffer) {
            const bytes = image instanceof Uint8Array ? image : new Uint8Array(image);
            const format = detectImageFormatFromBytes(bytes);
            return {
                reference: allocateDefaultRef(index),
                format,
                mime: formatToMime(format),
                isBinary: true,
                bytes,
            };
        }
        const reference = image.reference !== undefined ? image.reference.trim() : allocateDefaultRef(index);
        if (typeof image.data === 'string') {
            const stripped = stripDataUri(image.data);
            const detectedMime = stripped.mime ?? base64ImageMime(stripped.base64);
            const format: DecisionImageFormat =
                image.format ?? stripped.format ?? (detectedMime === 'image/jpeg' ? 'jpg' : 'png');
            const mime = image.format ? formatToMime(image.format) : detectedMime;
            return {
                reference,
                format,
                mime,
                isBinary: false,
                base64: stripped.base64,
            };
        }
        const bytes = image.data instanceof Uint8Array ? image.data : new Uint8Array(image.data);
        const format = image.format ?? detectImageFormatFromBytes(bytes);
        return {
            reference,
            format,
            mime: formatToMime(format),
            isBinary: true,
            bytes,
        };
    });
}

/** Normalise any {@link DecisionImage} to plain base64 (no `data:` prefix) plus MIME/format metadata. */
export function decisionImageToBase64(image: DecisionImage): {
    readonly base64: string;
    readonly mime: string;
    readonly format: DecisionImageFormat;
} {
    const normalized = normalizeDecisionImages([image])[0]!;
    return {
        base64: normalized.base64 ?? bytesToBase64(normalized.bytes!),
        mime: normalized.mime,
        format: normalized.format,
    };
}

/** A state that is not text, as text: OpenAI and Gemini read JSON from a string. */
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
// System One / TypeSafe (JSON assets + multipart binary + policy + headers)
// ============================================================================

/**
 * Serialise decision questions to the System One / TypeSafe wire shape.
 * Maps `box.target` to `instructions` (dropping `target` so strict servers
 * never reject an unknown question field).
 */
export function serializeSystemOneQuestions(
    questions: DecisionQuestions,
): Record<string, Record<string, unknown>> {
    return Object.fromEntries(
        Object.entries(questions).map(([id, question]) => {
            if (question.type === 'box') {
                const instructions = question.instructions ?? question.target;
                return [id, instructions !== undefined ? { type: 'box', instructions } : { type: 'box' }];
            }
            return [id, question as unknown as Record<string, unknown>];
        }),
    );
}

function containsReferenceInValue(value: unknown, ref: string): boolean {
    if (typeof value === 'string') return value.includes(ref);
    if (Array.isArray(value)) return value.some(item => containsReferenceInValue(item, ref));
    if (isRecord(value)) {
        // Object keys stay text in NInfer's ContentReader; only string values expand asset references.
        return Object.values(value).some(entry => containsReferenceInValue(entry, ref));
    }
    return false;
}

function containsReferenceInQuestions(
    questions: Record<string, Record<string, unknown>>,
    ref: string,
): boolean {
    for (const question of Object.values(questions)) {
        if (typeof question['instructions'] === 'string' && question['instructions'].includes(ref)) {
            return true;
        }
        const criteria = question['criteria'];
        if (Array.isArray(criteria)) {
            if (criteria.some(item => typeof item === 'string' && item.includes(ref))) return true;
        } else if (isRecord(criteria)) {
            if (Object.values(criteria).some(item => typeof item === 'string' && item.includes(ref))) return true;
        }
    }
    return false;
}

function embedMissingImageReferences(
    state: DecisionState,
    serializedQuestions: Record<string, Record<string, unknown>>,
    refs: readonly string[],
): DecisionState {
    if (refs.length === 0) return state;
    const missing = refs.filter(
        ref => !containsReferenceInValue(state, ref) && !containsReferenceInQuestions(serializedQuestions, ref),
    );
    if (missing.length === 0) return state;
    if (typeof state === 'string') {
        return state.length === 0 ? missing.join('\n') : `${state}\n\n${missing.join('\n')}`;
    }
    return { state, images: missing };
}

function buildDecisionPolicyWire(options?: {
    readonly policy?: DecisionPolicy | undefined;
    readonly readout?: DecisionReadout | undefined;
    readonly boxConfidence?: DecisionBoxConfidence | undefined;
    readonly extraPolicy?: unknown;
}): Record<string, unknown> | undefined {
    const out: Record<string, unknown> = {};
    if (isRecord(options?.extraPolicy)) {
        for (const [key, value] of Object.entries(options.extraPolicy)) {
            if (value !== undefined) out[key] = value;
        }
    }
    const policy = options?.policy;
    if (policy) {
        if (policy.readout !== undefined) out['readout'] = policy.readout;
        if (policy.boxConfidence !== undefined) out['box_confidence'] = policy.boxConfidence;
        if (policy.reasoningBudget !== undefined) out['reasoning_budget'] = policy.reasoningBudget;
        if (policy.escalateEntropy !== undefined) out['escalate_entropy'] = policy.escalateEntropy;
        if (policy.answerWeight !== undefined) out['answer_weight'] = policy.answerWeight;
    }
    if (options?.readout !== undefined) out['readout'] = options.readout;
    if (options?.boxConfidence !== undefined) out['box_confidence'] = options.boxConfidence;
    return Object.keys(out).length > 0 ? out : undefined;
}

export interface SystemOneRequestOptions {
    readonly images?: readonly DecisionImage[];
    readonly imageTransport?: DecisionImageTransport;
    readonly promptCacheKey?: string;
    readonly policy?: DecisionPolicy;
    readonly readout?: DecisionReadout;
    readonly boxConfidence?: DecisionBoxConfidence;
    readonly temperature?: number;
    readonly extraBody?: Readonly<Record<string, unknown>>;
    /** Include NInfer extensions (`policy`, `temperature`, `extraBody`, `X-Prompt-Cache-Key`). Default `true`. */
    readonly includeExtensions?: boolean;
}

export interface SystemOnePreparedRequest {
    /** Wire body passed to `httpRequest`: plain JSON object or `FormData` (multipart binary). */
    readonly body: Record<string, unknown> | FormData;
    /** JSON request object (also the `request` part in multipart mode and the body recorded by HTTP taps). */
    readonly jsonBody: Record<string, unknown>;
    /** Protocol headers (`TypeSafe-Danger-Zone-Images`, `X-Prompt-Cache-Key`). */
    readonly headers: Readonly<Record<string, string>>;
}

/**
 * Build a complete System One / TypeSafe request (`POST /v1/systemone`) with
 * TypeSafe `assets` (JSON `data_base64` or `multipart/form-data` binary parts),
 * `TypeSafe-Danger-Zone-Images: true` when images or `box` questions are
 * present, optional `X-Prompt-Cache-Key`, and NInfer's `policy`/`temperature`
 * extensions when enabled.
 */
export function systemOneDecisionRequest(
    model: string,
    state: DecisionState,
    questions: DecisionQuestions,
    options: SystemOneRequestOptions = {},
): SystemOnePreparedRequest {
    const includeExtensions = options.includeExtensions ?? true;
    const serializedQuestions = serializeSystemOneQuestions(questions);
    const normalizedImages = normalizeDecisionImages(options.images ?? []);
    const wireState = embedMissingImageReferences(
        state,
        serializedQuestions,
        normalizedImages.map(image => image.reference),
    );

    const transport = options.imageTransport ?? 'auto';
    const useMultipart =
        normalizedImages.length > 0
        && (transport === 'multipart' || (transport === 'auto' && normalizedImages.some(image => image.isBinary)));

    const extraBody = includeExtensions && options.extraBody ? options.extraBody : undefined;
    const extraAssets = extraBody && isRecord(extraBody['assets']) ? extraBody['assets'] : undefined;
    const restExtra: Record<string, unknown> = {};
    if (extraBody) {
        for (const [key, value] of Object.entries(extraBody)) {
            // Strip legacy top-level `images` and fields controlled explicitly below.
            if (key === 'images' || key === 'assets' || key === 'policy' || key === 'model' || key === 'state' || key === 'questions') {
                continue;
            }
            restExtra[key] = value;
        }
    }

    const wirePolicy = includeExtensions
        ? buildDecisionPolicyWire({
            policy: options.policy,
            readout: options.readout,
            boxConfidence: options.boxConfidence,
            extraPolicy: extraBody?.['policy'],
        })
        : undefined;

    const mergedAssets: Record<string, unknown> = { ...(extraAssets ?? {}) };
    const multipartFiles: Array<{ partName: string; filename: string; mime: string; bytes: Uint8Array<ArrayBuffer> }> = [];

    if (normalizedImages.length > 0) {
        if (useMultipart) {
            const usedPartNames = new Set<string>(['request']);
            normalizedImages.forEach((image, index) => {
                let partName = image.reference;
                if (usedPartNames.has(partName)) {
                    let n = index + 1;
                    while (usedPartNames.has(`asset-${n}`)) n++;
                    partName = `asset-${n}`;
                }
                usedPartNames.add(partName);
                mergedAssets[image.reference] = {
                    type: 'image',
                    format: image.format,
                    part: partName,
                };
                const bytes = image.bytes ? toArrayBufferBytes(image.bytes) : base64ToBytes(image.base64!);
                multipartFiles.push({
                    partName,
                    filename: `${partName}.${formatToExtension(image.format)}`,
                    mime: image.mime,
                    bytes,
                });
            });
        } else {
            for (const image of normalizedImages) {
                mergedAssets[image.reference] = {
                    type: 'image',
                    format: image.format,
                    data_base64: image.base64 ?? bytesToBase64(image.bytes!),
                };
            }
        }
    }

    const hasAssets = Object.keys(mergedAssets).length > 0;
    const jsonBody: Record<string, unknown> = {
        ...restExtra,
        ...(includeExtensions && options.temperature !== undefined ? { temperature: options.temperature } : {}),
        model,
        state: wireState,
        questions: serializedQuestions,
        ...(hasAssets ? { assets: mergedAssets } : {}),
        ...(wirePolicy ? { policy: wirePolicy } : {}),
    };

    const headers: Record<string, string> = {};
    if (hasAssets || hasBoxQuestions(questions)) {
        Object.assign(headers, TYPESAFE_IMAGES_HEADER);
    }
    const cacheKey = includeExtensions ? options.promptCacheKey?.trim() : undefined;
    if (cacheKey) {
        headers[PROMPT_CACHE_KEY_HEADER] = cacheKey;
    }

    if (!useMultipart) {
        return { body: jsonBody, jsonBody, headers };
    }

    const form = new FormData();
    form.append('request', new Blob([JSON.stringify(jsonBody)], { type: 'application/json' }), 'request.json');
    for (const file of multipartFiles) {
        form.append(file.partName, new Blob([file.bytes], { type: file.mime }), file.filename);
    }
    return { body: form, jsonBody, headers };
}

/**
 * A System One JSON request as TypeSafe takes it. Images travel as `assets`,
 * each named by a placeholder that must appear in `state` or a question (any
 * unreferenced placeholders are added to `state`). Requests with images or
 * `box` questions also need {@link TYPESAFE_IMAGES_HEADER}.
 */
export function typesafeDecisionRequest(
    model: string,
    state: DecisionState,
    questions: DecisionQuestions,
    images: readonly DecisionImage[] = [],
): Record<string, unknown> {
    return systemOneDecisionRequest(model, state, questions, {
        images,
        imageTransport: 'json',
        includeExtensions: false,
    }).jsonBody;
}

// ============================================================================
// OpenAI Decisions
// ============================================================================

export function openAIDecisionRequest(
    model: string,
    state: DecisionState,
    questions: DecisionQuestions,
    images: readonly DecisionImage[] = [],
): Record<string, unknown> {
    if (hasBoxQuestions(questions)) {
        throw new DecisionUnsupportedError('openai (box questions)');
    }
    const encodedImages = images.map(decisionImageToBase64);
    // `input_json` takes an object or a list of objects; anything else goes as text.
    const json =
        isRecord(state) || (Array.isArray(state) && state.length > 0 && state.every(isRecord));
    const content = [
        json ? { type: 'input_json', data: state } : { type: 'input_text', text: stateText(state) },
        ...encodedImages.map(image => ({
            type: 'input_image',
            image_url: `data:${image.mime};base64,${image.base64}`,
        })),
    ];
    return {
        model,
        input: typeof state === 'string' && encodedImages.length === 0 ? state : [{ role: 'user', content }],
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
            if (question.type === 'noul') {
                return { type: 'predicate', name, instructions: withCriteria(question) };
            }
            throw new DecisionUnsupportedError('openai (box questions)');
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
    images: readonly DecisionImage[] = [],
): Record<string, unknown> {
    if (hasBoxQuestions(questions)) {
        throw new DecisionUnsupportedError('gemini (box questions)');
    }
    const encodedImages = images.map(decisionImageToBase64);
    const text = stateText(state);
    return {
        model,
        input:
            encodedImages.length === 0
                ? text
                : [
                    { type: 'text', text },
                    ...encodedImages.map(image => ({ type: 'image', data: image.base64, mime_type: image.mime })),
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
                if (question.type === 'noul') {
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
                }
                throw new DecisionUnsupportedError('gemini (box questions)');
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
 * `questions`, optional `images`/`assets` and NInfer's extensions) as `api`
 * takes it. NInfer's extensions (`policy`, `temperature`) go only to a
 * System One server; the vendors have no counterpart and never see them.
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
        const prepared = systemOneDecisionRequest(model, state, questions, {
            images,
            imageTransport: 'json',
            includeExtensions: false,
        });
        const existingAssets = isRecord(body['assets']) ? body['assets'] : undefined;
        const mergedAssets = existingAssets
            ? { ...existingAssets, ...(isRecord(prepared.jsonBody['assets']) ? prepared.jsonBody['assets'] : {}) }
            : undefined;
        const typesafeBody = mergedAssets ? { ...prepared.jsonBody, assets: mergedAssets } : prepared.jsonBody;
        const typesafeHeaders = mergedAssets
            ? { ...prepared.headers, ...TYPESAFE_IMAGES_HEADER }
            : prepared.headers;
        return {
            path: '/v1/systemone',
            body: typesafeBody,
            headers: typesafeHeaders,
            auth: 'bearer',
            reply: json => toSystemOneResponse(questions, parseDecisionResponse(questions, json, '')),
        };
    }
    const prepared = systemOneDecisionRequest(model, state, questions, {
        images,
        imageTransport: 'json',
        extraBody: body,
        includeExtensions: true,
    });
    return {
        path: '/v1/systemone',
        body: prepared.jsonBody,
        headers: prepared.headers,
        auth: 'bearer',
        reply: json => (isRecord(json) ? json : {}),
    };
}
