/**
 * Unified thinking/reasoning resolution shared by all providers.
 *
 * Applications set a single `thinking` value — `true`/`false` or a level
 * ('minimal' | 'low' | 'medium' | 'high' | 'xhigh') — at the model level and/or
 * per call. Each provider maps the resolved intent to its native control
 * (Gemini `thinkingLevel`/`thinkingBudget`, OpenAI `reasoning_effort`, vLLM
 * `enable_thinking` + Qwen `reasoning_effort`, Anthropic `budget_tokens`,
 * Ollama `think`).
 */
import type { ThinkingLevel } from './interfaces.js';

export interface ResolvedThinking {
    /** Whether reasoning should be enabled at all. */
    enabled: boolean;
    /** Explicit level when the user provided one (absent for a bare `true`). */
    level?: ThinkingLevel;
}

const LEVELS: readonly string[] = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];

function isLevel(v: unknown): v is ThinkingLevel {
    return typeof v === 'string' && LEVELS.includes(v);
}

/**
 * Resolve the effective thinking intent from a per-call value (highest
 * precedence) and the model-level config value. Returns `undefined` when
 * neither is set, so providers omit the control entirely (and don't perturb
 * servers that reject unknown fields).
 */
export function resolveThinking(
    perCall: boolean | ThinkingLevel | undefined,
    config: boolean | ThinkingLevel | undefined,
): ResolvedThinking | undefined {
    const value = perCall ?? config;
    if (value === undefined) return undefined;
    if (value === false) return { enabled: false };
    if (value === true) return { enabled: true };
    if (isLevel(value)) return { enabled: true, level: value };
    return undefined; // unknown string — ignore defensively
}

/** Heuristic: OpenAI reasoning models use `reasoning_effort` (o-series, GPT-5). */
export function isOpenAIReasoningModel(model: string): boolean {
    return /^(o\d|gpt-5)/i.test(model);
}

/**
 * Qwen3.8 official `reasoning_effort` values: `xhigh` (default) / `medium` / `low`.
 * Jinja raises on anything else (`none`, `minimal`, `max`). Aliases:
 * `high`/`max` → `xhigh`, `minimal` → `low`.
 */
export function qwenReasoningEffort(level: string | undefined): 'low' | 'medium' | 'xhigh' {
    switch (level) {
        case 'minimal':
        case 'low':
            return 'low';
        case 'medium':
            return 'medium';
        case 'high':
        case 'xhigh':
            return 'xhigh';
        default:
            return 'xhigh';
    }
}

/**
 * Qwen4 official `reasoning_effort` values: `high` (default) / `xhigh` / `low`
 * (plus `off`, which is what `enable_thinking: false` means). There is no
 * `medium`: the served template rejects it. Aliases: `minimal` → `low`,
 * `medium` → `high`, anything unknown → the card default `high`.
 */
export function qwen4ReasoningEffort(level: string | undefined): 'low' | 'high' | 'xhigh' {
    switch (level) {
        case 'minimal':
        case 'low':
            return 'low';
        case 'xhigh':
            return 'xhigh';
        default:
            return 'high';
    }
}

/**
 * Muse Glimmer official `reasoning_effort` values: `xhigh` (default) / `high` /
 * `medium` / `low`. The chat template raises on anything else, so `minimal`
 * becomes `low` and `max` becomes `xhigh`. Without a level the result is
 * `undefined`: send no effort and keep the model's own default.
 */
export function museReasoningEffort(level: string | undefined): 'low' | 'medium' | 'high' | 'xhigh' | undefined {
    switch (level) {
        case 'minimal':
        case 'low':
            return 'low';
        case 'medium':
            return 'medium';
        case 'high':
            return 'high';
        case 'xhigh':
        case 'max':
            return 'xhigh';
        default:
            return undefined;
    }
}

/**
 * Hosted, OpenAI-*compatible* gateways that validate the request body strictly
 * and reject unknown fields with HTTP 400 — just like official OpenAI. The
 * `chat_template_kwargs` knob (below) is a self-hosted vLLM/SGLang extension and
 * must NOT be sent to these. Matched as case-insensitive host substrings.
 */
const STRICT_OPENAI_COMPAT_HOSTS: readonly string[] = [
    'api.openai.com',
    'api.cerebras.ai',
    'api.groq.com',
    'api.fireworks.ai',
    'api.together.xyz',
    'api.together.ai',
    'api.mistral.ai',
    'api.deepseek.com',
    'api.perplexity.ai',
    'openrouter.ai',
    'api.x.ai',
];

/**
 * Whether an OpenAI-compatible endpoint accepts the vLLM/SGLang
 * `chat_template_kwargs` extension (used to toggle `enable_thinking`).
 *
 * This is a self-hosted-server feature. Commercial hosted gateways that expose
 * an OpenAI-compatible surface (OpenAI, Cerebras, Groq, Fireworks, Together,
 * Mistral, DeepSeek, OpenRouter, …) reject unknown body fields, so we only send
 * it to endpoints not on the strict list (assumed self-hosted vLLM/Qwen). When
 * the URL is unknown/empty we default to permissive (self-hosted) behavior to
 * preserve the prior contract for local servers.
 */
export function supportsChatTemplateKwargs(url: string | undefined): boolean {
    const u = (url ?? '').toLowerCase();
    return !STRICT_OPENAI_COMPAT_HOSTS.some((host) => u.includes(host));
}

/**
 * Whether the endpoint is a hosted, strictly-validating OpenAI-compatible
 * gateway (official OpenAI + the gateways in {@link STRICT_OPENAI_COMPAT_HOSTS}).
 * These reject `reasoning_effort` alongside function tools on
 * `/v1/chat/completions` unless it is `'none'` (HTTP 400). Inverse of
 * {@link supportsChatTemplateKwargs}; an unknown/empty URL is treated as NOT
 * strict (assumed self-hosted), matching the permissive default there.
 */
export function isStrictOpenAICompatHost(url: string | undefined): boolean {
    const u = (url ?? '').toLowerCase();
    return STRICT_OPENAI_COMPAT_HOSTS.some((host) => u.includes(host));
}

/**
 * Whether this URL is an Ollama native or OpenAI-compat listener
 * (`:11434`, `ollama.com`). Used on the OpenAI-compat `/v1` path to send
 * `reasoning_effort: none` when thinking is off (vLLM rejects that value).
 */
export function isOllamaEndpoint(url: string | undefined): boolean {
    const u = (url ?? '').toLowerCase();
    return u.includes(':11434') || u.includes('ollama.com') || u.includes('ollama.ai');
}

/**
 * Official Ollama `/api/chat` `think` values (docs/api.md):
 * boolean or `"low" | "medium" | "high" | "max"`. `xhigh` / `minimal` / `none`
 * are not in that list and 400 on 0.32.
 */
export type OllamaThinkValue = boolean | 'low' | 'medium' | 'high' | 'max';

/**
 * Map unified `thinking` onto Ollama's official `think` field.
 * Unset → `undefined`: leave `think` out and let Ollama apply the model's own default. For a model with the
 * "thinking" capability that default is to think (measured on Ollama 0.40: an omitted `think` returns the same
 * `message.thinking` as `true`), so thinking models keep thinking. A model without the capability answers
 * normally, where `think: true` fails with HTTP 400 "<model> does not support thinking".
 * `xhigh` → `max` (Ollama's documented top rung; Qwen's `xhigh` is not legal).
 */
export function ollamaThinkValue(thinking: ResolvedThinking | undefined): OllamaThinkValue | undefined {
    if (!thinking) return undefined;
    if (!thinking.enabled) return false;
    switch (thinking.level) {
        case 'minimal':
        case 'low':
            return 'low';
        case 'medium':
            return 'medium';
        case 'high':
            return 'high';
        case 'xhigh':
            return 'max';
        default:
            return true;
    }
}

/**
 * Gemini 2.5 `thinkingBudget` for a level. 0 disables, -1 is dynamic, and the
 * Flash range is 0–24576. A bare `true` (no level) maps to dynamic (-1).
 */
export function geminiThinkingBudget(level: ThinkingLevel | undefined): number {
    switch (level) {
        case 'minimal': return 512;
        case 'low': return 2048;
        case 'medium': return 8192;
        case 'high':
        case 'xhigh':
        case 'max': return 24576;
        default: return -1; // enabled without an explicit level → dynamic
    }
}

/**
 * Whether a model takes `thinkingLevel`. Gemini 3 and later do, including the
 * ids without a number (`gemini-helium`); Gemini 1.x and 2.x reject it and take
 * `thinkingBudget`.
 */
export function usesGeminiThinkingLevel(model: string): boolean {
    return /gemini-/i.test(model) && !/gemini-[12](?:[.-]|$)/i.test(model);
}

/** Models that accept `MINIMAL`; the others answer it with HTTP 400. */
const GEMINI_MINIMAL_MODELS =
    /gemini-(?:helium|3\.6-flash|3\.5-flash|3\.1-flash-lite|3-flash|nano-banana|robotics-er-2)/i;
/** Models that accept `XHIGH`. */
const GEMINI_XHIGH_MODELS = /gemini-(?:helium|4-neon|4-hydrogen)/i;
/** Models that accept only `LOW` and `HIGH`. */
const GEMINI_LOW_HIGH_MODELS = /gemini-3-pro/i;

/**
 * Gemini 3+ `thinkingLevel` for the resolved intent, kept to the levels the
 * model lists. These models cannot turn thinking off, so "off" is the lowest
 * level they accept. A bare `true` returns `undefined`: the model's default.
 */
export function geminiThinkingLevel(
    model: string,
    thinking: ResolvedThinking,
): 'MINIMAL' | 'LOW' | 'MEDIUM' | 'HIGH' | 'XHIGH' | undefined {
    switch (thinking.enabled ? thinking.level : 'minimal') {
        case 'minimal': return GEMINI_MINIMAL_MODELS.test(model) ? 'MINIMAL' : 'LOW';
        case 'low': return 'LOW';
        case 'medium': return GEMINI_LOW_HIGH_MODELS.test(model) ? 'HIGH' : 'MEDIUM';
        case 'high': return 'HIGH';
        case 'xhigh':
        case 'max': return GEMINI_XHIGH_MODELS.test(model) ? 'XHIGH' : 'HIGH';
        default: return undefined;
    }
}

/**
 * Anthropic extended-thinking `budget_tokens` for a level, kept >= 1024 (the
 * API minimum) and < `maxTokens` (the API requires headroom for the answer).
 */
export function anthropicThinkingBudget(level: ThinkingLevel | undefined, maxTokens: number): number {
    const base = level === 'high' || level === 'xhigh' ? 16384
        : level === 'medium' ? 4096
        : level === 'low' ? 1024
        : level === 'minimal' ? 1024
        : 2048; // bare `true`
    return Math.max(1024, Math.min(base, maxTokens - 1024));
}
