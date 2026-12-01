/**
 * The model name an OpenAI-compatible chat request goes out with.
 *
 * `ChatOptions.model` is a per-call override (as in the Ollama client); the
 * client's own model is used when the call names none. A request with neither
 * is refused here with a message that says so, instead of reaching the server,
 * which answers a vague HTTP 400 ("model must be a nonempty string").
 */
export function requestModel(own: string | undefined, perCall: string | undefined, endpoint: string): string {
    const model = perCall?.trim() || own?.trim();
    if (!model) {
        throw new Error(`No model selected for ${endpoint}: the client has no model and the request named none.`);
    }
    return model;
}
