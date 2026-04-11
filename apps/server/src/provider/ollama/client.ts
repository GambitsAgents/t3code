import type {
  OllamaConnectionSettings,
  ServerProviderAuth,
  ServerProviderConnection,
  ServerProviderModel,
} from "@t3tools/contracts";

export interface OllamaTagModel {
  readonly name: string;
  readonly model?: string;
  readonly details?: {
    readonly families?: ReadonlyArray<string>;
  };
}

export interface OllamaChatMessage {
  readonly role: "system" | "user" | "assistant" | "tool";
  readonly content?: string;
  readonly images?: ReadonlyArray<string>;
  readonly tool_calls?: ReadonlyArray<{
    readonly function: {
      readonly name: string;
      readonly arguments: Record<string, unknown> | string;
    };
  }>;
  readonly tool_name?: string;
}

export interface OllamaChatTool {
  readonly type: "function";
  readonly function: {
    readonly name: string;
    readonly description: string;
    readonly parameters: Record<string, unknown>;
  };
}

export interface OllamaChatChunk {
  readonly model?: string;
  readonly created_at?: string;
  readonly message?: OllamaChatMessage;
  readonly done?: boolean;
  readonly done_reason?: string;
  readonly prompt_eval_count?: number;
  readonly eval_count?: number;
  readonly total_duration?: number;
  readonly load_duration?: number;
  readonly prompt_eval_duration?: number;
  readonly eval_duration?: number;
}

export interface OllamaConnectionProbeResult {
  readonly connection: ServerProviderConnection;
}

function trimTrailingSlash(value: string): string {
  return value.replace(/\/+$/, "");
}

export function resolveOllamaBaseUrl(baseUrl: string): string {
  return trimTrailingSlash(baseUrl.trim());
}

export function ollamaHeaders(
  connection: Pick<OllamaConnectionSettings, "authMode" | "apiKey">,
): NonNullable<RequestInit["headers"]> {
  return {
    "content-type": "application/json",
    ...(connection.authMode === "bearer" && connection.apiKey.trim().length > 0
      ? { authorization: `Bearer ${connection.apiKey.trim()}` }
      : {}),
  };
}

export function normalizeOllamaModel(model: OllamaTagModel): ServerProviderModel {
  return {
    slug: model.name,
    name: model.name,
    isCustom: false,
    capabilities: null,
  };
}

export function resolveOllamaConnection(
  settings: { readonly connections: ReadonlyArray<OllamaConnectionSettings> },
  connectionId?: string | null,
): OllamaConnectionSettings | null {
  const normalizedId = connectionId?.trim();
  if (normalizedId) {
    const directMatch = settings.connections.find((connection) => connection.id === normalizedId);
    if (directMatch) {
      return directMatch;
    }
  }
  return (
    settings.connections.find((connection) => connection.isDefault) ??
    settings.connections[0] ??
    null
  );
}

async function fetchJson<T>(
  connection: Pick<OllamaConnectionSettings, "baseUrl" | "authMode" | "apiKey">,
  path: string,
  input?: RequestInit & { readonly timeoutMs?: number },
): Promise<T> {
  const abortController = new AbortController();
  const timeout = setTimeout(() => abortController.abort(), input?.timeoutMs ?? 8_000);
  try {
    const response = await fetch(`${resolveOllamaBaseUrl(connection.baseUrl)}${path}`, {
      ...input,
      headers: {
        ...ollamaHeaders(connection),
        ...input?.headers,
      },
      signal: abortController.signal,
    });
    if (!response.ok) {
      const body = await response.text().catch(() => "");
      const error = new Error(
        `Ollama request failed (${response.status} ${response.statusText})${body ? `: ${body}` : ""}`,
      ) as Error & { status?: number };
      error.status = response.status;
      throw error;
    }
    return (await response.json()) as T;
  } finally {
    clearTimeout(timeout);
  }
}

export async function probeOllamaConnection(
  connection: OllamaConnectionSettings,
): Promise<OllamaConnectionProbeResult> {
  const checkedAt = new Date().toISOString();
  try {
    const [version, tags] = await Promise.all([
      fetchJson<{ version?: string }>(connection, "/api/version", {
        method: "GET",
        timeoutMs: connection.requestTimeoutMs ?? 8_000,
      }),
      fetchJson<{ models?: ReadonlyArray<OllamaTagModel> }>(connection, "/api/tags", {
        method: "GET",
        timeoutMs: connection.requestTimeoutMs ?? 8_000,
      }),
    ]);
    const discoveredModels = (tags.models ?? []).map(normalizeOllamaModel);
    const seen = new Set(discoveredModels.map((model) => model.slug));
    const models = [...discoveredModels];
    for (const customModel of connection.customModels) {
      const trimmed = customModel.trim();
      if (!trimmed || seen.has(trimmed)) continue;
      seen.add(trimmed);
      models.push({
        slug: trimmed,
        name: trimmed,
        isCustom: true,
        capabilities: null,
      });
    }
    const auth: ServerProviderAuth = {
      status: connection.authMode === "bearer" ? "authenticated" : "unknown",
      ...(connection.authMode === "bearer" ? { type: "bearer" } : {}),
    };
    return {
      connection: {
        id: connection.id,
        name: connection.name,
        baseUrl: resolveOllamaBaseUrl(connection.baseUrl),
        authMode: connection.authMode,
        isDefault: connection.isDefault,
        version: version.version?.trim() || null,
        status: models.length > 0 ? "ready" : "warning",
        auth,
        checkedAt,
        ...(models.length === 0 ? { message: "No Ollama models are available on this host." } : {}),
        models,
      },
    };
  } catch (error) {
    const status =
      typeof error === "object" && error !== null && "status" in error
        ? (error as { status?: number }).status
        : undefined;
    const auth: ServerProviderAuth =
      status === 401 || status === 403
        ? {
            status: "unauthenticated",
            ...(connection.authMode === "bearer" ? { type: "bearer" } : {}),
          }
        : {
            status: "unknown",
            ...(connection.authMode === "bearer" ? { type: "bearer" } : {}),
          };
    return {
      connection: {
        id: connection.id,
        name: connection.name,
        baseUrl: resolveOllamaBaseUrl(connection.baseUrl),
        authMode: connection.authMode,
        isDefault: connection.isDefault,
        version: null,
        status: "error",
        auth,
        checkedAt,
        message: error instanceof Error ? error.message : "Failed to reach Ollama host.",
        models: connection.customModels
          .filter((value) => value.trim().length > 0)
          .map((value) => ({
            slug: value.trim(),
            name: value.trim(),
            isCustom: true,
            capabilities: null,
          })),
      },
    };
  }
}

export async function* streamOllamaChat(input: {
  readonly connection: OllamaConnectionSettings;
  readonly model: string;
  readonly messages: ReadonlyArray<OllamaChatMessage>;
  readonly tools?: ReadonlyArray<OllamaChatTool>;
  readonly signal?: AbortSignal;
}): AsyncGenerator<OllamaChatChunk> {
  const abortController = new AbortController();
  const timeout = setTimeout(
    () => abortController.abort(),
    input.connection.requestTimeoutMs ?? 120_000,
  );
  try {
    const signal =
      input.signal && typeof AbortSignal.any === "function"
        ? AbortSignal.any([input.signal, abortController.signal])
        : (input.signal ?? abortController.signal);
    const response = await fetch(`${resolveOllamaBaseUrl(input.connection.baseUrl)}/api/chat`, {
      method: "POST",
      headers: ollamaHeaders(input.connection),
      body: JSON.stringify({
        model: input.model,
        messages: input.messages,
        stream: true,
        ...(input.tools && input.tools.length > 0 ? { tools: input.tools } : {}),
      }),
      signal,
    });
    if (!response.ok || !response.body) {
      const body = await response.text().catch(() => "");
      throw new Error(
        `Ollama chat failed (${response.status} ${response.statusText})${body ? `: ${body}` : ""}`,
      );
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      let newlineIndex = buffer.indexOf("\n");
      while (newlineIndex >= 0) {
        const line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);
        if (line.length > 0) {
          yield JSON.parse(line) as OllamaChatChunk;
        }
        newlineIndex = buffer.indexOf("\n");
      }
    }
    const trailing = buffer.trim();
    if (trailing.length > 0) {
      yield JSON.parse(trailing) as OllamaChatChunk;
    }
  } finally {
    clearTimeout(timeout);
  }
}
