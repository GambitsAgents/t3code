import type { OllamaConnectionSettings, UnifiedSettings } from "@t3tools/contracts/settings";
import type { ServerProvider } from "@t3tools/contracts";

const DEFAULT_OLLAMA_TIMEOUT_MS = 120_000;

function trimOrFallback(value: string, fallback: string): string {
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : fallback;
}

function sanitizeConnectionId(value: string): string {
  return value
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function ensureSingleDefault(
  connections: ReadonlyArray<OllamaConnectionSettings>,
): OllamaConnectionSettings[] {
  if (connections.length === 0) {
    return [];
  }

  const defaultId =
    connections.find((connection) => connection.isDefault)?.id ?? connections[0]?.id ?? null;

  return connections.map((connection) =>
    defaultId !== null
      ? {
          ...connection,
          isDefault: connection.id === defaultId,
        }
      : connection,
  );
}

export function parseOllamaCustomModelsInput(value: string): string[] {
  const seen = new Set<string>();
  const models: string[] = [];
  for (const candidate of value.split(/\r?\n|,/)) {
    const trimmed = candidate.trim();
    if (!trimmed || seen.has(trimmed)) {
      continue;
    }
    seen.add(trimmed);
    models.push(trimmed);
  }
  return models;
}

export function createOllamaConnectionId(
  candidate: string,
  existingIds: ReadonlySet<string>,
): string {
  const base = sanitizeConnectionId(candidate) || "connection";
  if (!existingIds.has(base)) {
    return base;
  }
  let counter = 2;
  while (existingIds.has(`${base}-${counter}`)) {
    counter += 1;
  }
  return `${base}-${counter}`;
}

export function createOllamaConnectionDraft(
  connections: ReadonlyArray<OllamaConnectionSettings>,
): OllamaConnectionSettings {
  const ids = new Set(connections.map((connection) => connection.id));
  const id = createOllamaConnectionId("ollama", ids);
  const index = connections.length + 1;
  return {
    id,
    name: `Ollama ${index}`,
    baseUrl: "http://127.0.0.1:11434",
    authMode: "none",
    apiKey: "",
    customModels: [],
    isDefault: connections.length === 0,
    requestTimeoutMs: DEFAULT_OLLAMA_TIMEOUT_MS,
  };
}

export function upsertOllamaConnection(
  connections: ReadonlyArray<OllamaConnectionSettings>,
  nextConnection: OllamaConnectionSettings,
): OllamaConnectionSettings[] {
  const nextConnections = [...connections];
  const index = nextConnections.findIndex((connection) => connection.id === nextConnection.id);
  if (index >= 0) {
    nextConnections[index] = nextConnection;
  } else {
    nextConnections.push(nextConnection);
  }
  return ensureSingleDefault(nextConnections);
}

export function removeOllamaConnection(
  connections: ReadonlyArray<OllamaConnectionSettings>,
  connectionId: string,
): OllamaConnectionSettings[] {
  return ensureSingleDefault(connections.filter((connection) => connection.id !== connectionId));
}

export function setDefaultOllamaConnection(
  connections: ReadonlyArray<OllamaConnectionSettings>,
  connectionId: string,
): OllamaConnectionSettings[] {
  return ensureSingleDefault(
    connections.map((connection) => ({
      ...connection,
      isDefault: connection.id === connectionId,
    })),
  );
}

export function sanitizeOllamaConnection(
  connection: OllamaConnectionSettings,
  connections: ReadonlyArray<OllamaConnectionSettings>,
): OllamaConnectionSettings {
  const ids = new Set(
    connections
      .filter((candidate) => candidate.id !== connection.id)
      .map((candidate) => candidate.id),
  );
  const id = createOllamaConnectionId(connection.id, ids);
  const timeout =
    typeof connection.requestTimeoutMs === "number" && Number.isFinite(connection.requestTimeoutMs)
      ? Math.max(1_000, Math.round(connection.requestTimeoutMs))
      : undefined;
  return {
    ...connection,
    id,
    name: trimOrFallback(connection.name, id),
    baseUrl: trimOrFallback(connection.baseUrl, "http://127.0.0.1:11434"),
    apiKey: connection.apiKey.trim(),
    customModels: parseOllamaCustomModelsInput(connection.customModels.join("\n")),
    ...(timeout !== undefined ? { requestTimeoutMs: timeout } : {}),
  };
}

export function resolveOllamaConnectionId(
  settings: UnifiedSettings,
  connectionId: string | null | undefined,
): string | undefined {
  const normalized = connectionId?.trim();
  if (
    normalized &&
    settings.providers.ollama.connections.some((connection) => connection.id === normalized)
  ) {
    return normalized;
  }
  const fallback =
    settings.providers.ollama.connections.find((connection) => connection.isDefault) ??
    settings.providers.ollama.connections[0];
  return fallback?.id;
}

export function getOllamaConnectionOptions(input: {
  settings: UnifiedSettings;
  provider?: ServerProvider | undefined;
}): Array<{
  id: string;
  label: string;
  description: string;
}> {
  const liveConnections = input.provider?.connections ?? [];
  return input.settings.providers.ollama.connections.map((connection) => {
    const liveConnection = liveConnections.find((candidate) => candidate.id === connection.id);
    return {
      id: connection.id,
      label: connection.name,
      description:
        liveConnection?.message ??
        liveConnection?.baseUrl ??
        connection.baseUrl ??
        "Configured Ollama host",
    };
  });
}
