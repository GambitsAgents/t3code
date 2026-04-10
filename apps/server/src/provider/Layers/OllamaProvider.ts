import type {
  ModelCapabilities,
  OllamaSettings,
  ServerProviderConnection,
  ServerProviderModel,
} from "@t3tools/contracts";
import { Effect, Equal, Layer, Stream } from "effect";

import { buildServerProvider } from "../providerSnapshot";
import { makeManagedServerProvider } from "../makeManagedServerProvider";
import { probeOllamaConnection } from "../ollama/client";
import { OllamaProvider } from "../Services/OllamaProvider";
import { ServerSettingsService } from "../../serverSettings";

const PROVIDER = "ollama" as const;

const DEFAULT_OLLAMA_MODEL_CAPABILITIES: ModelCapabilities = {
  reasoningEffortLevels: [],
  supportsFastMode: false,
  supportsThinkingToggle: false,
  contextWindowOptions: [],
  promptInjectedEffortLevels: [],
};

function defaultConnection(
  connections: ReadonlyArray<ServerProviderConnection>,
): ServerProviderConnection | undefined {
  return connections.find((connection) => connection.isDefault) ?? connections[0];
}

function aggregateModels(
  connections: ReadonlyArray<ServerProviderConnection>,
): ReadonlyArray<ServerProviderModel> {
  const seen = new Set<string>();
  const models: ServerProviderModel[] = [];
  for (const connection of connections) {
    for (const model of connection.models) {
      if (seen.has(model.slug)) continue;
      seen.add(model.slug);
      models.push({
        ...model,
        capabilities: model.capabilities ?? DEFAULT_OLLAMA_MODEL_CAPABILITIES,
      });
    }
  }
  return models;
}

export const checkOllamaProviderStatus = Effect.fn("checkOllamaProviderStatus")(function* () {
  const ollamaSettings = yield* Effect.service(ServerSettingsService).pipe(
    Effect.flatMap((service) => service.getSettings),
    Effect.map((settings) => settings.providers.ollama),
  );
  const checkedAt = new Date().toISOString();

  if (!ollamaSettings.enabled) {
    return buildServerProvider({
      provider: PROVIDER,
      enabled: false,
      checkedAt,
      models: [],
      probe: {
        installed: true,
        version: null,
        status: "warning",
        auth: { status: "unknown" },
        message: "Ollama is disabled in T3 Code settings.",
      },
      connections: ollamaSettings.connections.map((connection) => ({
        id: connection.id,
        name: connection.name,
        baseUrl: connection.baseUrl,
        authMode: connection.authMode,
        isDefault: connection.isDefault,
        version: null,
        status: "disabled",
        auth: { status: "unknown" },
        checkedAt,
        message: "Ollama is disabled in T3 Code settings.",
        models: [],
      })),
    });
  }

  if (ollamaSettings.connections.length === 0) {
    return buildServerProvider({
      provider: PROVIDER,
      enabled: true,
      checkedAt,
      models: [],
      probe: {
        installed: false,
        version: null,
        status: "error",
        auth: { status: "unknown" },
        message: "No Ollama connections are configured.",
      },
    });
  }

  const probes = yield* Effect.promise(() =>
    Promise.all(ollamaSettings.connections.map((connection) => probeOllamaConnection(connection))),
  );
  const connections = probes.map((probe) => probe.connection);
  const primaryConnection = defaultConnection(connections) ?? connections[0];

  return buildServerProvider({
    provider: PROVIDER,
    enabled: true,
    checkedAt: primaryConnection?.checkedAt ?? checkedAt,
    models: aggregateModels(connections),
    probe: {
      installed: true,
      version: primaryConnection?.version ?? null,
      status:
        primaryConnection && primaryConnection.status !== "disabled"
          ? primaryConnection.status
          : "error",
      auth: primaryConnection?.auth ?? { status: "unknown" },
      ...(primaryConnection?.message ? { message: primaryConnection.message } : {}),
    },
    connections,
  });
});

export const OllamaProviderLive = Layer.effect(
  OllamaProvider,
  Effect.gen(function* () {
    const serverSettings = yield* ServerSettingsService;
    return yield* makeManagedServerProvider<OllamaSettings>({
      getSettings: serverSettings.getSettings.pipe(
        Effect.map((settings) => settings.providers.ollama),
        Effect.orDie,
      ),
      streamSettings: serverSettings.streamChanges.pipe(
        Stream.map((settings) => settings.providers.ollama),
      ),
      haveSettingsChanged: (previous, next) => !Equal.equals(previous, next),
      checkProvider: checkOllamaProviderStatus().pipe(
        Effect.provideService(ServerSettingsService, serverSettings),
      ),
    });
  }),
);
