import { describe, expect, it } from "vitest";
import { DEFAULT_UNIFIED_SETTINGS } from "@t3tools/contracts/settings";
import {
  createOllamaConnectionDraft,
  parseOllamaCustomModelsInput,
  removeOllamaConnection,
  resolveOllamaConnectionId,
  setDefaultOllamaConnection,
  upsertOllamaConnection,
} from "./ollamaConnections";

describe("ollamaConnections", () => {
  it("creates a default draft for the first connection", () => {
    const draft = createOllamaConnectionDraft([]);

    expect(draft).toMatchObject({
      id: "ollama",
      name: "Ollama 1",
      baseUrl: "http://127.0.0.1:11434",
      isDefault: true,
    });
  });

  it("enforces a single default connection when switching defaults", () => {
    const connections = [
      {
        id: "local",
        name: "Local",
        baseUrl: "http://127.0.0.1:11434",
        authMode: "none" as const,
        apiKey: "",
        customModels: [],
        isDefault: true,
        requestTimeoutMs: 120_000,
      },
      {
        id: "remote",
        name: "Remote",
        baseUrl: "https://ollama.example.com",
        authMode: "bearer" as const,
        apiKey: "secret",
        customModels: [],
        isDefault: false,
        requestTimeoutMs: 120_000,
      },
    ];

    const next = setDefaultOllamaConnection(connections, "remote");

    expect(next.find((connection) => connection.id === "local")?.isDefault).toBe(false);
    expect(next.find((connection) => connection.id === "remote")?.isDefault).toBe(true);
  });

  it("reassigns a default when removing the current default connection", () => {
    const connections = [
      {
        id: "local",
        name: "Local",
        baseUrl: "http://127.0.0.1:11434",
        authMode: "none" as const,
        apiKey: "",
        customModels: [],
        isDefault: true,
        requestTimeoutMs: 120_000,
      },
      {
        id: "remote",
        name: "Remote",
        baseUrl: "https://ollama.example.com",
        authMode: "bearer" as const,
        apiKey: "secret",
        customModels: [],
        isDefault: false,
        requestTimeoutMs: 120_000,
      },
    ];

    const next = removeOllamaConnection(connections, "local");

    expect(next).toHaveLength(1);
    expect(next[0]).toMatchObject({
      id: "remote",
      isDefault: true,
    });
  });

  it("falls back to the configured default when the selected connection is missing", () => {
    const settings = {
      ...DEFAULT_UNIFIED_SETTINGS,
      providers: {
        ...DEFAULT_UNIFIED_SETTINGS.providers,
        ollama: {
          ...DEFAULT_UNIFIED_SETTINGS.providers.ollama,
          connections: [
            {
              id: "local",
              name: "Local",
              baseUrl: "http://127.0.0.1:11434",
              authMode: "none" as const,
              apiKey: "",
              customModels: [],
              isDefault: false,
              requestTimeoutMs: 120_000,
            },
            {
              id: "remote",
              name: "Remote",
              baseUrl: "https://ollama.example.com",
              authMode: "bearer" as const,
              apiKey: "secret",
              customModels: [],
              isDefault: true,
              requestTimeoutMs: 120_000,
            },
          ],
        },
      },
    };

    expect(resolveOllamaConnectionId(settings, "missing")).toBe("remote");
  });

  it("parses custom models from lines or comma-separated input", () => {
    expect(parseOllamaCustomModelsInput("llama3\nqwen3:14b, llama3 , mistral")).toEqual([
      "llama3",
      "qwen3:14b",
      "mistral",
    ]);
  });

  it("upserts a connection by id without creating duplicates", () => {
    const base = createOllamaConnectionDraft([]);
    const next = upsertOllamaConnection([base], {
      ...base,
      name: "Renamed",
    });

    expect(next).toHaveLength(1);
    expect(next[0]?.name).toBe("Renamed");
  });
});
