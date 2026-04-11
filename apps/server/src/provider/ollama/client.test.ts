import { afterEach, describe, expect, it, vi } from "vitest";
import { probeOllamaConnection, resolveOllamaConnection, resolveOllamaBaseUrl } from "./client";

const BASE_CONNECTION = {
  id: "local",
  name: "Local",
  baseUrl: "http://127.0.0.1:11434/",
  authMode: "none" as const,
  apiKey: "",
  customModels: [],
  isDefault: true,
  requestTimeoutMs: 5000,
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ollama client", () => {
  it("trims trailing slashes from base urls", () => {
    expect(resolveOllamaBaseUrl("http://127.0.0.1:11434///")).toBe("http://127.0.0.1:11434");
  });

  it("falls back to the default connection when the requested id is missing", () => {
    const connection = resolveOllamaConnection(
      {
        connections: [
          { ...BASE_CONNECTION, id: "local", isDefault: false },
          {
            ...BASE_CONNECTION,
            id: "remote",
            name: "Remote",
            baseUrl: "https://ollama.example.com",
            isDefault: true,
          },
        ],
      },
      "missing",
    );

    expect(connection?.id).toBe("remote");
  });

  it("probes a healthy host and merges custom models with discovered tags", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ version: "0.7.1" }), { status: 200 }))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            models: [{ name: "llama3.2:latest" }, { name: "qwen3:8b" }],
          }),
          { status: 200 },
        ),
      );
    vi.stubGlobal("fetch", fetchMock);

    const result = await probeOllamaConnection({
      ...BASE_CONNECTION,
      customModels: ["qwen3:14b", "llama3.2:latest"],
    });

    expect(result.connection).toMatchObject({
      id: "local",
      version: "0.7.1",
      status: "ready",
    });
    expect(result.connection.models.map((model) => model.slug)).toEqual([
      "llama3.2:latest",
      "qwen3:8b",
      "qwen3:14b",
    ]);
  });

  it("keeps custom models when the host reports none", async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ version: "0.7.1" }), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ models: [] }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    const result = await probeOllamaConnection({
      ...BASE_CONNECTION,
      customModels: ["qwen3:14b"],
    });

    expect(result.connection.status).toBe("ready");
    expect(result.connection.models.map((model) => model.slug)).toEqual(["qwen3:14b"]);
  });

  it("marks bearer-auth hosts unauthenticated on authorization failure", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response("unauthorized", {
        status: 401,
        statusText: "Unauthorized",
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const result = await probeOllamaConnection({
      ...BASE_CONNECTION,
      authMode: "bearer",
      apiKey: "secret",
    });

    expect(result.connection.status).toBe("error");
    expect(result.connection.auth).toMatchObject({
      status: "unauthenticated",
      type: "bearer",
    });
  });
});
