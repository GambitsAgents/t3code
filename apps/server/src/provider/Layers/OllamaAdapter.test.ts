import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

import * as NodeServices from "@effect/platform-node/NodeServices";
import { ThreadId } from "@t3tools/contracts";
import { assert, describe, it } from "@effect/vitest";
import { Effect, Fiber, Layer, Stream } from "effect";
import { afterEach, vi } from "vitest";

vi.mock("../ollama/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../ollama/client")>();
  return {
    ...actual,
    streamOllamaChat: vi.fn(),
  };
});

import { ServerConfig } from "../../config.ts";
import { ServerSettingsService } from "../../serverSettings.ts";
import { OllamaAdapter } from "../Services/OllamaAdapter.ts";
import { streamOllamaChat } from "../ollama/client";
import { makeOllamaAdapterLive } from "./OllamaAdapter.ts";

const mockedStreamOllamaChat = vi.mocked(streamOllamaChat);
const THREAD_ID = ThreadId.make("thread-ollama-1");
const tempDirs = new Set<string>();

function makeHarness() {
  const cwd = mkdtempSync(path.join(os.tmpdir(), "ollama-adapter-cwd-"));
  tempDirs.add(cwd);

  return {
    cwd,
    layer: makeOllamaAdapterLive().pipe(
      Layer.provideMerge(ServerConfig.layerTest(cwd, { prefix: "ollama-adapter-base-" })),
      Layer.provideMerge(
        ServerSettingsService.layerTest({
          providers: {
            ollama: {
              enabled: true,
              connections: [
                {
                  id: "local",
                  name: "Local",
                  baseUrl: "http://127.0.0.1:11434",
                  authMode: "none",
                  apiKey: "",
                  customModels: [],
                  isDefault: true,
                  requestTimeoutMs: 120_000,
                },
              ],
            },
          },
        }),
      ),
      Layer.provideMerge(NodeServices.layer),
    ),
  };
}

afterEach(() => {
  mockedStreamOllamaChat.mockReset();
  for (const dir of tempDirs) {
    rmSync(dir, { recursive: true, force: true });
    tempDirs.delete(dir);
  }
});

describe("OllamaAdapterLive", () => {
  it.effect("persists tool items in thread snapshots and supports rollback", () => {
    const harness = makeHarness();

    mockedStreamOllamaChat.mockImplementation(async function* ({ messages }) {
      const hasToolResult = messages.some((message) => message.role === "tool");
      if (!hasToolResult) {
        yield {
          message: {
            role: "assistant",
            tool_calls: [
              {
                function: {
                  name: "write_file",
                  arguments: {
                    path: "notes.txt",
                    content: "hello from ollama",
                  },
                },
              },
            ],
          },
        };
        return;
      }

      yield {
        message: {
          role: "assistant",
          content: "Done.",
        },
        done_reason: "stop",
      };
    });

    return Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;
      const session = yield* adapter.startSession({
        threadId: THREAD_ID,
        provider: "ollama",
        runtimeMode: "full-access",
        cwd: harness.cwd,
      });

      const completedFiber = yield* Stream.filter(
        adapter.streamEvents,
        (event) => event.type === "turn.completed",
      ).pipe(Stream.runHead, Effect.forkChild);

      const started = yield* adapter.sendTurn({
        threadId: session.threadId,
        input: "write a note",
        attachments: [],
      });

      const completed = yield* Fiber.join(completedFiber);
      assert.equal(completed._tag, "Some");
      if (completed._tag === "Some" && completed.value.type === "turn.completed") {
        assert.equal(String(completed.value.turnId), String(started.turnId));
        assert.equal(completed.value.payload.state, "completed");
      }

      const thread = yield* adapter.readThread(session.threadId);
      const firstItem = thread.turns[0]?.items[0] as
        | {
            id: string;
            type: string;
            title: string;
            status: string;
            detail?: string;
            data?: unknown;
          }
        | undefined;
      assert.equal(thread.turns.length, 1);
      assert.deepStrictEqual(thread.turns[0]?.items, [
        {
          id: firstItem?.id,
          type: "file_change",
          title: "File change",
          status: "completed",
          detail: "notes.txt",
          data: {
            toolName: "write_file",
            output: "Wrote notes.txt",
          },
        },
      ]);

      const rolledBack = yield* adapter.rollbackThread(session.threadId, 1);
      assert.equal(rolledBack.turns.length, 0);
    }).pipe(Effect.provide(harness.layer));
  });

  it.effect("emits canonical abort events when interrupting an in-flight turn", () => {
    const harness = makeHarness();
    let signalReady!: () => void;
    const streamStarted = new Promise<void>((resolve) => {
      signalReady = resolve;
    });

    mockedStreamOllamaChat.mockImplementation(async function* ({ signal }) {
      signalReady();
      yield {
        message: {
          role: "assistant",
          content: "Working...",
        },
      };

      await new Promise<void>((_resolve, reject) => {
        if (signal?.aborted) {
          const error = new Error("aborted");
          error.name = "AbortError";
          reject(error);
          return;
        }
        signal?.addEventListener(
          "abort",
          () => {
            const error = new Error("aborted");
            error.name = "AbortError";
            reject(error);
          },
          { once: true },
        );
      });
    });

    return Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;
      yield* adapter.startSession({
        threadId: THREAD_ID,
        provider: "ollama",
        runtimeMode: "full-access",
        cwd: harness.cwd,
      });

      const interruptEventsFiber = yield* Stream.filter(
        adapter.streamEvents,
        (event) => event.type === "turn.aborted" || event.type === "task.completed",
      ).pipe(Stream.take(2), Stream.runCollect, Effect.forkChild);

      yield* adapter.sendTurn({
        threadId: THREAD_ID,
        input: "keep working",
        attachments: [],
      });

      yield* Effect.promise(() => streamStarted);
      yield* adapter.interruptTurn(THREAD_ID);

      const events = Array.from(yield* Fiber.join(interruptEventsFiber));
      assert.deepStrictEqual(
        events.map((event) => event.type),
        ["turn.aborted", "task.completed"],
      );
      const completed = events[1];
      assert.equal(completed?.type, "task.completed");
      if (completed?.type === "task.completed") {
        assert.equal(completed.payload.status, "stopped");
      }

      const sessions = yield* adapter.listSessions();
      assert.equal(sessions[0]?.status, "ready");
      assert.equal(sessions[0]?.lastError, undefined);
    }).pipe(Effect.provide(harness.layer));
  });
});
