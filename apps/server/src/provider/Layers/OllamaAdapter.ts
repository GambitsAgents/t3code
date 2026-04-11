import { readFile, mkdir, writeFile, readdir } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";

import type {
  CanonicalRequestType,
  ModelSelection,
  ProviderApprovalDecision,
  ProviderRuntimeEvent,
  ProviderSendTurnInput,
  ProviderSession,
  ProviderTurnStartResult,
  ProviderUserInputAnswers,
  RuntimeItemId,
  RuntimeRequestId,
  RuntimeTaskId,
  ThreadId,
  TurnId,
  UserInputQuestion,
} from "@t3tools/contracts";
import {
  EventId,
  RuntimeTaskId as RuntimeTaskIdSchema,
  TurnId as TurnIdSchema,
} from "@t3tools/contracts";
import { Effect, Fiber, Layer, Queue, Ref, Stream } from "effect";

import {
  ProviderAdapterRequestError,
  ProviderAdapterSessionClosedError,
  ProviderAdapterSessionNotFoundError,
  type ProviderAdapterError,
} from "../Errors.ts";
import { OllamaAdapter, type OllamaAdapterShape } from "../Services/OllamaAdapter.ts";
import { ServerConfig } from "../../config.ts";
import { ServerSettingsService } from "../../serverSettings.ts";
import {
  streamOllamaChat,
  resolveOllamaConnection,
  type OllamaChatMessage,
  type OllamaChatTool,
} from "../ollama/client";
import { resolveAttachmentPathById } from "../../attachmentStore.ts";
import { runProcess } from "../../processRunner.ts";

const PROVIDER = "ollama" as const;
const MAX_TOOL_ROUNDS = 8;
const MAX_TRANSCRIPT_MESSAGES = 40;

type RuntimeItemType =
  | "assistant_message"
  | "command_execution"
  | "file_change"
  | "dynamic_tool_call"
  | "plan";

interface OllamaTurnSnapshot {
  readonly id: TurnId;
  readonly items: ReadonlyArray<unknown>;
  readonly transcriptLength: number;
}

interface OllamaRuntimeItemSnapshot {
  readonly id: RuntimeItemId;
  readonly type: RuntimeItemType;
  readonly title: string;
  readonly status: "inProgress" | "completed" | "failed" | "declined";
  readonly detail?: string;
  readonly data?: unknown;
}

interface PendingApprovalState {
  readonly requestType: CanonicalRequestType;
  readonly deferred: {
    readonly await: Promise<ProviderApprovalDecision>;
    resolve: (value: ProviderApprovalDecision) => void;
  };
}

interface PendingUserInputState {
  readonly questions: ReadonlyArray<UserInputQuestion>;
  readonly deferred: {
    readonly await: Promise<ProviderUserInputAnswers>;
    resolve: (value: ProviderUserInputAnswers) => void;
  };
}

interface OllamaSessionContext {
  session: ProviderSession;
  transcript: OllamaChatMessage[];
  turns: OllamaTurnSnapshot[];
  connectionId: string | null;
  activeTurnId: TurnId | null;
  activeTaskId: RuntimeTaskId | null;
  activeTurnItems: OllamaRuntimeItemSnapshot[];
  runningFiber: Fiber.Fiber<void, ProviderAdapterError> | null;
  abortController: AbortController | null;
  pendingApprovals: Map<string, PendingApprovalState>;
  pendingUserInputs: Map<string, PendingUserInputState>;
  approvedForSession: Set<CanonicalRequestType>;
  interruptedTurnId: TurnId | null;
  stopped: boolean;
}

class OllamaInterruptedError extends Error {
  readonly _tag = "OllamaInterruptedError";

  constructor(readonly reason: string) {
    super(reason);
    this.name = "OllamaInterruptedError";
  }
}

interface ResumeCursorState {
  readonly transcript?: ReadonlyArray<OllamaChatMessage>;
  readonly turns?: ReadonlyArray<OllamaTurnSnapshot>;
  readonly connectionId?: string | null;
  readonly model?: string | null;
}

function now(): string {
  return new Date().toISOString();
}

function makeDeferred<T>() {
  let resolve!: (value: T) => void;
  const awaitPromise = new Promise<T>((innerResolve) => {
    resolve = innerResolve;
  });
  return { await: awaitPromise, resolve };
}

function asTurnId(value: string): TurnId {
  return TurnIdSchema.make(value);
}

function asRuntimeTaskId(value: string): RuntimeTaskId {
  return RuntimeTaskIdSchema.make(value);
}

function runtimeRequestId(value: string): RuntimeRequestId {
  return value as RuntimeRequestId;
}

function runtimeItemId(value: string): RuntimeItemId {
  return value as RuntimeItemId;
}

function compactTranscript(
  transcript: ReadonlyArray<OllamaChatMessage>,
): ReadonlyArray<OllamaChatMessage> {
  if (transcript.length <= MAX_TRANSCRIPT_MESSAGES) {
    return transcript;
  }
  const dropped = transcript.slice(0, transcript.length - MAX_TRANSCRIPT_MESSAGES + 1);
  const kept = transcript.slice(transcript.length - MAX_TRANSCRIPT_MESSAGES + 1);
  const summary = dropped
    .map((message) => `${message.role}: ${message.content ?? ""}`.trim())
    .filter((value) => value.length > 0)
    .join("\n")
    .slice(0, 4_000);
  return [
    {
      role: "system",
      content: `Compacted transcript summary:\n${summary}`,
    },
    ...kept,
  ];
}

function buildSystemPrompt(runtimeMode: ProviderSession["runtimeMode"]): string {
  return [
    "You are T3 Code's Ollama coding agent.",
    "Prefer using tools to inspect files, read code, run commands, edit files, update plans, and ask for clarification.",
    "Use write_file for file modifications and run_command for shell commands.",
    "When you need user input, call ask_user_question with structured questions.",
    `Current runtime mode: ${runtimeMode}.`,
  ].join("\n");
}

function approvalRequestTypeForTool(name: string): CanonicalRequestType | null {
  switch (name) {
    case "run_command":
      return "exec_command_approval";
    case "write_file":
      return "apply_patch_approval";
    case "read_file":
    case "list_files":
      return "file_read_approval";
    default:
      return null;
  }
}

function itemTypeForTool(name: string): RuntimeItemType {
  switch (name) {
    case "run_command":
      return "command_execution";
    case "write_file":
      return "file_change";
    case "update_plan":
      return "plan";
    default:
      return "dynamic_tool_call";
  }
}

function titleForTool(name: string): string {
  switch (name) {
    case "run_command":
      return "Ran command";
    case "write_file":
      return "File change";
    case "read_file":
      return "Read file";
    case "list_files":
      return "Listed files";
    case "update_plan":
      return "Updated plan";
    case "ask_user_question":
      return "Requested input";
    default:
      return "Tool call";
  }
}

function extractPlanMarkdown(text: string): string | null {
  const match = text.match(/<proposed_plan>\s*([\s\S]*?)\s*<\/proposed_plan>/i);
  return match?.[1]?.trim() || null;
}

function isAbortError(error: unknown): boolean {
  if (error instanceof OllamaInterruptedError) {
    return true;
  }
  return (
    typeof error === "object" &&
    error !== null &&
    "name" in error &&
    (error as { name?: unknown }).name === "AbortError"
  );
}

function appendTurnItem(context: OllamaSessionContext, item: OllamaRuntimeItemSnapshot): void {
  context.activeTurnItems = [...context.activeTurnItems, item];
}

function updateTurnItem(
  context: OllamaSessionContext,
  itemId: RuntimeItemId,
  patch: Partial<OllamaRuntimeItemSnapshot>,
): void {
  context.activeTurnItems = context.activeTurnItems.map((item) =>
    item.id === itemId ? { ...item, ...patch } : item,
  );
}

function parseToolArguments(
  toolName: string,
  rawArguments: Record<string, unknown> | string,
): Record<string, unknown> {
  if (typeof rawArguments !== "string") {
    return rawArguments ?? {};
  }
  try {
    const parsed = JSON.parse(rawArguments) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Tool arguments must decode to an object.");
    }
    return parsed as Record<string, unknown>;
  } catch (error) {
    throw new Error(
      `Invalid JSON arguments for tool '${toolName}': ${
        error instanceof Error ? error.message : String(error)
      }`,
      { cause: error },
    );
  }
}

async function readAttachmentImages(
  attachmentsDir: string,
  attachments: ProviderSendTurnInput["attachments"],
): Promise<ReadonlyArray<string>> {
  const images: string[] = [];
  for (const attachment of attachments ?? []) {
    if (attachment.type !== "image") continue;
    const attachmentPath = resolveAttachmentPathById({
      attachmentsDir,
      attachmentId: attachment.id,
    });
    if (!attachmentPath) {
      continue;
    }
    try {
      const file = await readFile(attachmentPath);
      images.push(file.toString("base64"));
    } catch {
      // Ignore missing attachments so the rest of the turn can proceed.
    }
  }
  return images;
}

function validatePath(cwd: string, relativePath: string): string {
  const resolved = path.resolve(cwd, relativePath);
  const normalizedCwd = path.resolve(cwd);
  if (resolved !== normalizedCwd && !resolved.startsWith(`${normalizedCwd}${path.sep}`)) {
    throw new Error(`Path escapes workspace root: ${relativePath}`);
  }
  return resolved;
}

async function listFiles(
  cwd: string,
  relativePath: string | undefined,
  query: string | undefined,
): Promise<string> {
  const root = validatePath(cwd, relativePath?.trim() || ".");
  const entries = await readdir(root, { withFileTypes: true });
  const results = entries
    .map((entry) => `${entry.isDirectory() ? "dir" : "file"} ${entry.name}`)
    .filter((value) => (query ? value.toLowerCase().includes(query.toLowerCase()) : true))
    .slice(0, 200);
  return results.join("\n");
}

async function readWorkspaceFile(cwd: string, relativePath: string): Promise<string> {
  const resolved = validatePath(cwd, relativePath);
  return readFile(resolved, "utf8");
}

async function writeWorkspaceFile(
  cwd: string,
  relativePath: string,
  content: string,
): Promise<string> {
  const resolved = validatePath(cwd, relativePath);
  await mkdir(path.dirname(resolved), { recursive: true });
  await writeFile(resolved, content, "utf8");
  return `Wrote ${relativePath}`;
}

async function runShellCommand(cwd: string, command: string): Promise<string> {
  const result =
    process.platform === "win32"
      ? await runProcess("cmd", ["/d", "/s", "/c", command], { cwd, allowNonZeroExit: true })
      : await runProcess("zsh", ["-lc", command], { cwd, allowNonZeroExit: true });
  return [`exit_code=${result.code ?? "null"}`, result.stdout.trim(), result.stderr.trim()]
    .filter((value) => value.length > 0)
    .join("\n");
}

function baseEvent(input: {
  readonly threadId: ThreadId;
  readonly turnId?: TurnId;
  readonly itemId?: RuntimeItemId;
  readonly requestId?: RuntimeRequestId;
}) {
  return {
    eventId: EventId.make(randomUUID()),
    provider: PROVIDER,
    threadId: input.threadId,
    createdAt: now(),
    ...(input.turnId ? { turnId: input.turnId } : {}),
    ...(input.itemId ? { itemId: input.itemId } : {}),
    ...(input.requestId ? { requestId: input.requestId } : {}),
  };
}

export interface OllamaAdapterLiveOptions {}

const makeOllamaAdapter = Effect.fn("makeOllamaAdapter")(function* (
  _options?: OllamaAdapterLiveOptions,
) {
  const runtimeEventQueue = yield* Queue.unbounded<ProviderRuntimeEvent>();
  const sessionsRef = yield* Ref.make(new Map<ThreadId, OllamaSessionContext>());
  const serverSettings = yield* ServerSettingsService;
  const serverConfig = yield* ServerConfig;

  const offerRuntimeEvent = (event: ProviderRuntimeEvent) =>
    Queue.offer(runtimeEventQueue, event).pipe(Effect.asVoid);

  const getSession = Effect.fn("getOllamaSession")(function* (threadId: ThreadId) {
    const sessions = yield* Ref.get(sessionsRef);
    const session = sessions.get(threadId);
    if (!session) {
      return yield* new ProviderAdapterSessionNotFoundError({ provider: PROVIDER, threadId });
    }
    if (session.session.status === "closed") {
      return yield* new ProviderAdapterSessionClosedError({ provider: PROVIDER, threadId });
    }
    return session;
  });

  const persistSession = (context: OllamaSessionContext) =>
    Ref.update(sessionsRef, (sessions) => {
      const next = new Map(sessions);
      next.set(context.session.threadId, context);
      return next;
    });

  const resolveRuntimeConnection = Effect.fn("resolveOllamaRuntimeConnection")(function* (
    modelSelection: ModelSelection | undefined,
    existingConnectionId?: string | null,
  ) {
    const ollamaSettings = yield* serverSettings.getSettings.pipe(
      Effect.map((settings) => settings.providers.ollama),
      Effect.mapError(
        (error) =>
          new ProviderAdapterRequestError({
            provider: PROVIDER,
            method: "resolveConnection",
            detail: error.message,
          }),
      ),
    );
    const connection = resolveOllamaConnection(
      ollamaSettings,
      modelSelection?.provider === "ollama"
        ? (modelSelection.options?.connectionId ?? existingConnectionId)
        : existingConnectionId,
    );
    if (!connection) {
      return yield* new ProviderAdapterRequestError({
        provider: PROVIDER,
        method: "resolveConnection",
        detail: "No Ollama connection is configured for this thread.",
      });
    }
    return connection;
  });

  const emitApprovalRequest = Effect.fn("emitApprovalRequest")(function* (input: {
    readonly context: OllamaSessionContext;
    readonly turnId: TurnId;
    readonly requestType: CanonicalRequestType;
    readonly detail: string;
  }) {
    const requestIdRaw = randomUUID();
    const deferred = makeDeferred<ProviderApprovalDecision>();
    input.context.pendingApprovals.set(requestIdRaw, {
      requestType: input.requestType,
      deferred,
    });
    yield* offerRuntimeEvent({
      ...baseEvent({
        threadId: input.context.session.threadId,
        turnId: input.turnId,
        requestId: runtimeRequestId(requestIdRaw),
      }),
      type: "request.opened",
      payload: {
        requestType: input.requestType,
        detail: input.detail,
      },
    });
    const decision = yield* Effect.promise(() => deferred.await);
    input.context.pendingApprovals.delete(requestIdRaw);
    yield* offerRuntimeEvent({
      ...baseEvent({
        threadId: input.context.session.threadId,
        turnId: input.turnId,
        requestId: runtimeRequestId(requestIdRaw),
      }),
      type: "request.resolved",
      payload: {
        requestType: input.requestType,
        decision,
      },
    });
    return decision;
  });

  const emitUserInputRequest = Effect.fn("emitUserInputRequest")(function* (input: {
    readonly context: OllamaSessionContext;
    readonly turnId: TurnId;
    readonly questions: ReadonlyArray<UserInputQuestion>;
  }) {
    const requestIdRaw = randomUUID();
    const deferred = makeDeferred<ProviderUserInputAnswers>();
    input.context.pendingUserInputs.set(requestIdRaw, { questions: input.questions, deferred });
    yield* offerRuntimeEvent({
      ...baseEvent({
        threadId: input.context.session.threadId,
        turnId: input.turnId,
        requestId: runtimeRequestId(requestIdRaw),
      }),
      type: "user-input.requested",
      payload: {
        questions: input.questions,
      },
    });
    const answers = yield* Effect.promise(() => deferred.await);
    input.context.pendingUserInputs.delete(requestIdRaw);
    yield* offerRuntimeEvent({
      ...baseEvent({
        threadId: input.context.session.threadId,
        turnId: input.turnId,
        requestId: runtimeRequestId(requestIdRaw),
      }),
      type: "user-input.resolved",
      payload: {
        answers,
      },
    });
    return answers;
  });

  const executeTool = Effect.fn("executeOllamaTool")(function* (input: {
    readonly context: OllamaSessionContext;
    readonly turnId: TurnId;
    readonly toolName: string;
    readonly args: Record<string, unknown>;
  }) {
    const itemId = runtimeItemId(randomUUID());
    const itemType = itemTypeForTool(input.toolName);
    const detail =
      typeof input.args.path === "string"
        ? input.args.path
        : typeof input.args.command === "string"
          ? input.args.command
          : undefined;

    yield* offerRuntimeEvent({
      ...baseEvent({ threadId: input.context.session.threadId, turnId: input.turnId, itemId }),
      type: "item.started",
      payload: {
        itemType,
        title: titleForTool(input.toolName),
        ...(detail ? { detail } : {}),
        status: "inProgress",
      },
    });
    appendTurnItem(input.context, {
      id: itemId,
      type: itemType,
      title: titleForTool(input.toolName),
      status: "inProgress",
      ...(detail ? { detail } : {}),
      data: {
        toolName: input.toolName,
      },
    });

    const approvalType = approvalRequestTypeForTool(input.toolName);
    if (
      approvalType &&
      input.context.session.runtimeMode === "approval-required" &&
      !input.context.approvedForSession.has(approvalType)
    ) {
      const decision = yield* emitApprovalRequest({
        context: input.context,
        turnId: input.turnId,
        requestType: approvalType,
        detail: detail ?? input.toolName,
      });
      if (decision === "decline" || decision === "cancel") {
        yield* offerRuntimeEvent({
          ...baseEvent({ threadId: input.context.session.threadId, turnId: input.turnId, itemId }),
          type: "item.completed",
          payload: {
            itemType,
            title: titleForTool(input.toolName),
            ...(detail ? { detail } : {}),
            status: "declined",
          },
        });
        updateTurnItem(input.context, itemId, { status: "declined" });
        return `Tool execution declined: ${input.toolName}`;
      }
      if (decision === "acceptForSession") {
        input.context.approvedForSession.add(approvalType);
      }
    }

    const cwd = input.context.session.cwd ?? process.cwd();
    let resultText: string;
    try {
      resultText = yield* Effect.gen(function* () {
        switch (input.toolName) {
          case "list_files":
            return yield* Effect.promise(() =>
              listFiles(
                cwd,
                typeof input.args.path === "string" ? input.args.path : undefined,
                typeof input.args.query === "string" ? input.args.query : undefined,
              ),
            );
          case "read_file":
            return yield* Effect.promise(() =>
              readWorkspaceFile(cwd, String(input.args.path ?? "")),
            );
          case "write_file":
            return yield* Effect.promise(() =>
              writeWorkspaceFile(
                cwd,
                String(input.args.path ?? ""),
                typeof input.args.content === "string" ? input.args.content : "",
              ),
            );
          case "run_command":
            return yield* Effect.promise(() =>
              runShellCommand(
                cwd,
                typeof input.args.command === "string" ? input.args.command : "",
              ),
            );
          case "update_plan": {
            const explanation =
              typeof input.args.explanation === "string" ? input.args.explanation : null;
            const plan = Array.isArray(input.args.plan)
              ? input.args.plan
                  .filter(
                    (
                      step,
                    ): step is { step: string; status: "pending" | "inProgress" | "completed" } =>
                      typeof step === "object" &&
                      step !== null &&
                      typeof (step as { step?: unknown }).step === "string" &&
                      ((step as { status?: unknown }).status === "pending" ||
                        (step as { status?: unknown }).status === "inProgress" ||
                        (step as { status?: unknown }).status === "completed"),
                  )
                  .map((step) => ({ step: step.step, status: step.status }))
              : [];
            yield* offerRuntimeEvent({
              ...baseEvent({ threadId: input.context.session.threadId, turnId: input.turnId }),
              type: "turn.plan.updated",
              payload: {
                ...(explanation ? { explanation } : {}),
                plan,
              },
            });
            return "Plan updated.";
          }
          case "ask_user_question": {
            const questions = Array.isArray(input.args.questions)
              ? input.args.questions.filter(
                  (question): question is UserInputQuestion =>
                    typeof question === "object" &&
                    question !== null &&
                    typeof (question as { id?: unknown }).id === "string" &&
                    typeof (question as { header?: unknown }).header === "string" &&
                    typeof (question as { question?: unknown }).question === "string" &&
                    Array.isArray((question as { options?: unknown }).options),
                )
              : [];
            const answers = yield* emitUserInputRequest({
              context: input.context,
              turnId: input.turnId,
              questions,
            });
            return JSON.stringify(answers, null, 2);
          }
          default:
            return `Unsupported tool: ${input.toolName}`;
        }
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      updateTurnItem(input.context, itemId, {
        status: "failed",
        data: {
          toolName: input.toolName,
          error: message,
        },
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: input.context.session.threadId, turnId: input.turnId, itemId }),
        type: "item.completed",
        payload: {
          itemType,
          title: titleForTool(input.toolName),
          ...(detail ? { detail } : {}),
          status: "failed",
          data: {
            toolName: input.toolName,
            error: message,
          },
        },
      });
      resultText = `Tool execution failed: ${message}`;
    }

    yield* offerRuntimeEvent({
      ...baseEvent({ threadId: input.context.session.threadId, turnId: input.turnId, itemId }),
      type: "item.completed",
      payload: {
        itemType,
        title: titleForTool(input.toolName),
        ...(detail ? { detail } : {}),
        status: "completed",
        data: {
          toolName: input.toolName,
        },
      },
    });
    updateTurnItem(input.context, itemId, {
      status: "completed",
      data: {
        toolName: input.toolName,
        output: resultText,
      },
    });
    return resultText;
  });

  const tools: ReadonlyArray<OllamaChatTool> = [
    {
      type: "function",
      function: {
        name: "list_files",
        description: "List files or directories within the workspace.",
        parameters: {
          type: "object",
          properties: {
            path: { type: "string" },
            query: { type: "string" },
          },
        },
      },
    },
    {
      type: "function",
      function: {
        name: "read_file",
        description: "Read a UTF-8 text file from the workspace.",
        parameters: {
          type: "object",
          required: ["path"],
          properties: {
            path: { type: "string" },
          },
        },
      },
    },
    {
      type: "function",
      function: {
        name: "write_file",
        description: "Write a UTF-8 text file in the workspace.",
        parameters: {
          type: "object",
          required: ["path", "content"],
          properties: {
            path: { type: "string" },
            content: { type: "string" },
          },
        },
      },
    },
    {
      type: "function",
      function: {
        name: "run_command",
        description: "Run a shell command in the current workspace.",
        parameters: {
          type: "object",
          required: ["command"],
          properties: {
            command: { type: "string" },
          },
        },
      },
    },
    {
      type: "function",
      function: {
        name: "update_plan",
        description: "Update the active implementation plan for the current turn.",
        parameters: {
          type: "object",
          properties: {
            explanation: { type: "string" },
            plan: {
              type: "array",
              items: {
                type: "object",
                required: ["step", "status"],
                properties: {
                  step: { type: "string" },
                  status: { type: "string", enum: ["pending", "inProgress", "completed"] },
                },
              },
            },
          },
        },
      },
    },
    {
      type: "function",
      function: {
        name: "ask_user_question",
        description: "Ask the user one or more structured questions and wait for answers.",
        parameters: {
          type: "object",
          required: ["questions"],
          properties: {
            questions: {
              type: "array",
              items: {
                type: "object",
                required: ["id", "header", "question", "options"],
                properties: {
                  id: { type: "string" },
                  header: { type: "string" },
                  question: { type: "string" },
                  options: {
                    type: "array",
                    items: {
                      type: "object",
                      required: ["label", "description"],
                      properties: {
                        label: { type: "string" },
                        description: { type: "string" },
                      },
                    },
                  },
                },
              },
            },
          },
        },
      },
    },
  ];

  const runTurn = (context: OllamaSessionContext, input: ProviderSendTurnInput, turnId: TurnId) =>
    Effect.gen(function* () {
      const connection = yield* resolveRuntimeConnection(
        input.modelSelection,
        context.connectionId,
      );
      context.connectionId = connection.id;
      context.activeTurnId = turnId;
      context.activeTurnItems = [];
      context.session = {
        ...context.session,
        model:
          input.modelSelection?.provider === "ollama"
            ? input.modelSelection.model
            : (context.session.model ?? "llama3"),
        activeTurnId: turnId,
        status: "running",
        updatedAt: now(),
      };
      yield* persistSession(context);

      const taskId = asRuntimeTaskId(randomUUID());
      context.activeTaskId = taskId;
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId }),
        type: "session.state.changed",
        payload: { state: "running" },
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId, turnId }),
        type: "turn.started",
        payload: context.session.model ? { model: context.session.model } : {},
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId, turnId }),
        type: "task.started",
        payload: {
          taskId,
          description: "Running Ollama turn",
          taskType: "ollama-turn",
        },
      });

      const attachmentImages = yield* Effect.promise(() =>
        readAttachmentImages(serverConfig.attachmentsDir, input.attachments),
      );
      const userContent = input.input?.trim() || "";
      if (userContent.length > 0 || attachmentImages.length > 0) {
        context.transcript.push({
          role: "user",
          content: userContent,
          ...(attachmentImages.length > 0 ? { images: attachmentImages } : {}),
        });
      }
      context.transcript = [...compactTranscript(context.transcript)];

      let finalChunkMeta: { promptEvalCount?: number; evalCount?: number; doneReason?: string } =
        {};
      let finalAssistantText = "";
      for (let round = 0; round < MAX_TOOL_ROUNDS; round += 1) {
        let assistantText = "";
        const assistantToolCalls: Array<{ name: string; args: Record<string, unknown> }> = [];
        context.abortController = new AbortController();
        const messages: OllamaChatMessage[] = [
          { role: "system", content: buildSystemPrompt(context.session.runtimeMode) },
          ...context.transcript,
        ];

        yield* Effect.promise(async () => {
          const streamInput = {
            connection,
            model: context.session.model ?? "llama3",
            messages,
            tools,
            ...(context.abortController ? { signal: context.abortController.signal } : {}),
          };
          for await (const part of streamOllamaChat(streamInput)) {
            finalChunkMeta = {
              ...(typeof part.prompt_eval_count === "number"
                ? { promptEvalCount: part.prompt_eval_count }
                : {}),
              ...(typeof part.eval_count === "number" ? { evalCount: part.eval_count } : {}),
              ...(typeof part.done_reason === "string" ? { doneReason: part.done_reason } : {}),
            };
            const message = part.message;
            if (typeof message?.content === "string" && message.content.length > 0) {
              assistantText += message.content;
              finalAssistantText = assistantText;
              await Effect.runPromise(
                offerRuntimeEvent({
                  ...baseEvent({ threadId: context.session.threadId, turnId }),
                  type: "content.delta",
                  payload: {
                    streamKind: "assistant_text",
                    delta: message.content,
                  },
                }),
              );
            }
            if (Array.isArray(message?.tool_calls)) {
              for (const toolCall of message.tool_calls) {
                const fn = toolCall.function;
                if (typeof fn?.name !== "string") continue;
                const args = parseToolArguments(fn.name, fn.arguments ?? {});
                assistantToolCalls.push({ name: fn.name, args });
              }
            }
          }
        });

        if (assistantToolCalls.length === 0) {
          if (assistantText.length > 0) {
            context.transcript.push({ role: "assistant", content: assistantText });
          }
          break;
        }

        context.transcript.push({
          role: "assistant",
          ...(assistantText.length > 0 ? { content: assistantText } : {}),
          tool_calls: assistantToolCalls.map((toolCall) => ({
            function: {
              name: toolCall.name,
              arguments: toolCall.args,
            },
          })),
        });

        for (const toolCall of assistantToolCalls) {
          const resultText = yield* executeTool({
            context,
            turnId,
            toolName: toolCall.name,
            args: toolCall.args,
          });
          context.transcript.push({
            role: "tool",
            tool_name: toolCall.name,
            content: resultText,
          });
        }

        context.transcript = [...compactTranscript(context.transcript)];
      }

      const finalPlanMarkdown = extractPlanMarkdown(finalAssistantText);
      if (finalPlanMarkdown) {
        yield* offerRuntimeEvent({
          ...baseEvent({ threadId: context.session.threadId, turnId }),
          type: "turn.proposed.completed",
          payload: {
            planMarkdown: finalPlanMarkdown,
          },
        });
      }

      const promptEvalCount = finalChunkMeta.promptEvalCount;
      const evalCount = finalChunkMeta.evalCount;
      if ((promptEvalCount ?? 0) > 0 || (evalCount ?? 0) > 0) {
        yield* offerRuntimeEvent({
          ...baseEvent({ threadId: context.session.threadId, turnId }),
          type: "thread.token-usage.updated",
          payload: {
            usage: {
              usedTokens: (promptEvalCount ?? 0) + (evalCount ?? 0),
              ...(promptEvalCount !== undefined ? { inputTokens: promptEvalCount } : {}),
              ...(evalCount !== undefined ? { outputTokens: evalCount } : {}),
            },
          },
        });
      }

      context.turns.push({
        id: turnId,
        items: context.activeTurnItems,
        transcriptLength: context.transcript.length,
      });
      context.session = {
        ...context.session,
        status: "ready",
        activeTurnId: undefined,
        resumeCursor: {
          transcript: context.transcript,
          turns: context.turns,
          connectionId: context.connectionId,
          model: context.session.model ?? null,
        } satisfies ResumeCursorState,
        updatedAt: now(),
      };
      context.activeTurnId = null;
      context.activeTaskId = null;
      context.activeTurnItems = [];
      context.interruptedTurnId = null;
      context.runningFiber = null;
      context.abortController = null;
      yield* persistSession(context);
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId, turnId }),
        type: "task.completed",
        payload: {
          taskId,
          status: "completed",
          summary: "Ollama turn completed",
        },
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId, turnId }),
        type: "turn.completed",
        payload: {
          state: "completed",
          ...(finalChunkMeta.doneReason ? { stopReason: finalChunkMeta.doneReason } : {}),
        },
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId }),
        type: "session.state.changed",
        payload: { state: "ready" },
      });
    }).pipe((effect) =>
      Effect.catch(effect, (error: unknown) => {
        const message = error instanceof Error ? error.message : "Ollama turn failed.";
        return Effect.gen(function* () {
          const interrupted =
            isAbortError(error) ||
            (context.interruptedTurnId !== null &&
              context.activeTurnId !== null &&
              context.interruptedTurnId === context.activeTurnId);

          if (interrupted) {
            context.session = {
              ...context.session,
              status: "ready",
              activeTurnId: undefined,
              updatedAt: now(),
            };
            context.activeTurnId = null;
            context.activeTaskId = null;
            context.activeTurnItems = [];
            context.interruptedTurnId = null;
            context.runningFiber = null;
            context.abortController = null;
            yield* persistSession(context);
            return yield* new ProviderAdapterRequestError({
              provider: PROVIDER,
              method: "sendTurn",
              detail: "Ollama turn interrupted.",
            });
          }

          context.session = {
            ...context.session,
            status: "error",
            lastError: message,
            activeTurnId: undefined,
            updatedAt: now(),
          };
          context.activeTurnId = null;
          context.activeTaskId = null;
          context.activeTurnItems = [];
          context.interruptedTurnId = null;
          context.runningFiber = null;
          context.abortController = null;
          yield* persistSession(context);
          yield* offerRuntimeEvent({
            ...baseEvent({ threadId: context.session.threadId, turnId }),
            type: "runtime.error",
            payload: {
              message,
              class: "provider_error",
            },
          });
          yield* offerRuntimeEvent({
            ...baseEvent({ threadId: context.session.threadId, turnId }),
            type: "turn.completed",
            payload: {
              state: "failed",
              errorMessage: message,
            },
          });
          yield* offerRuntimeEvent({
            ...baseEvent({ threadId: context.session.threadId }),
            type: "session.state.changed",
            payload: {
              state: "error",
              reason: message,
            },
          });
          return yield* new ProviderAdapterRequestError({
            provider: PROVIDER,
            method: "sendTurn",
            detail: message,
          });
        });
      }),
    );

  const startSession: OllamaAdapterShape["startSession"] = Effect.fn("ollamaStartSession")(
    function* (input) {
      const createdAt = now();
      const resume = (input.resumeCursor ?? {}) as ResumeCursorState;
      const context: OllamaSessionContext = {
        session: {
          provider: PROVIDER,
          status: "ready",
          runtimeMode: input.runtimeMode,
          ...(input.cwd ? { cwd: input.cwd } : {}),
          ...(input.modelSelection?.provider === "ollama"
            ? { model: input.modelSelection.model }
            : resume.model
              ? { model: resume.model }
              : {}),
          threadId: input.threadId,
          ...(resume ? { resumeCursor: resume } : {}),
          createdAt,
          updatedAt: createdAt,
        },
        transcript: [...(resume.transcript ?? [])],
        turns: [...(resume.turns ?? [])],
        connectionId:
          input.modelSelection?.provider === "ollama"
            ? (input.modelSelection.options?.connectionId ?? resume.connectionId ?? null)
            : (resume.connectionId ?? null),
        activeTurnId: null,
        activeTaskId: null,
        activeTurnItems: [],
        runningFiber: null,
        abortController: null,
        pendingApprovals: new Map(),
        pendingUserInputs: new Map(),
        approvedForSession: new Set(),
        interruptedTurnId: null,
        stopped: false,
      };
      yield* persistSession(context);
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: input.threadId }),
        type: "session.started",
        payload: resume ? { resume } : {},
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: input.threadId }),
        type: "thread.started",
        payload: {},
      });
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: input.threadId }),
        type: "session.state.changed",
        payload: { state: "ready" },
      });
      return context.session;
    },
  );

  const sendTurn: OllamaAdapterShape["sendTurn"] = Effect.fn("ollamaSendTurn")(function* (input) {
    const context = yield* getSession(input.threadId);
    const turnId = asTurnId(randomUUID());
    const fiber = yield* Effect.forkDetach(runTurn(context, input, turnId));
    context.runningFiber = fiber;
    yield* persistSession(context);
    return {
      threadId: input.threadId,
      turnId,
      ...(context.session.resumeCursor ? { resumeCursor: context.session.resumeCursor } : {}),
    } satisfies ProviderTurnStartResult;
  });

  const interruptTurn: OllamaAdapterShape["interruptTurn"] = Effect.fn("ollamaInterruptTurn")(
    function* (threadId) {
      const context = yield* getSession(threadId);
      const activeTurnId = context.activeTurnId;
      const activeTaskId = context.activeTaskId;
      if (activeTurnId) {
        context.interruptedTurnId = activeTurnId;
      }
      if (context.abortController && !context.abortController.signal.aborted) {
        context.abortController.abort();
      }
      if (context.runningFiber) {
        yield* Fiber.interrupt(context.runningFiber);
      }
      if (activeTurnId) {
        yield* offerRuntimeEvent({
          ...baseEvent({ threadId: context.session.threadId, turnId: activeTurnId }),
          type: "turn.aborted",
          payload: {
            reason: "Interrupted by user",
          },
        });
      }
      if (activeTurnId && activeTaskId) {
        yield* offerRuntimeEvent({
          ...baseEvent({ threadId: context.session.threadId, turnId: activeTurnId }),
          type: "task.completed",
          payload: {
            taskId: activeTaskId,
            status: "stopped",
            summary: "Ollama turn interrupted",
          },
        });
      }
      context.session = {
        ...context.session,
        status: "ready",
        activeTurnId: undefined,
        updatedAt: now(),
      };
      context.activeTurnId = null;
      context.activeTaskId = null;
      context.activeTurnItems = [];
      context.runningFiber = null;
      context.abortController = null;
      yield* persistSession(context);
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId: context.session.threadId }),
        type: "session.state.changed",
        payload: { state: "ready" },
      });
    },
  );

  const respondToRequest: OllamaAdapterShape["respondToRequest"] = Effect.fn(
    "ollamaRespondToRequest",
  )(function* (threadId, requestId, decision) {
    const context = yield* getSession(threadId);
    const pending = context.pendingApprovals.get(String(requestId));
    if (pending) {
      pending.deferred.resolve(decision);
    }
  });

  const respondToUserInput: OllamaAdapterShape["respondToUserInput"] = Effect.fn(
    "ollamaRespondToUserInput",
  )(function* (threadId, requestId, answers) {
    const context = yield* getSession(threadId);
    const pending = context.pendingUserInputs.get(String(requestId));
    if (pending) {
      pending.deferred.resolve(answers);
    }
  });

  const stopSession: OllamaAdapterShape["stopSession"] = Effect.fn("ollamaStopSession")(
    function* (threadId) {
      const sessions = yield* Ref.get(sessionsRef);
      const context = sessions.get(threadId);
      if (!context) return;
      if (context.abortController && !context.abortController.signal.aborted) {
        context.abortController.abort();
      }
      if (context.runningFiber) {
        yield* Fiber.interrupt(context.runningFiber);
      }
      context.session = {
        ...context.session,
        status: "closed",
        activeTurnId: undefined,
        updatedAt: now(),
      };
      context.activeTurnId = null;
      context.activeTaskId = null;
      context.activeTurnItems = [];
      context.interruptedTurnId = null;
      context.runningFiber = null;
      context.abortController = null;
      yield* persistSession(context);
      yield* offerRuntimeEvent({
        ...baseEvent({ threadId }),
        type: "session.exited",
        payload: {
          reason: "Session stopped",
          exitKind: "graceful",
        },
      });
    },
  );

  const listSessions: OllamaAdapterShape["listSessions"] = () =>
    Ref.get(sessionsRef).pipe(
      Effect.map((sessions) => Array.from(sessions.values()).map((session) => session.session)),
    );

  const hasSession: OllamaAdapterShape["hasSession"] = (threadId) =>
    Ref.get(sessionsRef).pipe(Effect.map((sessions) => sessions.has(threadId)));

  const readThread: OllamaAdapterShape["readThread"] = Effect.fn("ollamaReadThread")(
    function* (threadId) {
      const context = yield* getSession(threadId);
      return {
        threadId,
        turns: context.turns.map((turn) => ({ id: turn.id, items: turn.items })),
      };
    },
  );

  const rollbackThread: OllamaAdapterShape["rollbackThread"] = Effect.fn("ollamaRollbackThread")(
    function* (threadId, numTurns) {
      const context = yield* getSession(threadId);
      if (numTurns > 0) {
        context.turns = context.turns.slice(0, Math.max(0, context.turns.length - numTurns));
        const transcriptLength = context.turns.at(-1)?.transcriptLength ?? 0;
        context.transcript = context.transcript.slice(0, transcriptLength);
        context.session = {
          ...context.session,
          resumeCursor: {
            transcript: context.transcript,
            turns: context.turns,
            connectionId: context.connectionId,
            model: context.session.model ?? null,
          } satisfies ResumeCursorState,
          updatedAt: now(),
        };
        yield* persistSession(context);
      }
      return {
        threadId,
        turns: context.turns.map((turn) => ({ id: turn.id, items: turn.items })),
      };
    },
  );

  const stopAll: OllamaAdapterShape["stopAll"] = () =>
    Ref.get(sessionsRef).pipe(
      Effect.flatMap((sessions) =>
        Effect.forEach(Array.from(sessions.keys()), (threadId) => stopSession(threadId), {
          concurrency: "unbounded",
        }).pipe(Effect.asVoid),
      ),
    );

  return {
    provider: PROVIDER,
    capabilities: {
      sessionModelSwitch: "in-session",
    },
    startSession,
    sendTurn,
    interruptTurn,
    respondToRequest,
    respondToUserInput,
    stopSession,
    listSessions,
    hasSession,
    readThread,
    rollbackThread,
    stopAll,
    get streamEvents() {
      return Stream.fromQueue(runtimeEventQueue);
    },
  } satisfies OllamaAdapterShape;
});

export const OllamaAdapterLive = Layer.effect(OllamaAdapter, makeOllamaAdapter());

export function makeOllamaAdapterLive(options?: OllamaAdapterLiveOptions) {
  return Layer.effect(OllamaAdapter, makeOllamaAdapter(options));
}
