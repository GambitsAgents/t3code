import { Effect, Layer, Schema } from "effect";

import { OllamaModelSelection, TextGenerationError } from "@t3tools/contracts";
import { sanitizeBranchFragment, sanitizeFeatureBranchName } from "@t3tools/shared/git";

import { type TextGenerationShape, TextGeneration } from "../Services/TextGeneration.ts";
import {
  buildBranchNamePrompt,
  buildCommitMessagePrompt,
  buildPrContentPrompt,
  buildThreadTitlePrompt,
} from "../Prompts.ts";
import { sanitizeCommitSubject, sanitizePrTitle, sanitizeThreadTitle } from "../Utils.ts";
import { ServerSettingsService } from "../../serverSettings.ts";
import { resolveOllamaConnection, streamOllamaChat } from "../../provider/ollama/client.ts";

const makeOllamaTextGeneration = Effect.gen(function* () {
  const serverSettingsService = yield* Effect.service(ServerSettingsService);

  const runOllamaJson = Effect.fn("runOllamaJson")(function* <S extends Schema.Top>({
    operation,
    cwd: _cwd,
    prompt,
    outputSchema,
    modelSelection,
  }: {
    operation:
      | "generateCommitMessage"
      | "generatePrContent"
      | "generateBranchName"
      | "generateThreadTitle";
    cwd: string;
    prompt: string;
    outputSchema: S;
    modelSelection: OllamaModelSelection;
  }): Effect.fn.Return<S["Type"], TextGenerationError, S["DecodingServices"]> {
    const settings = yield* serverSettingsService.getSettings.pipe(
      Effect.mapError(
        (cause) =>
          new TextGenerationError({
            operation,
            detail: "Failed to load server settings.",
            cause,
          }),
      ),
    );
    const connection = resolveOllamaConnection(
      settings.providers.ollama,
      modelSelection.options?.connectionId,
    );
    if (!connection) {
      return yield* new TextGenerationError({
        operation,
        detail: "No Ollama connection is configured for text generation.",
      });
    }

    let responseText = "";
    yield* Effect.tryPromise({
      try: async () => {
        for await (const chunk of streamOllamaChat({
          connection,
          model: modelSelection.model,
          messages: [{ role: "user", content: prompt }],
        })) {
          if (typeof chunk.message?.content === "string") {
            responseText += chunk.message.content;
          }
        }
      },
      catch: (cause) =>
        new TextGenerationError({
          operation,
          detail:
            typeof cause === "object" &&
            cause !== null &&
            "message" in cause &&
            typeof cause.message === "string"
              ? cause.message
              : "Ollama request failed.",
          cause,
        }),
    });

    const raw = responseText
      .trim()
      .replace(/^```json\n?/, "")
      .replace(/\n?```$/, "");
    const parsed = yield* Effect.try({
      try: () => JSON.parse(raw) as unknown,
      catch: (cause) =>
        new TextGenerationError({
          operation,
          detail: "Ollama returned invalid JSON.",
          cause,
        }),
    });

    return yield* Schema.decodeUnknownEffect(outputSchema)(parsed).pipe(
      Effect.mapError(
        (cause) =>
          new TextGenerationError({
            operation,
            detail: "Ollama returned invalid structured output.",
            cause,
          }),
      ),
    );
  });

  const generateCommitMessage: TextGenerationShape["generateCommitMessage"] = Effect.fn(
    "OllamaTextGeneration.generateCommitMessage",
  )(function* (input) {
    if (input.modelSelection.provider !== "ollama") {
      return yield* new TextGenerationError({
        operation: "generateCommitMessage",
        detail: "Ollama text generation requires an Ollama model selection.",
      });
    }
    const { prompt, outputSchema } = buildCommitMessagePrompt({
      branch: input.branch,
      stagedSummary: input.stagedSummary,
      stagedPatch: input.stagedPatch,
      includeBranch: input.includeBranch === true,
    });
    const result = yield* runOllamaJson({
      operation: "generateCommitMessage",
      cwd: input.cwd,
      prompt,
      outputSchema,
      modelSelection: input.modelSelection,
    });
    return {
      subject: sanitizeCommitSubject(result.subject),
      body: result.body.trim(),
      ...(input.includeBranch && "branch" in result && typeof result.branch === "string"
        ? { branch: sanitizeFeatureBranchName(sanitizeBranchFragment(result.branch)) }
        : {}),
    };
  });

  const generatePrContent: TextGenerationShape["generatePrContent"] = Effect.fn(
    "OllamaTextGeneration.generatePrContent",
  )(function* (input) {
    if (input.modelSelection.provider !== "ollama") {
      return yield* new TextGenerationError({
        operation: "generatePrContent",
        detail: "Ollama text generation requires an Ollama model selection.",
      });
    }
    const { prompt, outputSchema } = buildPrContentPrompt(input);
    const result = yield* runOllamaJson({
      operation: "generatePrContent",
      cwd: input.cwd,
      prompt,
      outputSchema,
      modelSelection: input.modelSelection,
    });
    return {
      title: sanitizePrTitle(result.title),
      body: result.body.trim(),
    };
  });

  const generateBranchName: TextGenerationShape["generateBranchName"] = Effect.fn(
    "OllamaTextGeneration.generateBranchName",
  )(function* (input) {
    if (input.modelSelection.provider !== "ollama") {
      return yield* new TextGenerationError({
        operation: "generateBranchName",
        detail: "Ollama text generation requires an Ollama model selection.",
      });
    }
    const { prompt, outputSchema } = buildBranchNamePrompt(input);
    const result = yield* runOllamaJson({
      operation: "generateBranchName",
      cwd: input.cwd,
      prompt,
      outputSchema,
      modelSelection: input.modelSelection,
    });
    return {
      branch: sanitizeFeatureBranchName(sanitizeBranchFragment(result.branch)),
    };
  });

  const generateThreadTitle: TextGenerationShape["generateThreadTitle"] = Effect.fn(
    "OllamaTextGeneration.generateThreadTitle",
  )(function* (input) {
    if (input.modelSelection.provider !== "ollama") {
      return yield* new TextGenerationError({
        operation: "generateThreadTitle",
        detail: "Ollama text generation requires an Ollama model selection.",
      });
    }
    const { prompt, outputSchema } = buildThreadTitlePrompt(input);
    const result = yield* runOllamaJson({
      operation: "generateThreadTitle",
      cwd: input.cwd,
      prompt,
      outputSchema,
      modelSelection: input.modelSelection,
    });
    return {
      title: sanitizeThreadTitle(result.title),
    };
  });

  return {
    generateCommitMessage,
    generatePrContent,
    generateBranchName,
    generateThreadTitle,
  } satisfies TextGenerationShape;
});

export const OllamaTextGenerationLive = Layer.effect(TextGeneration, makeOllamaTextGeneration);
