import {
  DEFAULT_MODEL_BY_PROVIDER,
  ModelSelection,
  type ModelSelection as ModelSelectionType,
  type ProviderKind,
} from "@t3tools/contracts";
import { Effect, Schema } from "effect";

const decodeModelSelection = Schema.decodeUnknownSync(ModelSelection);

export const getFallbackModelSelection = (): ModelSelectionType => ({
  provider: "codex",
  model: DEFAULT_MODEL_BY_PROVIDER.codex,
});

export const isKnownProviderKind = (providerName: string): providerName is ProviderKind =>
  providerName === "codex" || providerName === "claudeAgent";

export const decodePersistedModelSelection = (
  raw: string,
  options: {
    readonly context: string;
    readonly fallback: ModelSelectionType;
  },
): Effect.Effect<ModelSelectionType, never> =>
  Effect.gen(function* () {
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch (error: unknown) {
      yield* Effect.logWarning("invalid persisted model selection JSON, using fallback", {
        context: options.context,
        raw,
        cause: error,
      });
      return options.fallback;
    }

    try {
      return decodeModelSelection(parsed);
    } catch (error: unknown) {
      yield* Effect.logWarning("unknown persisted model selection, using fallback", {
        context: options.context,
        raw,
        cause: error,
      });
      return options.fallback;
    }
  });

export const decodePersistedOptionalModelSelection = (
  raw: string | null,
  options: {
    readonly context: string;
  },
): Effect.Effect<ModelSelectionType | null, never> =>
  raw === null
    ? Effect.succeed(null)
    : Effect.gen(function* () {
        let parsed: unknown;
        try {
          parsed = JSON.parse(raw);
        } catch (error: unknown) {
          yield* Effect.logWarning("invalid persisted model selection JSON, clearing selection", {
            context: options.context,
            raw,
            cause: error,
          });
          return null;
        }

        try {
          return decodeModelSelection(parsed);
        } catch (error: unknown) {
          yield* Effect.logWarning("unknown persisted model selection, clearing selection", {
            context: options.context,
            raw,
            cause: error,
          });
          return null;
        }
      });
