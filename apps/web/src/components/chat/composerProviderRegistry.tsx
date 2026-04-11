import {
  type ProviderKind,
  type ProviderModelOptions,
  type ScopedThreadRef,
  type ServerProvider,
  type ServerProviderModel,
} from "@t3tools/contracts";
import { isClaudeUltrathinkPrompt, resolveEffort } from "@t3tools/shared/model";
import type { ReactNode } from "react";
import type { DraftId } from "../../composerDraftStore";
import { useComposerDraftStore } from "../../composerDraftStore";
import { getProviderModelCapabilities } from "../../providerModels";
import { TraitsMenuContent, TraitsPicker } from "./TraitsPicker";
import {
  normalizeClaudeModelOptionsWithCapabilities,
  normalizeCodexModelOptionsWithCapabilities,
  normalizeOllamaModelOptions,
} from "@t3tools/shared/model";
import type { UnifiedSettings } from "@t3tools/contracts/settings";
import { getOllamaConnectionOptions, resolveOllamaConnectionId } from "../../ollamaConnections";
import { OllamaConnectionPicker } from "./OllamaConnectionPicker";

export type ComposerProviderStateInput = {
  provider: ProviderKind;
  model: string;
  models: ReadonlyArray<ServerProviderModel>;
  prompt: string;
  modelOptions: ProviderModelOptions | null | undefined;
};

function OllamaTraitsPicker(props: {
  threadRef?: ScopedThreadRef;
  draftId?: DraftId;
  providerSnapshot?: ServerProvider;
  settings: UnifiedSettings;
  modelOptions: ProviderModelOptions["ollama"] | undefined;
}) {
  const setProviderModelOptions = useComposerDraftStore((store) => store.setProviderModelOptions);
  const target = props.threadRef ?? props.draftId;
  if (!target) {
    return null;
  }

  return (
    <OllamaConnectionPicker
      connections={getOllamaConnectionOptions({
        settings: props.settings,
        provider: props.providerSnapshot,
      })}
      selectedConnectionId={resolveOllamaConnectionId(
        props.settings,
        props.modelOptions?.connectionId,
      )}
      onConnectionChange={(connectionId) => {
        setProviderModelOptions(target, "ollama", { connectionId }, { persistSticky: true });
      }}
    />
  );
}

export type ComposerProviderState = {
  provider: ProviderKind;
  promptEffort: string | null;
  modelOptionsForDispatch: ProviderModelOptions[ProviderKind] | undefined;
  composerFrameClassName?: string;
  composerSurfaceClassName?: string;
  modelPickerIconClassName?: string;
};

type ProviderRegistryEntry = {
  getState: (input: ComposerProviderStateInput) => ComposerProviderState;
  renderTraitsMenuContent: (input: {
    threadRef?: ScopedThreadRef;
    draftId?: DraftId;
    providerSnapshot?: ServerProvider;
    settings: UnifiedSettings;
    model: string;
    models: ReadonlyArray<ServerProviderModel>;
    modelOptions: ProviderModelOptions[ProviderKind] | undefined;
    prompt: string;
    onPromptChange: (prompt: string) => void;
  }) => ReactNode;
  renderTraitsPicker: (input: {
    threadRef?: ScopedThreadRef;
    draftId?: DraftId;
    providerSnapshot?: ServerProvider;
    settings: UnifiedSettings;
    model: string;
    models: ReadonlyArray<ServerProviderModel>;
    modelOptions: ProviderModelOptions[ProviderKind] | undefined;
    prompt: string;
    onPromptChange: (prompt: string) => void;
  }) => ReactNode;
};

function hasComposerTraitsTarget(input: {
  threadRef: ScopedThreadRef | undefined;
  draftId: DraftId | undefined;
}): boolean {
  return input.threadRef !== undefined || input.draftId !== undefined;
}

function getProviderStateFromCapabilities(
  input: ComposerProviderStateInput,
): ComposerProviderState {
  const { provider, model, models, prompt, modelOptions } = input;
  const caps = getProviderModelCapabilities(models, model, provider);
  let promptEffort: string | null = null;
  let normalizedOptions: ProviderModelOptions[ProviderKind] | undefined;

  switch (provider) {
    case "codex": {
      const providerOptions = modelOptions?.codex;
      promptEffort = resolveEffort(caps, providerOptions?.reasoningEffort ?? null) ?? null;
      normalizedOptions = normalizeCodexModelOptionsWithCapabilities(caps, providerOptions);
      break;
    }
    case "claudeAgent": {
      const providerOptions = modelOptions?.claudeAgent;
      promptEffort = resolveEffort(caps, providerOptions?.effort ?? null) ?? null;
      normalizedOptions = normalizeClaudeModelOptionsWithCapabilities(caps, providerOptions);
      break;
    }
    case "ollama": {
      normalizedOptions = normalizeOllamaModelOptions(modelOptions?.ollama);
      break;
    }
  }

  // Ultrathink styling (driven by capabilities data, not provider identity)
  const ultrathinkActive =
    caps.promptInjectedEffortLevels.length > 0 && isClaudeUltrathinkPrompt(prompt);

  return {
    provider,
    promptEffort,
    modelOptionsForDispatch: normalizedOptions,
    ...(ultrathinkActive ? { composerFrameClassName: "ultrathink-frame" } : {}),
    ...(ultrathinkActive
      ? { composerSurfaceClassName: "shadow-[0_0_0_1px_rgba(255,255,255,0.04)_inset]" }
      : {}),
    ...(ultrathinkActive ? { modelPickerIconClassName: "ultrathink-chroma" } : {}),
  };
}

const composerProviderRegistry: Record<ProviderKind, ProviderRegistryEntry> = {
  codex: {
    getState: (input) => getProviderStateFromCapabilities(input),
    renderTraitsMenuContent: ({
      threadRef,
      draftId,
      settings: _settings,
      providerSnapshot: _providerSnapshot,
      model,
      models,
      modelOptions,
      prompt,
      onPromptChange,
    }) =>
      !hasComposerTraitsTarget({ threadRef, draftId }) ? null : (
        <TraitsMenuContent
          provider="codex"
          models={models}
          {...(threadRef ? { threadRef } : {})}
          {...(draftId ? { draftId } : {})}
          model={model}
          modelOptions={modelOptions}
          prompt={prompt}
          onPromptChange={onPromptChange}
        />
      ),
    renderTraitsPicker: ({
      threadRef,
      draftId,
      settings: _settings,
      providerSnapshot: _providerSnapshot,
      model,
      models,
      modelOptions,
      prompt,
      onPromptChange,
    }) =>
      !hasComposerTraitsTarget({ threadRef, draftId }) ? null : (
        <TraitsPicker
          provider="codex"
          models={models}
          {...(threadRef ? { threadRef } : {})}
          {...(draftId ? { draftId } : {})}
          model={model}
          modelOptions={modelOptions}
          prompt={prompt}
          onPromptChange={onPromptChange}
        />
      ),
  },
  claudeAgent: {
    getState: (input) => getProviderStateFromCapabilities(input),
    renderTraitsMenuContent: ({
      threadRef,
      draftId,
      settings: _settings,
      providerSnapshot: _providerSnapshot,
      model,
      models,
      modelOptions,
      prompt,
      onPromptChange,
    }) =>
      !hasComposerTraitsTarget({ threadRef, draftId }) ? null : (
        <TraitsMenuContent
          provider="claudeAgent"
          models={models}
          {...(threadRef ? { threadRef } : {})}
          {...(draftId ? { draftId } : {})}
          model={model}
          modelOptions={modelOptions}
          prompt={prompt}
          onPromptChange={onPromptChange}
        />
      ),
    renderTraitsPicker: ({
      threadRef,
      draftId,
      settings: _settings,
      providerSnapshot: _providerSnapshot,
      model,
      models,
      modelOptions,
      prompt,
      onPromptChange,
    }) =>
      !hasComposerTraitsTarget({ threadRef, draftId }) ? null : (
        <TraitsPicker
          provider="claudeAgent"
          models={models}
          {...(threadRef ? { threadRef } : {})}
          {...(draftId ? { draftId } : {})}
          model={model}
          modelOptions={modelOptions}
          prompt={prompt}
          onPromptChange={onPromptChange}
        />
      ),
  },
  ollama: {
    getState: (input) => getProviderStateFromCapabilities(input),
    renderTraitsMenuContent: ({ threadRef, draftId, providerSnapshot, settings, modelOptions }) => (
      <OllamaTraitsPicker
        {...(threadRef ? { threadRef } : {})}
        {...(draftId ? { draftId } : {})}
        {...(providerSnapshot ? { providerSnapshot } : {})}
        settings={settings}
        modelOptions={modelOptions as ProviderModelOptions["ollama"] | undefined}
      />
    ),
    renderTraitsPicker: ({ threadRef, draftId, providerSnapshot, settings, modelOptions }) => (
      <OllamaTraitsPicker
        {...(threadRef ? { threadRef } : {})}
        {...(draftId ? { draftId } : {})}
        {...(providerSnapshot ? { providerSnapshot } : {})}
        settings={settings}
        modelOptions={modelOptions as ProviderModelOptions["ollama"] | undefined}
      />
    ),
  },
};

export function getComposerProviderState(input: ComposerProviderStateInput): ComposerProviderState {
  return composerProviderRegistry[input.provider].getState(input);
}

export function renderProviderTraitsMenuContent(input: {
  provider: ProviderKind;
  threadRef?: ScopedThreadRef;
  draftId?: DraftId;
  providerSnapshot?: ServerProvider;
  settings: UnifiedSettings;
  model: string;
  models: ReadonlyArray<ServerProviderModel>;
  modelOptions: ProviderModelOptions[ProviderKind] | undefined;
  prompt: string;
  onPromptChange: (prompt: string) => void;
}): ReactNode {
  return composerProviderRegistry[input.provider].renderTraitsMenuContent({
    ...(input.threadRef ? { threadRef: input.threadRef } : {}),
    ...(input.draftId ? { draftId: input.draftId } : {}),
    ...(input.providerSnapshot ? { providerSnapshot: input.providerSnapshot } : {}),
    settings: input.settings,
    model: input.model,
    models: input.models,
    modelOptions: input.modelOptions,
    prompt: input.prompt,
    onPromptChange: input.onPromptChange,
  });
}

export function renderProviderTraitsPicker(input: {
  provider: ProviderKind;
  threadRef?: ScopedThreadRef;
  draftId?: DraftId;
  providerSnapshot?: ServerProvider;
  settings: UnifiedSettings;
  model: string;
  models: ReadonlyArray<ServerProviderModel>;
  modelOptions: ProviderModelOptions[ProviderKind] | undefined;
  prompt: string;
  onPromptChange: (prompt: string) => void;
}): ReactNode {
  return composerProviderRegistry[input.provider].renderTraitsPicker({
    ...(input.threadRef ? { threadRef: input.threadRef } : {}),
    ...(input.draftId ? { draftId: input.draftId } : {}),
    ...(input.providerSnapshot ? { providerSnapshot: input.providerSnapshot } : {}),
    settings: input.settings,
    model: input.model,
    models: input.models,
    modelOptions: input.modelOptions,
    prompt: input.prompt,
    onPromptChange: input.onPromptChange,
  });
}
