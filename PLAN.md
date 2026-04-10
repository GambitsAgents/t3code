# Plan: Add Ollama (localhost) as an LLM Provider

## Summary

This plan outlines the steps required to integrate Ollama, running on `localhost`, as a first-class LLM provider in T3 Code. This involves updating shared contracts, implementing a new server-side provider that communicates with Ollama's REST API, and updating the web UI for configuration.

## Changes

### 1. Shared Contracts (`packages/contracts`)

The core orchestration and model schemas must be updated to recognize `ollama` as a valid `ProviderKind` and allow for Ollama-specific model selection options (e.g., base URL and model name).

- **`packages/contracts/src/orchestration.ts`**:
  - Add `"ollata"` to the `ProviderKind` literal type.
- **`packages/contracts/src/model.ts`**:
  - Add `OllamaModelOptions` schema (e.g., `baseUrl: string`, `model: string`).
  - Update `ProviderModelOptions` to include the optional `ollama` key.
  - Add `ollama` to `DEFAULT_MODEL_BY_PROVIDER` (e.g., pointing to a common model like `llama3`).
  - Update `PROVIDER_DISPLAY_NAMES` to include `"Ollama"`.

### 2. Server Implementation (`apps/server`)

A new provider implementation is needed. Unlike the `codex` provider which manages a child process (`app-server`), the `ollama` provider will act as an HTTP client communicating with the Ollama REST API.

- **New Service: `apps/server/src/provider/ollamaProvider.ts`**:
  - Implement the `ServerProvider` interface.
  - Use `makeManagedServerProvider` to handle settings updates.
  - Implement `startSession`: Map the request to an Ollata API call.
  - Implement `sendTurn`: Transform `ProviderSendTurnInput` into an Ollata `/api/generate` or `/api/chat` request.
  - Implement `interruptTurn`: Handle cancellation via `AbortController` on the HTTP request.
  - Handle streaming responses by parsing the Ollata NDJSON stream and emitting `ProviderEvent`s (e.g., `textDelta`).
- **Update `apps/server/src/provider/`**:
  - Register the new `ollama` provider within the server's provider management logic.

### 3. Web UI Implementation (`apps/web`)

The UI must be updated to allow users to configure the Ollata endpoint and select models.

- **Configuration UI**:
  - Update the provider settings/selection component to show Ollata-specific options when `ollama` is selected (e.g., an input field for `baseUrl`).
- **Model Selection**:
  - Ensure the model dropdown/input correctly reflects the `OllamaModelOptions` structure.

## Test Cases and Scenarios

- **Scenario: Successful Turn**: User sends a message; server calls Ollama; Ollata streams response; UI renders tokens.
- **Scenario: Connection Error**: Ollama is not running; server captures error; UI displays `session/error` event.
- **Scenario: Configuration Change**: User changes Ollama `baseUrl` in UI; `streamSettings` triggers `applySnapshot` on server; provider is refreshed.
- **Scenario: Interruption**: User interrupts a running turn; server aborts the ongoing HTTP request to Olloma.

## Assumptions

- Ollama is running on a reachable address (default `http://localhost:11434`).
- The Ollata API follows the standard `/api/chat` or `/api/generate` specification.
