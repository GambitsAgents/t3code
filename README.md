# T3 Code

T3 Code is a minimal web GUI for coding agents, including Codex, Claude, and Ollama.

## Installation

> [!WARNING]
> T3 Code is still very early.
> Install and authenticate at least one provider before use:
>
> - Codex: install [Codex CLI](https://github.com/openai/codex) and run `codex login`
> - Claude: install Claude Code and run `claude auth login`
> - Ollama: install [Ollama](https://ollama.com/download), start it, and pull at least one model such as `ollama pull llama3`

### Run without installing

The published CLI route is:

```bash
npx t3
```

If `npx t3` does not work for you, run T3 Code from source instead.

## Run locally from source

### Prerequisites

- Node 24+
- [Bun 1.3.9+](https://bun.sh/)
- [mise](https://mise.jdx.dev/) if you want the repo-managed toolchain

### 1. Install dependencies

```bash
mise exec -- bun install
```

If you do not use `mise`, you can try:

```bash
bun install
```

### 2. Start the app

From the repo root:

```bash
mise exec -- bun run dev
```

That starts the server and web app together. By default:

- server: `http://localhost:3773`
- web app: `http://localhost:5733`

If the browser does not open automatically, open `http://localhost:5733` yourself.

### 3. Run only one side

Server only:

```bash
mise exec -- bun run dev:server
```

Web only:

```bash
mise exec -- bun run dev:web
```

## Test Ollama locally

### 1. Make sure Ollama is running

```bash
ollama serve
```

In another terminal, pull a model if you do not already have one:

```bash
ollama pull llama3
```

You can sanity-check the local Ollama host with:

```bash
curl http://127.0.0.1:11434/api/tags
```

### 2. Start T3 Code

```bash
mise exec -- bun run dev
```

### 3. Open settings and verify Ollama

In T3 Code:

1. Open Settings.
2. Go to the Providers section.
3. Click refresh providers.
4. Confirm Ollama shows up and the local connection reports your pulled models.

The default local connection is:

- name: `Local Ollama`
- base URL: `http://127.0.0.1:11434`

### 4. Start a thread with Ollama

1. In the composer, select `Ollama` as the provider.
2. Pick a discovered Ollama model such as `llama3`.
3. Send a prompt like `Summarize the files in this repo root.`

### 5. Test a remote Ollama host

If you want to test a non-local Ollama server:

1. Open Settings.
2. Add or edit the Ollama connection.
3. Set the remote base URL.
4. If needed, set auth mode to `bearer` and provide the API key.
5. Refresh providers and confirm the remote model list appears.

## Verify your local build

From the repo root:

```bash
mise exec -- bun run fmt
mise exec -- bun run lint
mise exec -- bun run typecheck
```

### Desktop app

Install the latest version of the desktop app from [GitHub Releases](https://github.com/pingdotgg/t3code/releases), or from your favorite package registry:

#### Windows (`winget`)

```bash
winget install T3Tools.T3Code
```

#### macOS (Homebrew)

```bash
brew install --cask t3-code
```

#### Arch Linux (AUR)

```bash
yay -S t3code-bin
```

## Some notes

We are very very early in this project. Expect bugs.

We are not accepting contributions yet.

Observability guide: [docs/observability.md](./docs/observability.md)

## If you REALLY want to contribute still.... read this first

Read [CONTRIBUTING.md](./CONTRIBUTING.md) before opening an issue or PR.

Need support? Join the [Discord](https://discord.gg/jn4EGJjrvv).
