# LLauncher - Agent Model Launcher

A Python CLI tool to launch and manage multiple `llama-server` (from llama.cpp) instances, each configured for a specific AI "agent" (e.g., `brain`, `coder`, `researcher`).

Each agent runs on its own port with tailored parameters like context size, GPU layers, threads, and extra flags.

## Features

- Start/stop/restart individual agents or all at once (`--all`)
- Status dashboard with Rich tables
- Log viewing and following
- Cache/PID cleanup
- PID-based process management with `psutil`
- Configurable via `config.yaml`
- Beautiful terminal output

## Installation

```bash
# Clone or create in project dir
python3 -m venv venv
source venv/bin/activate
pip install pyyaml psutil rich typer textual
chmod +x llauncher
```

The `./llauncher` wrapper script handles the venv.

## Quick Start

1. Edit `config.yaml`:
   - Update `model` paths to your actual `.gguf` files (download from HuggingFace, e.g. via `llama.cpp` tools or Ollama).
   - Adjust `ngl` (GPU layers), ports, context sizes based on your hardware.
   - Customize `extra_flags`.

2. Run interactive setup (creates dirs, guides config):
   ```bash
   ./llauncher setup
   ```
   (Choose options to add/edit agents, or launch TUI)

3. Check agents (list now includes status, status shows only running by default):
   ```bash
   ./llauncher list
   ./llauncher status --all
   ```

4. Start an agent:
   ```bash
   ./llauncher start brain
   # or
   ./llauncher start --all
   ```

5. Use the servers:
   - Brain: http://localhost:8081
   - Coder: http://localhost:8082
   - etc.
   - Compatible with OpenAI client libraries by setting `base_url`.

6. Stop:
   ```bash
   ./llauncher stop brain
   # or ./llauncher stop --all --force
   ```

## Available Commands

- `start [AGENT] [--all] [--verbose]`: Launch server(s)
- `stop [AGENT] [--all] [--force|--kill]`: Stop server(s)
- `restart [AGENT] [--all]`: Restart
- `status [--all]`: Show *only running agents* by default (use `--all` to include stopped)
- `list`: List *all* agents with runtime status in table
- `logs AGENT [--follow] [--lines N]`: View or tail logs
- `clear-cache [AGENT] [--all]`: Clean stale PIDs and agent caches
- `setup`: Interactive menu guiding through adding/removing agents, settings, TUI

## Configuration (`config.yaml`)

See the provided `config.yaml`. Key points:
- `llama_server_bin`: Path to `llama-server` binary (must be built with server support).
- Per-agent: `model`, `port`, `ctx_size`, `ngl` (n-gpu-layers), `threads`, `extra_flags`.
- Directories under `~/.llauncher/` for PIDs, logs, cache.
- Update model paths! Example models:
  - General: `llama-3.1-8B-Instruct.Q5_K_M.gguf`
  - Coder: specialized code model
  - Researcher: larger context model

**Note**: System prompts are passed via the Chat Completions API (`role: "system"`) rather than server flags.

## Process Management

- Uses PID files in `~/.llauncher/pids/`
- `psutil` to verify processes are alive and are `llama-server`
- Logs redirected to `~/.llauncher/logs/{agent}.log`
- Graceful shutdown with SIGTERM, fallback to SIGKILL

## Helpful Tips

- Build llama.cpp with `make LLAMA_SERVER=1` or use prebuilts.
- For multiple models, ensure enough VRAM (use lower `ngl` for some).
- Integrate with tools like LangChain, LlamaIndex, or custom agent frameworks by pointing to the local ports.
- Monitor with `./llauncher status` and `./llauncher logs brain --follow`
- Add more agents to config.yaml easily (e.g. `analyst`, `writer`).

## Flags Summary (as requested)

- `--start --brain` → `llauncher start brain`
- `--stop --brain` → `llauncher stop brain`
- `--all`, `--restart`, `--clear-cache`, `--status`, `--force`, `--follow`, `--verbose`, etc.
- Additional: `list`, `logs`, `setup`

This provides comprehensive agent-based model management for local LLM workflows.

## Extending

- Add more params to `build_server_command()` (e.g. `--rope-scale`, `--flash-attn` already supported via extra_flags).
- Add `healthcheck` command that curls the /health endpoint.
- Support for different backends or Docker.

Enjoy managing your AI agents!
