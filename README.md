# LLauncher — Agent Model Manager

A Python CLI + TUI tool for managing multiple [`llama-server`](https://github.com/ggerganov/llama.cpp) instances, each configured as a named AI agent (`brain`, `coder`, `researcher`, …). Agents are addressed by name through a built-in OpenAI-compatible proxy so your tooling never needs to know which port a model is on.

## Features

- **TUI dashboard** — live status, per-agent load/unload/reload, key bindings, log viewer, message inspector
- **Metrics** — gen tok/s, prompt-processing tok/s, and active request count polled every second from llama.cpp's Prometheus endpoint, smoothed with EMA
- **Built-in proxy** — OpenAI-compatible HTTP proxy on a single port; routes by `model` field, auto-starts agents on demand
- **llama-swap integration** — optional external [llama-swap](https://github.com/mostlygeek/llama-swap) backend as an alternative to the built-in proxy
- **Persistent vs ephemeral agents** — persistent agents stay loaded; ephemeral agents unload after an idle timeout
- **Orphan detection** — finds and kills stale `llama-server` processes left from previous sessions
- **Interactive agent config** — TUI form with model browser, no manual YAML editing required
- **Full CLI** — `start`, `stop`, `restart`, `status`, `list`, `logs`, `setup`, and more

---

## Screenshots

### Dashboard

Live status for all agents. Refreshes every 3 s; metrics (gen tok/s, pp tok/s, active requests) update every 1 s.

![Dashboard](screenshots/dashboard.svg)

| Column | Description |
|---|---|
| **Status** | `● RUNNING` / `○ UNLOADED` / `⏳ LOADING` / `✗ SWAP DOWN` |
| **Agent** | Agent name from config |
| **Persist** | `🔒 Persistent` (never auto-unloaded) or `⟳ Ephemeral` (idle timeout applies) |
| **Activity** | `● GENERATING n/total` when slots are busy, `○ IDLE` otherwise |
| **gen tok/s** | Generation throughput — reads `predicted_tokens_seconds` gauge from llama.cpp metrics, EMA-smoothed |
| **pp tok/s** | Prompt-processing throughput — reads `prompt_tokens_seconds` gauge |
| **Reqs** | Number of requests currently being processed (`requests_processing`) |
| **Model** | `.gguf` filename |
| **CTX** | Context window size |

**Dashboard key bindings:**

| Key | Action |
|---|---|
| `s` | Load selected agent |
| `x` | Unload selected agent |
| `R` | Reload (unload then load) selected agent |
| `p` | Toggle Persistent / Ephemeral for selected agent |
| `l` | Jump to Logs tab for selected agent |
| `c` | Open Configure form |
| `r` | Manual refresh |
| `k` | Kill orphaned llama-server processes |
| `q` | Quit |

---

### Logs

View the log file for any agent (or the proxy/swap server log) directly in the TUI. Use **Load** to read the current file and **Refresh** to re-read it.

![Logs](screenshots/logs.svg)

---

### Messages

Captures every inference request/response that flows through the built-in proxy. Shows timestamp, agent, a prompt preview, response preview, token counts (`prompt→completion`), and total latency in ms.

![Messages](screenshots/messages.svg)

---

### Configure tab

Entry point to the agent configuration form. Press `c` from anywhere or click **Open Configure Form**.

![Configure tab](screenshots/configure_tab.svg)

---

### Configure form

Browse models from your `models_dir`, set context size, GPU layers, threads, idle timeout, and extra flags. Load an existing agent to edit it or leave blank for a new one. Saves directly to `config.yaml`.

![Configure form](screenshots/configure_form.svg)

---

## Installation

```bash
git clone <repo>
cd llauncher
python3 -m venv venv
source venv/bin/activate
pip install pyyaml psutil rich typer textual
chmod +x llauncher
```

The `./llauncher` wrapper activates the venv automatically.

**Dependencies:**
- [llama.cpp](https://github.com/ggerganov/llama.cpp) — `llama-server` binary (must be on PATH or set `llama_server_bin` in config)
- Python ≥ 3.10

---

## Quick Start

```bash
# 1. Interactive setup — creates ~/.llauncher dirs, walks you through adding agents
./llauncher setup

# 2. Launch the TUI
./llauncher tui

# 3. Or use the CLI directly
./llauncher start brain
./llauncher status --all
./llauncher logs coder --follow
```

---

## Configuration (`config.yaml`)

```yaml
llama_server_bin: /usr/bin/llama-server   # path to llama-server binary
swap_bin: llama-swap                       # path to llama-swap binary (optional)
swap_port: 8080                            # port for the proxy / llama-swap
use_builtin_proxy: true                    # true = built-in proxy, false = external llama-swap
base_port: 8080
default_ctx: 32768
default_ngl: 43
default_threads: 8
default_host: 0.0.0.0
models_dir: ~/models

agents:
  brain:
    model: ~/models/my-model.gguf
    port: 8081
    ctx_size: 128000
    ngl: 99
    threads: 12
    extra_flags: --device Vulkan0 -fa on
    persistent: true          # never auto-unloaded

  coder:
    model: ~/models/coder.gguf
    port: 8082
    ctx_size: 131072
    ngl: 99
    threads: 16
    extra_flags: --device Vulkan0 -fa on
    idle_timeout: 300         # unload after 5 min idle (llama-swap mode only)

data_dir: ~/.llauncher
log_dir: ~/.llauncher/logs
pid_dir: ~/.llauncher/pids
cache_dir: ~/.llauncher/cache
```

### Key options

| Option | Description |
|---|---|
| `use_builtin_proxy` | `true` uses LLauncher's built-in proxy (no llama-swap binary needed). `false` uses the external `llama-swap` binary. |
| `persistent` | Agent is kept loaded; the proxy never unloads it between requests. |
| `idle_timeout` | Seconds of inactivity before llama-swap auto-unloads the agent (llama-swap mode only). |
| `extra_flags` | Passed verbatim to `llama-server` after the standard flags. Supports shell quoting. |

---

## Proxy modes

### Built-in proxy (`use_builtin_proxy: true`)

LLauncher runs a lightweight HTTP proxy in-process on `swap_port`. It:
- Routes requests by the `model` field in the JSON body to the correct agent port
- Auto-starts an agent if it isn't running when a request arrives
- Captures every request/response for the Messages tab
- Exposes `/running`, `/upstream/{agent}/…`, and `/v1/models` endpoints

Use the proxy as an OpenAI-compatible endpoint:
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="ignored")
response = client.chat.completions.create(model="brain", messages=[...])
```

### External llama-swap (`use_builtin_proxy: false`)

LLauncher generates `~/.llauncher/llama-swap.yaml` from your `config.yaml` and manages the `llama-swap` process. Agents are grouped as persistent (always loaded) or ephemeral (swap=true, idle TTL applies).

---

## CLI Reference

```
./llauncher start [AGENT] [--all] [--verbose]
./llauncher stop  [AGENT] [--all] [--force]
./llauncher restart [AGENT] [--all]
./llauncher status  [AGENT] [--all]
./llauncher list
./llauncher logs AGENT [--follow] [--lines N]
./llauncher clear-cache [AGENT] [--all]
./llauncher setup
./llauncher tui

./llauncher server start    # start llama-swap (external mode)
./llauncher server stop
./llauncher server install  # install as systemd user service
```

---

## Metrics

Agents are started with `--metrics` automatically. LLauncher reads the Prometheus endpoint at `/metrics` on each agent's port every second and displays:

- **gen tok/s** — `llamacpp:predicted_tokens_seconds` (server-computed running average), EMA α=0.35
- **pp tok/s** — `llamacpp:prompt_tokens_seconds` (prefill speed), EMA α=0.35
- **Reqs** — `llamacpp:requests_processing` (slots currently active)

Falls back to delta-based calculation (`tokens_predicted_seconds_total` ÷ elapsed inference time) if the gauge metrics are absent.

---

## Process management

- PID files in `~/.llauncher/pids/` — verified with `psutil` on every status check
- Logs in `~/.llauncher/logs/{agent}.log` — tailed in the Logs tab
- Graceful shutdown: SIGTERM → wait 5 s → SIGKILL
- Orphan detection scans backend ports (10 000+) for `llama-server` processes not owned by the running proxy/swap, with a **Kill Orphans** action in the TUI (`k`)
