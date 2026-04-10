#!/usr/bin/env python3
"""
LLauncher - Agent-based llama-server manager
Manages multiple llama.cpp servers for different AI agents.
"""

import contextlib
import json
import os
import re
import shlex
import sys
import time
import subprocess
import shutil
import socket
import threading
import socketserver
import http.server
import http.client as _http_lib
import uuid
import urllib.request
import urllib.error
from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Any, Optional, List

import yaml
import psutil
import typer
from rich.console import Console
from rich.table import Table
from rich import box
from rich.text import Text
from rich.panel import Panel
from rich.prompt import Prompt, Confirm, IntPrompt

from textual.app import App, ComposeResult
from textual.widgets import (
    Header, Footer, Button, Static, DataTable, Input, Label,
    Select, TabbedContent, TabPane, OptionList, RichLog,
)
from textual.widgets.option_list import Option as OptionListOption
from textual.containers import Container, Horizontal, Vertical, Grid, VerticalScroll
from textual.screen import Screen
from textual import work
from textual.reactive import reactive
from textual.binding import Binding

app = typer.Typer(
    name="llauncher",
    help="Launch and manage llama-servers for different AI agents.",
    add_completion=False,
)
console = Console()

DEFAULT_CONFIG = Path("config.yaml")
CONFIG_PATH = os.getenv("LLAUNCHER_CONFIG", str(DEFAULT_CONFIG))


# ── Config ────────────────────────────────────────────────────────────────────

def load_config() -> Dict[str, Any]:
    """Load configuration from YAML."""
    config_path = Path(CONFIG_PATH).expanduser()
    if not config_path.exists():
        console.print(f"[red]Config not found: {config_path}[/red]")
        raise typer.Exit(1)
    with open(config_path) as f:
        config = yaml.safe_load(f)
    for key in ["data_dir", "log_dir", "pid_dir", "cache_dir", "models_dir"]:
        if key in config:
            config[key] = Path(config[key]).expanduser()
    if "llama_server_bin" in config:
        config["llama_server_bin"] = str(Path(config["llama_server_bin"]).expanduser())
    if "swap_bin" in config:
        config["swap_bin"] = str(Path(config["swap_bin"]).expanduser())
    for agent_config in config.get("agents", {}).values():
        if "model" in agent_config:
            agent_config["model"] = str(Path(agent_config["model"]).expanduser())
    return config


def save_config(config: Dict[str, Any], config_path: str = CONFIG_PATH) -> bool:
    """Save updated config back to YAML (converts Path objects to strings)."""
    try:
        out_path = Path(config_path).expanduser()
        save_data = {}
        for k, v in config.items():
            if isinstance(v, Path):
                save_data[k] = str(v)
            elif k == "agents" and isinstance(v, dict):
                save_data[k] = {
                    name: {kk: str(vv) if isinstance(vv, Path) else vv for kk, vv in ac.items()}
                    for name, ac in v.items()
                }
            else:
                save_data[k] = v
        with open(out_path, "w") as f:
            yaml.safe_dump(save_data, f, sort_keys=False, indent=2)
        try:
            generate_swap_config(config)
        except Exception:
            pass
        return True
    except Exception as e:
        console.print(f"[red]Failed to save config: {e}[/red]")
        return False


def get_models_dir(config: Dict[str, Any]) -> Path:
    return Path(str(config.get("models_dir", "~/models"))).expanduser()


def list_gguf_files(config: Dict[str, Any]) -> List[Path]:
    models_dir = get_models_dir(config)
    if not models_dir.exists():
        models_dir.mkdir(parents=True, exist_ok=True)
        return []
    return sorted(
        models_dir.glob("**/*.gguf"),
        key=lambda p: (p.parent != models_dir, p.name.lower()),
    )


def check_llama_server(config: Dict[str, Any]) -> bool:
    bin_name = config.get("llama_server_bin", "llama-server")
    path = shutil.which(bin_name)
    if not path:
        console.print("[red]⚠ llama-server not found in PATH.[/red]")
        return False
    try:
        result = subprocess.run([bin_name, "--version"], capture_output=True, text=True, timeout=10)
        version = (result.stdout or result.stderr or "").strip().split("\n")[0] or "unknown"
        console.print(f"[green]✓ llama-server:[/green] {version}  [dim]{path}[/dim]")
        return True
    except Exception as e:
        console.print(f"[yellow]llama-server found but version check failed: {e}[/yellow]")
        return True


# ── Agent helpers ─────────────────────────────────────────────────────────────

def get_agent_config(config: Dict, agent: str) -> Dict:
    agents = config.get("agents", {})
    if agent not in agents:
        console.print(f"[red]Unknown agent: {agent}. Available: {list(agents.keys())}[/red]")
        raise typer.Exit(1)
    return agents[agent]


def get_pid_path(config: Dict, agent: str) -> Path:
    pid_dir = config.get("pid_dir", Path("~/.llauncher/pids").expanduser())
    pid_dir.mkdir(parents=True, exist_ok=True)
    return pid_dir / f"{agent}.pid"


def get_log_path(config: Dict, agent: str) -> Path:
    log_dir = config.get("log_dir", Path("~/.llauncher/logs").expanduser())
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{agent}.log"


def is_running(pid_path: Path) -> bool:
    if not pid_path.exists():
        return False
    try:
        with open(pid_path) as f:
            pid = int(f.read().strip())
        proc = psutil.Process(pid)
        if "llama-server" in " ".join(proc.cmdline()).lower():
            return True
        pid_path.unlink()
        return False
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, FileNotFoundError):
        if pid_path.exists():
            pid_path.unlink()
        return False


def read_pid(pid_path: Path) -> Optional[int]:
    if not pid_path.exists():
        return None
    try:
        with open(pid_path) as f:
            return int(f.read().strip())
    except Exception:
        return None


def save_pid(pid_path: Path, pid: int) -> None:
    with open(pid_path, "w") as f:
        f.write(str(pid))


def build_server_command(config: Dict, agent: str, agent_config: Dict) -> List[str]:
    cmd = [
        config.get("llama_server_bin", "llama-server"),
        "--model", agent_config["model"],
        "-c", str(agent_config.get("ctx_size", config.get("default_ctx", 32768))),
        "--port", str(agent_config.get("port", config.get("base_port", 8080) + 1)),
        "-ngl", str(agent_config.get("ngl", config.get("default_ngl", 43))),
        "-t", str(agent_config.get("threads", config.get("default_threads", 8))),
        "--host", agent_config.get("host", config.get("default_host", "0.0.0.0")),
    ]
    ef = agent_config.get("extra_flags", [])
    if isinstance(ef, str):
        ef_parts = shlex.split(ef)
    else:
        ef_parts = []
        for flag in ef:
            ef_parts.extend(shlex.split(str(flag)))
    for part in ef_parts:
        cmd.append(os.path.expanduser(part) if part.startswith("~") else part)
    cmd.extend(["--cont-batching", "--no-mmap", "--metrics"])
    return cmd


# ── llama-swap config generation ──────────────────────────────────────────────

def generate_swap_config(config: Dict) -> Path:
    """Generate {data_dir}/llama-swap.yaml from agents config."""
    data_dir = config.get("data_dir", Path("~/.llauncher").expanduser())
    if isinstance(data_dir, str):
        data_dir = Path(data_dir).expanduser()
    out_path = data_dir / "llama-swap.yaml"

    bin_name = config.get("llama_server_bin", "/usr/bin/llama-server")
    swap_data: Dict[str, Any] = {
        "healthCheckTimeout": 300,
        "startPort": 10000,
        "models": {},
    }

    for agent, ac in config.get("agents", {}).items():
        model = ac.get("model", "")
        ctx = ac.get("ctx_size", config.get("default_ctx", 32768))
        ngl = ac.get("ngl", config.get("default_ngl", 43))
        threads = ac.get("threads", config.get("default_threads", 8))

        ef = ac.get("extra_flags", [])
        if isinstance(ef, str):
            ef_parts = shlex.split(ef)
        else:
            ef_parts = []
            for flag in ef:
                ef_parts.extend(shlex.split(str(flag)))

        # Strip --host (backend always listens on 127.0.0.1 for llama-swap)
        filtered: List[str] = []
        skip_next = False
        for part in ef_parts:
            if skip_next:
                skip_next = False
                continue
            if part == "--host":
                skip_next = True
                continue
            filtered.append(os.path.expanduser(part) if part.startswith("~") else part)

        parts = [
            bin_name, "--model", str(model),
            "-c", str(ctx),
            "--port", "${PORT}",
            "-ngl", str(ngl),
            "-t", str(threads),
            "--host", "127.0.0.1",
        ] + filtered + ["--cont-batching", "--no-mmap", "--metrics"]

        # Build cmd string; quote everything except the ${PORT} literal
        cmd_parts = [
            "${PORT}" if p == "${PORT}" else shlex.quote(str(p))
            for p in parts
        ]
        model_entry: Dict[str, Any] = {"cmd": " ".join(cmd_parts)}
        idle = ac.get("idle_timeout")
        if idle is not None:
            model_entry["ttl"] = int(idle)
        swap_data["models"][agent] = model_entry

    # Build groups so agents can coexist instead of fighting each other.
    # - persistent agents: swap=false, exclusive=false, persistent=true
    #   → always stay loaded; other groups can't unload them
    # - ephemeral agents: swap=false, exclusive=false
    #   → all can run simultaneously; TTL handles idle unloading
    # Without explicit groups, llama-swap defaults to swap=true, exclusive=true
    # which causes every model load to unload every other model.
    all_agents = list(config.get("agents", {}).items())
    persistent = [ag for ag, ac in all_agents if ac.get("persistent")]
    ephemeral  = [ag for ag, ac in all_agents if not ac.get("persistent")]

    groups: Dict[str, Any] = {}
    if persistent:
        groups["persistent-agents"] = {
            "swap": False,
            "exclusive": False,
            "persistent": True,
            "members": persistent,
        }
    if ephemeral:
        groups["ephemeral-agents"] = {
            "swap": True,       # only one ephemeral loaded at a time
            "exclusive": False, # but never unload persistent agents
            "members": ephemeral,
        }
    if groups:
        swap_data["groups"] = groups

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        yaml.safe_dump(swap_data, f, sort_keys=False, indent=2, default_flow_style=False)
    return out_path


# ── llama-swap process helpers ────────────────────────────────────────────────

def get_swap_pid_path(config: Dict) -> Path:
    pid_dir = config.get("pid_dir", Path("~/.llauncher/pids").expanduser())
    if isinstance(pid_dir, str):
        pid_dir = Path(pid_dir).expanduser()
    pid_dir.mkdir(parents=True, exist_ok=True)
    return pid_dir / "llama-swap.pid"


def get_swap_log_path(config: Dict) -> Path:
    log_dir = config.get("log_dir", Path("~/.llauncher/logs").expanduser())
    if isinstance(log_dir, str):
        log_dir = Path(log_dir).expanduser()
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "llama-swap.log"


def is_swap_running(config: Dict) -> bool:
    pid_path = get_swap_pid_path(config)
    if not pid_path.exists():
        return False
    try:
        with open(pid_path) as f:
            pid = int(f.read().strip())
        proc = psutil.Process(pid)
        return "llama-swap" in " ".join(proc.cmdline()).lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, FileNotFoundError):
        if pid_path.exists():
            pid_path.unlink()
        return False


def get_swap_url(config: Dict) -> str:
    return f"http://localhost:{config.get('swap_port', 8080)}"


def start_swap(config: Dict, silent: bool = False) -> bool:
    """Start the llama-swap process. Returns True on success."""
    if is_swap_running(config):
        if not silent:
            console.print("[yellow]llama-swap is already running.[/yellow]")
        return True

    swap_yaml = generate_swap_config(config)
    swap_bin = config.get("swap_bin", "llama-swap")
    swap_port = config.get("swap_port", 8080)
    log_path = get_swap_log_path(config)
    pid_path = get_swap_pid_path(config)

    cmd = [str(swap_bin), "--config", str(swap_yaml), "--listen", f"localhost:{swap_port}", "--watch-config"]
    try:
        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        save_pid(pid_path, process.pid)
        if not silent:
            console.print(Panel(
                f"[green]PID:[/green] {process.pid}   "
                f"[blue]URL:[/blue] http://localhost:{swap_port}\n"
                f"[dim]Config: {swap_yaml}[/dim]\n"
                f"[dim]Log: {log_path}[/dim]",
                title="[green]✓ llama-swap started[/green]",
                border_style="green",
            ))
        return True
    except FileNotFoundError:
        if not silent:
            console.print("[red]llama-swap binary not found. Install: paru -S llama-swap[/red]")
        return False
    except Exception as e:
        if not silent:
            console.print(f"[red]Failed to start llama-swap: {e}[/red]")
        return False


def stop_swap(config: Dict, silent: bool = False) -> bool:
    """Stop the llama-swap process. Returns True on success."""
    pid_path = get_swap_pid_path(config)
    pid = read_pid(pid_path)
    if not pid:
        if not silent:
            console.print("[dim]llama-swap is not running.[/dim]")
        return True
    try:
        proc = psutil.Process(pid)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except psutil.TimeoutExpired:
            proc.kill()
        if pid_path.exists():
            pid_path.unlink()
        if not silent:
            console.print("[green]✓ llama-swap stopped.[/green]")
        return True
    except psutil.NoSuchProcess:
        if pid_path.exists():
            pid_path.unlink()
        return True
    except Exception as e:
        if not silent:
            console.print(f"[red]Error stopping llama-swap: {e}[/red]")
        return False


# ── Orphan detection ─────────────────────────────────────────────────────────

def find_orphaned_backends(config: Dict) -> List[Dict]:
    """Find llama-server processes on backend ports not managed by llama-swap.

    llama-swap assigns backends starting at startPort (10000).  Any llama-server
    listening in that range that isn't a child of the current llama-swap process
    is an orphan that will conflict with a model load.

    Returns list of dicts: {pid, port, name}
    """
    start_port = 10000  # must match generate_swap_config startPort
    n_agents = len(config.get("agents", {}))
    port_range = set(range(start_port, start_port + max(n_agents + 4, 10)))

    # Collect PIDs that are managed by the running llama-swap
    swap_managed: set = set()
    swap_pid = read_pid(get_swap_pid_path(config))
    if swap_pid:
        try:
            parent = psutil.Process(swap_pid)
            swap_managed = {c.pid for c in parent.children(recursive=True)}
            swap_managed.add(swap_pid)
        except psutil.NoSuchProcess:
            pass

    orphans: List[Dict] = []
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.laddr.port not in port_range:
                continue
            if conn.status != "LISTEN":
                continue
            if not conn.pid or conn.pid in swap_managed:
                continue
            try:
                proc = psutil.Process(conn.pid)
                cmdline = " ".join(proc.cmdline())
                if "llama-server" in cmdline or "llama-swap" in cmdline:
                    orphans.append({
                        "pid": conn.pid,
                        "port": conn.laddr.port,
                        "name": proc.name(),
                    })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except psutil.AccessDenied:
        pass
    return orphans


def kill_orphaned_backends(config: Dict) -> List[int]:
    """Kill all orphaned backend processes. Returns list of killed PIDs."""
    killed = []
    for orphan in find_orphaned_backends(config):
        try:
            proc = psutil.Process(orphan["pid"])
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except psutil.TimeoutExpired:
                proc.kill()
            killed.append(orphan["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return killed


# ── llama-swap API client ─────────────────────────────────────────────────────

def get_running_models(swap_url: str) -> Optional[Dict[str, str]]:
    """GET /running → {agent: state_string}, or None if swap is unreachable.
    Response format: {"running": [{"model": "brain", "state": "ready", ...}, ...]}
    """
    try:
        req = urllib.request.Request(f"{swap_url}/running", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode())
            return {
                item["model"]: item.get("state", "stopped")
                for item in data.get("running", [])
                if item.get("model")
            }
    except urllib.error.HTTPError:
        return {}
    except Exception:
        return None


def get_model_slots(swap_url: str, agent: str) -> Optional[Dict]:
    """GET /upstream/{agent}/slots → {processing, total} or None on error."""
    try:
        req = urllib.request.Request(f"{swap_url}/upstream/{agent}/slots", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            slots = json.loads(resp.read().decode())
            processing = sum(1 for s in slots if s.get("is_processing"))
            return {"processing": processing, "total": len(slots)}
    except Exception:
        return None


def get_model_metrics(swap_url: str, agent: str) -> Optional[Dict[str, float]]:
    """GET /upstream/{agent}/metrics → parsed Prometheus values, or None.

    Returns dict with keys (all optional — missing means metric absent):
      tokens_predicted      – cumulative completion tokens generated
      pred_seconds_total    – cumulative seconds in token generation
      prompt_tokens_total   – cumulative prompt tokens processed
      prompt_seconds_total  – cumulative seconds in prompt eval
      gen_rate_gauge        – server-computed gen tok/s gauge
      pp_rate_gauge         – server-computed prompt tok/s gauge
      requests_processing   – number of slots currently generating
    """
    _KEYS = {
        "llamacpp:tokens_predicted_total":    "tokens_predicted",
        "llamacpp:tokens_predicted_seconds_total": "pred_seconds_total",
        "llamacpp:prompt_tokens_total":       "prompt_tokens_total",
        "llamacpp:prompt_seconds_total":      "prompt_seconds_total",
        "llamacpp:predicted_tokens_seconds":  "gen_rate_gauge",
        "llamacpp:prompt_tokens_seconds":     "pp_rate_gauge",
        "llamacpp:requests_processing":       "requests_processing",
        "llamacpp:kv_cache_usage_ratio":      "kv_cache_ratio",
    }
    try:
        req = urllib.request.Request(f"{swap_url}/upstream/{agent}/metrics", method="GET")
        with urllib.request.urlopen(req, timeout=2) as resp:
            text = resp.read().decode()
        result: Dict[str, float] = {}
        for line in text.splitlines():
            if line.startswith("#"):
                continue
            for prefix, key in _KEYS.items():
                if line.startswith(prefix):
                    parts = line.split()
                    if len(parts) >= 2:
                        result[key] = float(parts[1])
                    break
        return result if result else None
    except Exception:
        return None


def unload_model(swap_url: str, agent: str) -> bool:
    """POST /api/models/unload/{agent}."""
    try:
        req = urllib.request.Request(
            f"{swap_url}/api/models/unload/{agent}", data=b"", method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


def preload_model(swap_url: str, agent: str) -> bool:
    """Trigger model load via a minimal chat completion request (blocks until loaded)."""
    payload = json.dumps({
        "model": agent,
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"{swap_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as e:
        return e.code < 500
    except Exception:
        return False


# ── Built-in proxy ────────────────────────────────────────────────────────────

@dataclass
class MessageCapture:
    """A captured inference request/response pair."""
    id: str
    timestamp: float
    agent: str
    endpoint: str
    prompt: str            # truncated prompt text
    response: str          # truncated response text
    tokens_prompt: int
    tokens_completion: int
    duration_ms: float
    status_code: int
    streaming: bool


_proxy_messages: Deque[MessageCapture] = deque(maxlen=200)
_builtin_proxy: Optional["LLauncherBuiltinProxy"] = None


def _extract_prompt_text(body: bytes) -> str:
    """Extract the last user message or prompt text from a request body."""
    try:
        data = json.loads(body)
        messages = data.get("messages")
        if messages:
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
                    return str(content)[:500]
        return str(data.get("prompt", ""))[:500]
    except Exception:
        return ""


def _extract_response_text(resp_body: bytes, is_streaming: bool) -> tuple:
    """Return (response_text, tokens_prompt, tokens_completion) from response body."""
    try:
        if is_streaming:
            text_parts: List[str] = []
            usage: Dict[str, Any] = {}
            for line in resp_body.decode("utf-8", errors="replace").splitlines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:]
                if raw.strip() == "[DONE]":
                    continue
                try:
                    evt = json.loads(raw)
                    for choice in evt.get("choices", []):
                        delta = choice.get("delta", {})
                        if delta.get("content"):
                            text_parts.append(delta["content"])
                    if "usage" in evt:
                        usage = evt["usage"]
                except Exception:
                    pass
            return (
                "".join(text_parts)[:1000],
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
        else:
            data = json.loads(resp_body)
            text = ""
            for choice in data.get("choices", []):
                msg = choice.get("message", {})
                if msg.get("content"):
                    text = msg["content"]
                    break
                if choice.get("text"):
                    text = choice["text"]
                    break
            usage = data.get("usage", {})
            return (
                text[:1000],
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
    except Exception:
        return ("", 0, 0)


def _port_has_llama_server(port: int) -> bool:
    """Return True if something is listening on the port and responds to /health."""
    try:
        conn = _http_lib.HTTPConnection("127.0.0.1", port, timeout=1)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        return resp.status < 500
    except Exception:
        return False


def _adopt_agent_pid(config: Dict, agent: str, port: int) -> None:
    """Find the PID of the process listening on the given port and write a PID file."""
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.laddr.port == port and conn.status == "LISTEN" and conn.pid:
                proc = psutil.Process(conn.pid)
                if "llama" in " ".join(proc.cmdline()).lower():
                    save_pid(get_pid_path(config, agent), conn.pid)
                    return
    except Exception:
        pass


_HOP_BY_HOP = frozenset({
    "connection", "transfer-encoding", "te", "keep-alive",
    "proxy-connection", "upgrade", "host",
})


class _ProxyHandler(http.server.BaseHTTPRequestHandler):
    """HTTP handler for the built-in llauncher proxy."""

    proxy: "LLauncherBuiltinProxy"  # wired at class level by LLauncherBuiltinProxy.start()

    def log_message(self, format: str, *args: Any) -> None:
        pass  # suppress default server logs

    # ── helpers ────────────────────────────────────────────────────────────────

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length) if length > 0 else b""

    def _json_response(self, data: Any, status: int = 200) -> None:
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _agent_port(self, agent: str) -> Optional[int]:
        return load_config().get("agents", {}).get(agent, {}).get("port")

    # ── routing ────────────────────────────────────────────────────────────────

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/running":
            self._handle_running()
        elif path == "/health":
            self._json_response({"status": "ok"})
        elif path == "/v1/models":
            self._handle_v1_models()
        elif path.startswith("/upstream/"):
            self._handle_upstream_get()
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        body = self._read_body()
        path = self.path.split("?")[0]
        if path.startswith("/api/models/unload"):
            self._handle_unload(path)
        elif path in (
            "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
            "/v1/audio/speech", "/v1/images/generations",
        ):
            self._handle_inference(body)
        else:
            self.send_error(404)

    # ── management endpoints ────────────────────────────────────────────────────

    def _handle_running(self) -> None:
        config = load_config()
        items = []
        for ag, ac in config.get("agents", {}).items():
            pid_path = get_pid_path(config, ag)
            if is_running(pid_path):
                state = "ready"
            else:
                # PID file missing or stale — probe the port directly.
                # This picks up agents started outside llauncher (e.g. by the
                # old llama-swap binary or manually).
                port = ac.get("port")
                state = "stopped"
                if port and _port_has_llama_server(port):
                    state = "ready"
                    # Adopt the process: write its PID so future checks are fast.
                    _adopt_agent_pid(config, ag, port)
            items.append({"model": ag, "state": state})
        self._json_response({"running": items})

    def _handle_v1_models(self) -> None:
        agents = load_config().get("agents", {})
        data = [
            {"id": name, "object": "model", "created": 0, "owned_by": "llauncher"}
            for name in agents
        ]
        self._json_response({"object": "list", "data": data})

    def _handle_upstream_get(self) -> None:
        """GET /upstream/{agent}/{sub_path} → proxy to the agent's backend."""
        rest = self.path[len("/upstream/"):]
        parts = rest.split("/", 1)
        agent = parts[0]
        sub_path = "/" + parts[1] if len(parts) > 1 else "/"
        port = self._agent_port(agent)
        if not port:
            self.send_error(404, f"Unknown agent: {agent}")
            return
        try:
            conn = _http_lib.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", sub_path)
            resp = conn.getresponse()
            body = resp.read()
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in _HOP_BY_HOP:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            self.send_error(503, str(exc))

    def _handle_unload(self, path: str) -> None:
        """POST /api/models/unload[/{agent}]"""
        parts = [p for p in path.split("/") if p]
        config = load_config()
        if len(parts) >= 4:
            agent = parts[3]
            stop_agent(config, agent, silent=True)
            self._json_response({"status": "ok", "model": agent})
        else:
            for ag in config.get("agents", {}):
                stop_agent(config, ag, silent=True)
            self._json_response({"status": "ok"})

    # ── inference routing ───────────────────────────────────────────────────────

    def _handle_inference(self, body: bytes) -> None:
        try:
            model = json.loads(body).get("model", "")
        except Exception:
            self.send_error(400, "Invalid JSON body")
            return

        port = self._agent_port(model)
        if not port:
            self.send_error(404, f"Unknown model: {model}")
            return

        config = load_config()
        pid_path = get_pid_path(config, model)
        if not is_running(pid_path):
            if not start_agent(config, model, verbose=False, silent=True):
                self.send_error(503, f"Could not start agent: {model}")
                return
            # Poll health until ready (up to 60 s)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                try:
                    conn = _http_lib.HTTPConnection("127.0.0.1", port, timeout=2)
                    conn.request("GET", "/health")
                    if conn.getresponse().status < 500:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                self.send_error(503, f"Agent {model} failed health check")
                return

        t0 = time.time()
        resp_body, status, is_streaming = self._proxy_request(port, body)
        duration_ms = (time.time() - t0) * 1000

        if resp_body is not None and status < 500:
            prompt = _extract_prompt_text(body)
            resp_text, tok_p, tok_c = _extract_response_text(resp_body, is_streaming)
            _proxy_messages.appendleft(MessageCapture(
                id=str(uuid.uuid4())[:8],
                timestamp=t0,
                agent=model,
                endpoint=self.path,
                prompt=prompt,
                response=resp_text,
                tokens_prompt=tok_p,
                tokens_completion=tok_c,
                duration_ms=duration_ms,
                status_code=status,
                streaming=is_streaming,
            ))

    def _proxy_request(self, port: int, body: bytes) -> tuple:
        """Forward the current request to localhost:{port}. Returns (resp_body, status, is_streaming)."""
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP}
        headers["Host"] = f"127.0.0.1:{port}"
        try:
            conn = _http_lib.HTTPConnection("127.0.0.1", port, timeout=300)
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()

            is_streaming = "text/event-stream" in resp.getheader("Content-Type", "")

            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() in _HOP_BY_HOP | {"content-length"}:
                    continue
                self.send_header(k, v)
            self.end_headers()

            chunks: List[bytes] = []
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
                chunks.append(chunk)

            conn.close()
            return b"".join(chunks), resp.status, is_streaming
        except BrokenPipeError:
            return None, 0, False
        except Exception as exc:
            try:
                self.send_error(503, str(exc))
            except Exception:
                pass
            return None, 503, False


class _ReuseAddrTCPServer(socketserver.ThreadingTCPServer):
    # Must be a class attribute — TCPServer checks it during server_bind()
    # which is called inside __init__, so setting it on the instance afterwards
    # is too late and SO_REUSEADDR would never be applied.
    allow_reuse_address = True
    daemon_threads = True


class LLauncherBuiltinProxy:
    """Thread-based HTTP proxy that replaces the external llama-swap binary."""

    def __init__(self, config: Dict) -> None:
        self.config = config
        self._server: Optional[_ReuseAddrTCPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self, port: int) -> bool:
        _ProxyHandler.proxy = self
        try:
            self._server = _ReuseAddrTCPServer(("", port), _ProxyHandler)
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="llauncher-proxy",
                daemon=True,
            )
            self._thread.start()
            return True
        except Exception:
            return False

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server = None
        self._thread = None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


def is_builtin_proxy_running() -> bool:
    return _builtin_proxy is not None and _builtin_proxy.is_alive()


def start_builtin_proxy(config: Dict, silent: bool = False) -> bool:
    global _builtin_proxy
    if is_builtin_proxy_running():
        return True
    port = config.get("swap_port", 8080)
    # If the external llama-swap process is running on the same port, stop it first.
    if is_swap_running(config):
        if not silent:
            console.print("[yellow]Stopping external llama-swap to free port…[/yellow]")
        stop_swap(config, silent=True)
        time.sleep(0.5)  # give the OS a moment to release the port
    proxy = LLauncherBuiltinProxy(config)
    ok = proxy.start(port)
    if ok:
        _builtin_proxy = proxy
        if not silent:
            console.print(f"[green]✓ Built-in proxy started on :{port}[/green]")
    else:
        if not silent:
            console.print(f"[red]✗ Failed to start built-in proxy on :{port} (port still in use?)[/red]")
    return ok


def stop_builtin_proxy(silent: bool = False) -> bool:
    global _builtin_proxy
    if _builtin_proxy:
        _builtin_proxy.stop()
        _builtin_proxy = None
        if not silent:
            console.print("[green]✓ Built-in proxy stopped.[/green]")
    return True


# ── Start / Stop ──────────────────────────────────────────────────────────────

def start_agent(config: Dict, agent: str, verbose: bool = True, silent: bool = False) -> bool:
    """Start a specific agent server. Returns True on success.
    silent=True suppresses all console output (use when calling from TUI workers).
    """
    agent_config = get_agent_config(config, agent)
    pid_path = get_pid_path(config, agent)
    log_path = get_log_path(config, agent)

    if is_running(pid_path):
        if verbose and not silent:
            console.print(f"[yellow]{agent} is already running.[/yellow]")
        return True

    model_path = Path(agent_config["model"])
    if not model_path.exists():
        if not silent:
            console.print(Panel(
                f"[red]Model not found:[/red] {model_path}\n"
                "[yellow]Update config.yaml with the correct model path.[/yellow]",
                title=f"[red]✗ {agent}[/red]", border_style="red",
            ))
        return False

    cmd = build_server_command(config, agent, agent_config)
    port = agent_config.get("port", 8081)

    if verbose and not silent:
        console.print(f"[dim]  cmd: {' '.join(cmd)}[/dim]")

    status_ctx = (
        console.status(f"[bold cyan]Starting [green]{agent}[/green] on :{port}…[/bold cyan]", spinner="dots")
        if not silent
        else contextlib.nullcontext()
    )

    try:
        with status_ctx:
            with open(log_path, "w") as log_file:
                process = subprocess.Popen(
                    cmd,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=config.get("data_dir", Path.cwd()),
                )
            save_pid(pid_path, process.pid)

        if not silent:
            console.print(Panel(
                f"[green]PID:[/green] {process.pid}   "
                f"[blue]API:[/blue] http://localhost:{port}\n"
                f"[dim]Log: {log_path}[/dim]",
                title=f"[green]✓ {agent} started[/green]",
                border_style="green",
            ))
        return True

    except FileNotFoundError:
        if not silent:
            console.print(Panel(
                "[red]llama-server binary not found.[/red]\n"
                "Build from https://github.com/ggerganov/llama.cpp or update config.",
                title="[red]Error[/red]", border_style="red",
            ))
        return False
    except Exception as e:
        if not silent:
            console.print(f"[red]Failed to start {agent}: {e}[/red]")
        return False


def stop_agent(config: Dict, agent: str, force: bool = False, silent: bool = False) -> bool:
    """Stop a specific agent server. Returns True on success."""
    pid_path = get_pid_path(config, agent)
    pid = read_pid(pid_path)

    if not pid:
        if not is_running(pid_path):
            if not silent:
                console.print(f"[dim]{agent} is not running.[/dim]")
            return True

    try:
        proc = psutil.Process(pid)
        if force:
            proc.kill()
            if not silent:
                console.print(f"[red]✗ {agent} force-killed (PID {pid})[/red]")
        else:
            proc.terminate()
            status_ctx = (
                console.status(f"[yellow]Stopping [cyan]{agent}[/cyan]…[/yellow]", spinner="dots")
                if not silent
                else contextlib.nullcontext()
            )
            with status_ctx:
                try:
                    proc.wait(timeout=5)
                except psutil.TimeoutExpired:
                    proc.kill()
                    if not silent:
                        console.print(f"[red]{agent} did not stop gracefully — killed.[/red]")
            if not silent:
                console.print(f"[green]✓ {agent} stopped.[/green]")

        if pid_path.exists():
            pid_path.unlink()
        return True

    except psutil.NoSuchProcess:
        if not silent:
            console.print(f"[dim]{agent} was not found (cleaned up).[/dim]")
        if pid_path.exists():
            pid_path.unlink()
        return True
    except Exception as e:
        if not silent:
            console.print(f"[red]Error stopping {agent}: {e}[/red]")
        return False


# ── CLI helpers ───────────────────────────────────────────────────────────────

def _build_status_table(config: Dict, targets: List[str]) -> Table:
    agents = config.get("agents", {})
    table = Table(
        title="[bold]🦙 LLauncher Agents[/bold]",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan on grey11",
        border_style="cyan",
        title_style="bold white",
    )
    table.add_column("Agent", style="bold cyan", no_wrap=True, min_width=10)
    table.add_column("Status", no_wrap=True, min_width=12)
    table.add_column("PID", justify="right", style="yellow", min_width=7)
    table.add_column("Port", justify="right", style="blue", min_width=6)
    table.add_column("Model", style="magenta")
    table.add_column("CTX", justify="right", style="green", min_width=6)

    for ag in targets:
        if ag not in agents:
            continue
        ac = agents[ag]
        pid_path = get_pid_path(config, ag)
        running = is_running(pid_path)
        pid = read_pid(pid_path)
        port = ac.get("port", "N/A")
        model = Path(ac.get("model", "")).name
        ctx_val = ac.get("ctx_size", config.get("default_ctx"))
        ctx_str = f"{ctx_val // 1024}K" if isinstance(ctx_val, int) else str(ctx_val or "—")

        status_cell = (
            Text("● RUNNING", style="bold green")
            if running
            else Text("○ STOPPED", style="dim red")
        )
        row_style = "on #071a07" if running else ""
        table.add_row(ag, status_cell, str(pid or "—"), str(port), model, ctx_str, style=row_style)

    return table


# ── CLI commands ──────────────────────────────────────────────────────────────

@app.command()
def start(
    agent: str = typer.Argument(None, help="Agent name, or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Start all agents"),
    verbose: bool = typer.Option(True, "--verbose", "-v"),
):
    """Start one or all agent servers."""
    config = load_config()
    agents = config.get("agents", {})
    if all_agents:
        for ag in agents:
            start_agent(config, ag, verbose)
    elif agent:
        start_agent(config, agent, verbose)
    else:
        console.print("[red]Specify an agent name or use --all.[/red]")
        raise typer.Exit(1)


@app.command()
def stop(
    agent: str = typer.Argument(None, help="Agent name, or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Stop all agents"),
    force: bool = typer.Option(False, "--force", "-f", "--kill", help="Force kill"),
):
    """Stop one or all agent servers."""
    config = load_config()
    agents = config.get("agents", {})
    if all_agents:
        for ag in reversed(list(agents)):
            stop_agent(config, ag, force)
    elif agent:
        stop_agent(config, agent, force)
    else:
        console.print("[red]Specify an agent name or use --all.[/red]")
        raise typer.Exit(1)


@app.command()
def restart(
    agent: str = typer.Argument(None, help="Agent name, or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a"),
):
    """Restart one or all agent servers."""
    config = load_config()
    targets = list(config.get("agents", {})) if all_agents else ([agent] if agent else None)
    if not targets:
        console.print("[red]Specify an agent name or use --all.[/red]")
        raise typer.Exit(1)
    for ag in targets:
        console.print(f"[blue]↺ Restarting {ag}…[/blue]")
        stop_agent(config, ag)
        time.sleep(1)
        start_agent(config, ag)


@app.command()
def status(
    agent: str = typer.Argument(None, help="Specific agent to check"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Include stopped agents"),
):
    """Show agent status (running only by default; --all for everything)."""
    config = load_config()
    agents = config.get("agents", {})

    if agent:
        targets = [agent] if agent in agents else []
    elif all_agents:
        targets = list(agents)
    else:
        targets = [ag for ag in agents if is_running(get_pid_path(config, ag))]

    if not targets:
        if not all_agents and not agent:
            console.print("[yellow]No agents running.[/yellow]  [dim]Use --all to see all configured agents.[/dim]")
        else:
            console.print("[yellow]No matching agents.[/yellow]")
        return

    console.print(_build_status_table(config, targets))
    if not all_agents and not agent:
        console.print("[dim]Showing running agents only. Use --all to include stopped.[/dim]")


@app.command()
def logs(
    agent: str = typer.Argument(..., help="Agent name"),
    follow: bool = typer.Option(False, "--follow", "-f"),
    lines: int = typer.Option(50, "--lines", "-n"),
):
    """Show logs for an agent."""
    config = load_config()
    log_path = get_log_path(config, agent)
    if not log_path.exists():
        console.print(f"[yellow]No log file yet for {agent}.[/yellow]")
        return
    if follow:
        console.print(f"[blue]Following {log_path}… (Ctrl+C to stop)[/blue]")
        try:
            subprocess.call(["tail", "-f", str(log_path)])
        except KeyboardInterrupt:
            pass
    else:
        result = subprocess.run(["tail", "-n", str(lines), str(log_path)], capture_output=True, text=True)
        console.print(Panel(
            result.stdout.rstrip() or "[dim](empty)[/dim]",
            title=f"[cyan]{agent}[/cyan] — last {lines} lines",
            border_style="dim cyan",
        ))


@app.command("list")
def list_agents():
    """List all configured agents with runtime status."""
    config = load_config()
    agents = config.get("agents", {})
    console.print(_build_status_table(config, list(agents)))
    console.print("\n[dim]Use [cyan]llauncher start <agent>[/cyan] or [cyan]llauncher status --all[/cyan].[/dim]")


@app.command()
def clear_cache(
    agent: str = typer.Argument(None, help="Agent name, or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a"),
):
    """Clear stale PIDs and cache for agent(s)."""
    config = load_config()
    cache_dir = config.get("cache_dir", Path("~/.llauncher/cache").expanduser())
    cache_dir.mkdir(parents=True, exist_ok=True)
    targets = list(config.get("agents", {})) if (all_agents or not agent) else [agent]

    for ag in targets:
        if ag not in config.get("agents", {}):
            continue
        pid_path = get_pid_path(config, ag)
        if not is_running(pid_path) and pid_path.exists():
            pid_path.unlink()
            console.print(f"[yellow]Removed stale PID for {ag}[/yellow]")
        agent_cache = cache_dir / ag
        if agent_cache.exists():
            shutil.rmtree(agent_cache)
            console.print(f"[green]Cleared cache for {ag}[/green]")
        else:
            console.print(f"[dim]No cache directory for {ag}[/dim]")

    console.print("[green]✓ Cache clear complete.[/green]")


# ── Server (llama-swap) commands ─────────────────────────────────────────────

server_app = typer.Typer(name="server", help="Manage the llama-swap server process.")
app.add_typer(server_app, name="server")


@server_app.command("start")
def server_start():
    """Generate llama-swap config and start the swap server."""
    config = load_config()
    start_swap(config)


@server_app.command("stop")
def server_stop():
    """Stop the llama-swap server."""
    config = load_config()
    stop_swap(config)


@server_app.command("install")
def server_install():
    """Install llama-swap as a systemd user service (enables on login)."""
    config = load_config()
    swap_yaml = generate_swap_config(config)
    swap_bin = config.get("swap_bin", "llama-swap")
    swap_port = config.get("swap_port", 8080)

    service_dir = Path("~/.config/systemd/user").expanduser()
    service_dir.mkdir(parents=True, exist_ok=True)
    service_path = service_dir / "llama-swap.service"

    unit = (
        "[Unit]\n"
        "Description=llama-swap model manager\n"
        "After=default.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={swap_bin} --config {swap_yaml} --listen localhost:{swap_port} --watch-config\n"
        "Restart=on-failure\n"
        "RestartSec=5\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    service_path.write_text(unit)
    console.print(f"[green]✓ Wrote:[/green] {service_path}")

    try:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "llama-swap"], check=True)
        console.print("[green]✓ Service enabled.[/green]")
        console.print("[blue]Start now:[/blue] systemctl --user start llama-swap")
    except subprocess.CalledProcessError as e:
        console.print(f"[yellow]systemctl step failed: {e}. Run manually:[/yellow]")
        console.print("  systemctl --user daemon-reload")
        console.print("  systemctl --user enable llama-swap")
        console.print("  systemctl --user start llama-swap")


# ── Setup helpers ─────────────────────────────────────────────────────────────

def create_default_config(config_path: Path) -> None:
    default: Dict[str, Any] = {
        "llama_server_bin": "llama-server",
        "swap_bin": "llama-swap",
        "swap_port": 8080,
        "base_port": 8080, "default_ctx": 32768,
        "default_ngl": 43, "default_threads": 8,
        "default_host": "0.0.0.0", "models_dir": "~/models",
        "agents": {
            "brain": {
                "model": "~/models/Meta-Llama-3.1-8B-Instruct.Q5_K_M.gguf",
                "port": 8081, "ctx_size": 32768, "ngl": 99, "threads": 12,
                "extra_flags": ["--flash-attn"],
            },
            "coder": {
                "model": "~/models/deepseek-coder-v2.Q4_K_M.gguf",
                "port": 8082, "ctx_size": 16384, "ngl": 99, "threads": 8,
                "extra_flags": ["--flash-attn"],
            },
        },
        "data_dir": "~/.llauncher", "log_dir": "~/.llauncher/logs",
        "pid_dir": "~/.llauncher/pids", "cache_dir": "~/.llauncher/cache",
    }
    with open(config_path, "w") as f:
        yaml.safe_dump(default, f, sort_keys=False, indent=2)
    console.print("[green]✓ Created default config.yaml (edit model paths!)[/green]")


def add_or_edit_agent_interactive(config: Dict, config_path: str) -> None:
    console.print("\n[bold]Add / Edit Agent[/bold]")
    agent_name = Prompt.ask("Agent name", default="newagent")
    agents = config.setdefault("agents", {})
    existing = agents.get(agent_name, {})

    ggufs = list_gguf_files(config)
    models_dir = get_models_dir(config)
    if ggufs:
        console.print(f"[blue]Found {len(ggufs)} GGUF(s) in {models_dir}:[/blue]")
        choices = [str(g.relative_to(models_dir)) for g in ggufs] + ["[manual]"]
        selected = Prompt.ask("Select model", choices=choices, default=choices[0])
        model_path = (
            str(models_dir / selected) if selected != "[manual]"
            else Prompt.ask("Path to .gguf", default=existing.get("model", ""))
        )
    else:
        model_path = Prompt.ask("Path to .gguf", default=existing.get("model", str(models_dir / "model.gguf")))

    if not Path(model_path).expanduser().exists():
        console.print(f"[yellow]Warning: {model_path} not found yet. Saving anyway.[/yellow]")

    port = IntPrompt.ask("Port", default=existing.get("port", 8084))
    ctx = IntPrompt.ask("Context size", default=existing.get("ctx_size", 32768))
    ngl = IntPrompt.ask("GPU layers (ngl)", default=existing.get("ngl", 99))
    threads = IntPrompt.ask("Threads", default=existing.get("threads", 8))
    ef_default = existing.get("extra_flags", "--flash-attn")
    if isinstance(ef_default, list):
        ef_default = " ".join(ef_default)
    extra_flags = Prompt.ask("Extra flags", default=ef_default).strip()

    agents[agent_name] = {
        "model": model_path, "port": port, "ctx_size": ctx,
        "ngl": ngl, "threads": threads, "extra_flags": extra_flags,
    }
    if save_config(config, config_path):
        console.print(f"[green]✓ Agent '{agent_name}' {'updated' if existing else 'added'}.[/green]")
    else:
        console.print("[red]Failed to save config.[/red]")


def remove_agent_interactive(config: Dict, config_path: str) -> None:
    agents = config.get("agents", {})
    if not agents:
        console.print("[yellow]No agents to remove.[/yellow]")
        return
    agent_name = Prompt.ask("Agent to remove", choices=list(agents))
    if Confirm.ask(f"Remove '{agent_name}'?", default=False):
        del agents[agent_name]
        if save_config(config, config_path):
            console.print(f"[green]✓ Removed '{agent_name}'.[/green]")
            pid_path = get_pid_path(config, agent_name)
            if pid_path.exists():
                pid_path.unlink()


def change_models_dir_interactive(config: Dict, config_path: str) -> None:
    current = get_models_dir(config)
    new_str = Prompt.ask("New models directory", default=str(current))
    new_dir = Path(new_str).expanduser().absolute()
    new_dir.mkdir(parents=True, exist_ok=True)
    config["models_dir"] = str(new_dir)
    if Confirm.ask("Update model paths for all agents to new directory?", default=True):
        old_str = str(current)
        for ac in config.get("agents", {}).values():
            if "model" in ac and old_str in str(ac["model"]):
                ac["model"] = str(ac["model"]).replace(old_str, str(new_dir), 1)
    if save_config(config, config_path):
        console.print(f"[green]✓ Models directory → {new_dir}[/green]")


@app.command()
def setup():
    """Interactive setup: directories, add/remove agents, settings."""
    console.print(Panel("[bold magenta]🦙 LLauncher Setup[/bold magenta]", border_style="magenta"))

    config_path = Path(CONFIG_PATH).expanduser()
    config_path.parent.mkdir(parents=True, exist_ok=True)

    if not config_path.exists():
        console.print("[yellow]First run — creating default config…[/yellow]")
        create_default_config(config_path)

    config = load_config()

    if "models_dir" not in config:
        mdir = Prompt.ask("Models directory", default="~/models")
        config["models_dir"] = mdir
        save_config(config, str(config_path))
        config = load_config()

    check_llama_server(config)

    for key in ["data_dir", "log_dir", "pid_dir", "cache_dir", "models_dir"]:
        if key in config:
            Path(str(config[key])).expanduser().mkdir(parents=True, exist_ok=True)

    while True:
        console.print("\n[bold]Options:[/bold]")
        console.print("  [cyan]1[/cyan] List agents          [cyan]2[/cyan] Add/edit agent")
        console.print("  [cyan]3[/cyan] Remove agent         [cyan]4[/cyan] Edit config.yaml")
        console.print("  [cyan]5[/cyan] Change models dir    [cyan]6[/cyan] Launch TUI")
        console.print("  [cyan]0[/cyan] Exit")
        choice = Prompt.ask("", choices=["0", "1", "2", "3", "4", "5", "6"], default="2")
        if choice == "0":
            break
        elif choice == "1":
            list_agents()
        elif choice == "2":
            add_or_edit_agent_interactive(config, str(config_path))
            config = load_config()
        elif choice == "3":
            remove_agent_interactive(config, str(config_path))
            config = load_config()
        elif choice == "4":
            editor = os.getenv("EDITOR", shutil.which("nano") or "vi")
            subprocess.call([editor, str(config_path)])
            config = load_config()
        elif choice == "5":
            change_models_dir_interactive(config, str(config_path))
            config = load_config()
        elif choice == "6":
            LLauncherTUI().run()
            break

    console.print("\n[green]Setup complete.[/green]")


@app.command()
def tui():
    """Launch the interactive TUI dashboard."""
    LLauncherTUI().run()


# ── TUI ───────────────────────────────────────────────────────────────────────

TUI_CSS = """
/* ── Global ──────────────────────────────────────────────── */
Screen {
    background: #0d1117;
}
Header {
    background: #161b22;
    color: #58a6ff;
    text-style: bold;
}
Footer {
    background: #161b22;
    color: #8b949e;
}
TabbedContent {
    height: 1fr;
}
ContentSwitcher {
    height: 1fr;
}
TabPane {
    padding: 1 2;
}

/* ── Dashboard ────────────────────────────────────────────── */
#agent-table {
    height: 1fr;
    border: round #30363d;
    margin-bottom: 1;
}
#agent-table:focus {
    border: round #58a6ff;
}
#dashboard-actions {
    height: 3;
    align: left middle;
    padding: 0 1;
}

/* ── Logs ─────────────────────────────────────────────────── */
#log-controls {
    height: 3;
    padding: 0 1;
    align: left middle;
}
#log-agent-select {
    width: 22;
    margin-right: 1;
}
#log-viewer {
    height: 1fr;
    border: round #30363d;
    background: #0a0d12;
    padding: 0 1;
}
#log-viewer:focus {
    border: round #58a6ff;
}

/* ── Configure tab ────────────────────────────────────────── */
#configure-hint {
    padding: 1 0;
    color: #8b949e;
}

/* ── Buttons ──────────────────────────────────────────────── */
Button {
    margin: 0 1 0 0;
}
#btn-start {
    background: #1a4731;
    color: #3fb950;
    border: tall #2ea043;
}
#btn-start:hover { background: #2ea043; color: white; }

#btn-stop {
    background: #3b1111;
    color: #f85149;
    border: tall #b62324;
}
#btn-stop:hover { background: #b62324; color: white; }

#btn-restart {
    background: #2d220a;
    color: #d29922;
    border: tall #bb8009;
}
#btn-restart:hover { background: #bb8009; color: white; }

#btn-start-all {
    background: #0d2839;
    color: #58a6ff;
    border: tall #1f6feb;
}
#btn-start-all:hover { background: #1f6feb; color: white; }

#btn-stop-all {
    background: #2d1515;
    color: #f85149;
    border: tall #b62324;
}
#btn-stop-all:hover { background: #b62324; color: white; }

#btn-refresh {
    background: #1c1c2e;
    color: #8b949e;
    border: tall #30363d;
}
#btn-refresh:hover { background: #30363d; color: white; }

#btn-configure {
    background: #1c1c2e;
    color: #8b949e;
    border: tall #30363d;
}
#btn-configure:hover { background: #30363d; color: white; }

#btn-toggle-persist {
    background: #1e1a2e;
    color: #c792ea;
    border: tall #6e4a8a;
}
#btn-toggle-persist:hover { background: #6e4a8a; color: white; }

#btn-swap-start {
    background: #0d2839;
    color: #58a6ff;
    border: tall #1f6feb;
}
#btn-swap-start:hover { background: #1f6feb; color: white; }

#btn-swap-stop {
    background: #2d1515;
    color: #f85149;
    border: tall #b62324;
}
#btn-swap-stop:hover { background: #b62324; color: white; }

#btn-kill-orphans {
    background: #3b2800;
    color: #e3b341;
    border: tall #bb8009;
}
#btn-kill-orphans:hover { background: #bb8009; color: white; }

#swap-status {
    height: 1;
    padding: 0 1;
    background: #161b22;
    color: #8b949e;
}

#btn-open-configure {
    margin: 1 0;
}

/* ── Messages tab ─────────────────────────────────────────── */
#msg-table {
    height: 1fr;
    border: round #30363d;
}
#msg-table:focus {
    border: round #58a6ff;
}

/* ── Configure screen ─────────────────────────────────────── */
ConfigureScreen Container {
    width: 96%;
    height: 96%;
    border: round #30363d;
    background: #161b22;
    padding: 1 2;
    layout: vertical;
}
#cfg-scroll {
    height: 1fr;
}
#cfg-form-grid {
    grid-size: 2;
    grid-gutter: 1 3;
    padding: 1 0;
    height: auto;
}
#cfg-model-list {
    height: 12;
    border: round #30363d;
    margin-bottom: 1;
}
#cfg-model-list:focus {
    border: round #58a6ff;
}
.cfg-flags-input {
    margin-bottom: 1;
}
Label.cfg-title {
    text-style: bold;
    color: #58a6ff;
    text-align: center;
    padding: 0 0 1 0;
}
#cfg-actions {
    dock: bottom;
    height: 4;
    align: left middle;
    border-top: solid #30363d;
    padding-top: 1;
    background: #161b22;
}
"""


def _make_status_text(api_status: Optional[str], transient: Optional[str] = None) -> Text:
    """Return a coloured status cell for the DataTable.
    api_status: 'ready'|'starting'|'stopping'|'stopped'|None (swap not running)
    transient: TUI-level in-progress state ('loading'|'unloading')
    """
    if transient == "loading":
        return Text("⏳ LOADING", style="bold yellow")
    if transient == "unloading":
        return Text("⏳ UNLOADING", style="bold yellow")
    if api_status == "ready":
        return Text("● RUNNING", style="bold green")
    if api_status == "starting":
        return Text("⏳ LOADING", style="bold yellow")
    if api_status == "stopping":
        return Text("⏳ UNLOADING", style="bold yellow")
    if api_status is None:
        return Text("✗ SWAP DOWN", style="bold red")
    return Text("○ UNLOADED", style="dim")


class ConfigureScreen(Screen):
    """Guided agent configuration screen with animated model browser."""

    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with Container():
            yield Label("⚙  Configure Agent", classes="cfg-title")
            with VerticalScroll(id="cfg-scroll"):
                yield Label("Load existing agent or leave as New:")
                self._agent_select = Select(
                    options=[("— New Agent —", "new")],
                    id="cfg-agent-select",
                )
                yield self._agent_select
                yield Label("Select model  [dim](↑↓ navigate, Enter to confirm)[/dim]")
                self._model_list = OptionList(id="cfg-model-list")
                yield self._model_list
                with Grid(id="cfg-form-grid"):
                    yield Label("Agent name:")
                    yield Input(placeholder="e.g. analyst", id="cfg-name")
                    yield Label("Model path:")
                    yield Input(placeholder="/path/to/model.gguf", id="cfg-model-path")
                    yield Label("Port:")
                    yield Input(placeholder="8084", id="cfg-port")
                    yield Label("Context size:")
                    yield Input(value="32768", id="cfg-ctx")
                    yield Label("GPU layers (ngl):")
                    yield Input(value="99", id="cfg-ngl")
                    yield Label("Threads:")
                    yield Input(value="8", id="cfg-threads")
                    yield Label("Idle timeout (s):")
                    yield Input(placeholder="blank = never unload", id="cfg-idle")
                yield Label("Extra flags:")
                yield Input(placeholder="e.g. --flash-attn --no-mmap", id="cfg-flags", classes="cfg-flags-input")
            with Horizontal(id="cfg-actions"):
                yield Button("💾 Save Agent", variant="success", id="cfg-save")
                yield Button("⟳ Refresh Models", variant="primary", id="cfg-refresh-models")
                yield Button("✕ Cancel", variant="error", id="cfg-cancel")

    def on_mount(self) -> None:
        config = load_config()
        agents = config.get("agents", {})
        self._agent_select.set_options(
            [("— New Agent —", "new")] + [(name, name) for name in agents]
        )
        self._load_models(config)

    def _load_models(self, config: Optional[Dict] = None) -> None:
        if config is None:
            config = load_config()
        ggufs = list_gguf_files(config)
        models_dir = get_models_dir(config)
        self._model_list.clear_options()
        if not ggufs:
            self._model_list.add_option("No .gguf files found — place models in your models directory.")
            self.notify("No models found.", severity="warning")
            return
        for p in ggufs:
            rel = str(p.relative_to(models_dir))
            self._model_list.add_option(OptionListOption(f"🦙 {rel}", id=rel))
        self._model_list.styles.animate("opacity", 1.0, duration=0.5)
        self.notify(f"Found {len(ggufs)} model(s).", timeout=2)

    def on_option_list_option_selected(self, event) -> None:
        opt = event.option
        if getattr(opt, "id", None):
            full = str(get_models_dir(load_config()) / opt.id)
            inp = self.query_one("#cfg-model-path", Input)
            inp.value = full
            inp.styles.animate("background", "#1a3a1a", duration=0.15)
            inp.styles.animate("background", "transparent", delay=0.25, duration=0.5)
            self.notify(f"Selected: {opt.id}", timeout=2)

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "cfg-agent-select":
            return
        val = event.value
        if val == "new" or val is Select.BLANK:
            return
        config = load_config()
        ac = config.get("agents", {}).get(str(val), {})
        if not ac:
            return
        self.query_one("#cfg-name", Input).value = str(val)
        self.query_one("#cfg-model-path", Input).value = ac.get("model", "")
        self.query_one("#cfg-port", Input).value = str(ac.get("port", ""))
        self.query_one("#cfg-ctx", Input).value = str(ac.get("ctx_size", 32768))
        self.query_one("#cfg-ngl", Input).value = str(ac.get("ngl", 99))
        self.query_one("#cfg-threads", Input).value = str(ac.get("threads", 8))
        ef = ac.get("extra_flags", [])
        self.query_one("#cfg-flags", Input).value = ef if isinstance(ef, str) else " ".join(ef)
        idle = ac.get("idle_timeout")
        self.query_one("#cfg-idle", Input).value = str(idle) if idle is not None else ""

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cfg-cancel":
            self.dismiss()
        elif event.button.id == "cfg-refresh-models":
            self._load_models()
        elif event.button.id == "cfg-save":
            self._save()

    def _save(self) -> None:
        name = self.query_one("#cfg-name", Input).value.strip()
        if not name:
            self.notify("Agent name is required.", severity="error")
            return
        model = self.query_one("#cfg-model-path", Input).value.strip()
        if not model or not Path(model).expanduser().exists():
            self.notify("Model path is required and must exist.", severity="error")
            return
        try:
            port = int(self.query_one("#cfg-port", Input).value.strip())
            if not (1024 < port < 65535):
                raise ValueError
        except (ValueError, Exception):
            self.notify("Port must be 1025–65534.", severity="error")
            return
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", port))
        except OSError:
            self.notify(f"Port {port} may already be in use.", severity="warning")

        ctx = int(self.query_one("#cfg-ctx", Input).value or 32768)
        ngl = int(self.query_one("#cfg-ngl", Input).value or 43)
        threads = int(self.query_one("#cfg-threads", Input).value or 8)
        flags = (self.query_one("#cfg-flags", Input).value or "").strip()
        idle_str = (self.query_one("#cfg-idle", Input).value or "").strip()
        idle_timeout = int(idle_str) if idle_str.isdigit() else None
        # Preserve existing persistent flag — toggled from the dashboard, not the form
        existing_persistent = load_config().get("agents", {}).get(name, {}).get("persistent", False)

        agent_entry: Dict[str, Any] = {
            "model": model, "port": port, "ctx_size": ctx,
            "ngl": ngl, "threads": threads, "extra_flags": flags,
        }
        if idle_timeout is not None:
            agent_entry["idle_timeout"] = idle_timeout
        if existing_persistent:
            agent_entry["persistent"] = True

        config = load_config()
        config.setdefault("agents", {})[name] = agent_entry
        if save_config(config):
            self.notify(f"✓ Agent '{name}' saved!", severity="success")
            self.dismiss()
            if hasattr(self.app, "refresh_status"):
                self.app.refresh_status()
        else:
            self.notify("Failed to save config.", severity="error")


class LLauncherTUI(App):
    """Interactive TUI for LLauncher — auto-refreshing dashboard with per-agent controls."""

    TITLE = "🦙 LLauncher"
    SUB_TITLE = "Agent Model Manager"
    CSS = TUI_CSS

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("r", "refresh", "Refresh"),
        Binding("s", "start_selected", "Start"),
        Binding("x", "stop_selected", "Stop"),
        Binding("R", "restart_selected", "Restart"),
        Binding("l", "logs_selected", "Logs"),
        Binding("c", "configure", "Configure"),
        Binding("p", "toggle_persistent", "Persist"),
        Binding("k", "kill_orphans", "Kill Orphans", show=False),
    ]

    def on_mount(self) -> None:
        self._agent_list: List[str] = []
        self._agent_transients: Dict[str, str] = {}
        # agent -> (tokens_predicted, eval_duration, tokens_processed, prompt_eval_duration)
        self._metric_snapshots: Dict[str, tuple] = {}
        # EMA smoothed rates: agent -> (gen_toks_ema, pp_toks_ema)
        self._rate_ema: Dict[str, tuple] = {}
        self._swap_fail_count: int = 0  # consecutive /running failures
        self._setup_table()
        self._setup_messages_table()
        self.refresh_status()
        self.set_interval(3.0, self.refresh_status)
        self.set_interval(1.0, self.refresh_metrics)
        self.set_interval(2.0, self.refresh_messages)
        # Auto-start built-in proxy when configured
        config = load_config()
        if config.get("use_builtin_proxy"):
            self._start_swap_worker()

    def on_unmount(self) -> None:
        if is_builtin_proxy_running():
            stop_builtin_proxy(silent=True)

    def _setup_table(self) -> None:
        table = self.query_one("#agent-table", DataTable)
        table.add_column("Status", key="status", width=16)
        table.add_column("Agent", key="agent", width=14)
        table.add_column("Persist", key="mode", width=14)
        table.add_column("Activity", key="activity", width=18)
        table.add_column("gen tok/s", key="toks", width=10)
        table.add_column("pp tok/s", key="pp", width=10)
        table.add_column("Reqs", key="kv", width=6)
        table.add_column("Model", key="model")
        table.add_column("CTX", key="ctx", width=7)

    def _setup_messages_table(self) -> None:
        table = self.query_one("#msg-table", DataTable)
        table.add_column("Time", key="time", width=10)
        table.add_column("Agent", key="agent", width=12)
        table.add_column("Prompt", key="prompt")
        table.add_column("Response", key="response")
        table.add_column("Tokens", key="tokens", width=12)
        table.add_column("ms", key="dur", width=8)

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with TabbedContent(initial="dashboard"):
            with TabPane("Dashboard", id="dashboard"):
                yield Static("○ proxy stopped", id="swap-status")
                yield DataTable(id="agent-table", cursor_type="row", zebra_stripes=True)
                with Horizontal(id="dashboard-actions"):
                    yield Button("▶ Load", id="btn-start")
                    yield Button("■ Unload", id="btn-stop")
                    yield Button("↺ Reload", id="btn-restart")
                    yield Button("🔒 Persist", id="btn-toggle-persist")
                    yield Button("▶ Swap On", id="btn-swap-start")
                    yield Button("■ Swap Off", id="btn-swap-stop")
                    yield Button("⚠ Kill Orphans", id="btn-kill-orphans")
                    yield Button("⟳ Refresh", id="btn-refresh")
                    yield Button("⚙ Configure", id="btn-configure")

            with TabPane("Logs", id="logs"):
                with Horizontal(id="log-controls"):
                    yield Label("Agent: ")
                    yield Select(options=[], id="log-agent-select", allow_blank=True)
                    yield Button("▶ Load", id="btn-load-logs", variant="primary")
                    yield Button("⟳ Refresh", id="btn-refresh-logs")
                    yield Button("✕ Clear", id="btn-clear-logs")
                yield RichLog(id="log-viewer", highlight=False, markup=False, wrap=True)

            with TabPane("Messages", id="messages"):
                yield DataTable(id="msg-table", cursor_type="row", zebra_stripes=True)

            with TabPane("Configure", id="configure-tab"):
                yield Label(
                    "Press [bold cyan]c[/bold cyan] or the button below to open the agent configuration form.",
                    id="configure-hint",
                )
                yield Button("⚙ Open Configure Form", id="btn-open-configure", variant="primary")

    # ── Status refresh ────────────────────────────────────────────────────────

    @work(thread=True)
    def refresh_status(self) -> None:
        """Poll llama-swap API in a background thread, then update the UI."""
        try:
            config = load_config()
        except Exception:
            return

        agents = config.get("agents", {})
        agent_names = list(agents)
        swap_url = get_swap_url(config)
        swap_port = config.get("swap_port", 8080)

        # Source of truth: probe the API directly.
        # For the built-in proxy we can short-circuit to an in-process check
        # first, then still poll the HTTP API for the running-models list.
        if config.get("use_builtin_proxy"):
            if not is_builtin_proxy_running():
                running_models = None
                self._swap_fail_count += 1
            else:
                running_models = get_running_models(swap_url)
                self._swap_fail_count = 0
        else:
            # External llama-swap: probe the API directly (handles externally-started swap).
            # Use a consecutive failure counter so a single timeout during model
            # swapping doesn't flash SWAP DOWN in the UI.
            running_models = get_running_models(swap_url)
            if running_models is None:
                self._swap_fail_count += 1
            else:
                self._swap_fail_count = 0
        # Only declare swap down after 2 consecutive failures (avoids transient flash
        # while a model is being loaded/unloaded)
        swap_running = running_models is not None or self._swap_fail_count < 2

        orphans = find_orphaned_backends(config)

        # Don't probe /upstream/{model}/slots or /metrics while any swap is in
        # progress.  Those proxy endpoints are interpreted by llama-swap as a
        # request to LOAD the model, which causes the "loaded-then-immediately-
        # unloaded" race: the pending slots GET re-triggers the previous model
        # after the new one finishes loading.
        any_transient = bool(self._agent_transients)

        rows = []
        for ag in agent_names:
            ac = agents[ag]
            model = Path(ac.get("model", "")).name
            ctx_val = ac.get("ctx_size", config.get("default_ctx"))
            ctx_str = f"{ctx_val // 1024}K" if isinstance(ctx_val, int) else str(ctx_val or "—")
            api_status = (running_models or {}).get(ag) if swap_running else None
            persistent = bool(ac.get("persistent"))

            slots_info = None
            if api_status == "ready" and not any_transient:
                slots_info = get_model_slots(swap_url, ag)
            else:
                self._metric_snapshots.pop(ag, None)
                self._rate_ema.pop(ag, None)

            # Pull current smoothed rates (updated by refresh_metrics, a faster timer)
            gen_str, pp_str, kv_str = "—", "—", "—"
            if ag in self._rate_ema:
                gen_ema, pp_ema, req_ema, _kv = self._rate_ema[ag]
                gen_str = f"{gen_ema:.1f}" if gen_ema > 0 else "—"
                pp_str  = f"{pp_ema:.1f}"  if pp_ema  > 0 else "—"
                kv_str  = str(int(round(req_ema))) if req_ema > 0 else "—"

            rows.append((ag, api_status, persistent, slots_info, gen_str, pp_str, kv_str, model, ctx_str))

        def update_ui() -> None:
            # Swap status indicator
            swap_widget = self.query_one("#swap-status", Static)
            if orphans:
                pids = ", ".join(f"PID {o['pid']} :{o['port']}" for o in orphans)
                swap_widget.update(
                    f"[bold yellow]⚠ Orphaned llama-server detected:[/bold yellow]"
                    f" [yellow]{pids}[/yellow]"
                    f"  [dim]— press K to kill[/dim]"
                )
            elif swap_running:
                proxy_label = "proxy" if config.get("use_builtin_proxy") else "llama-swap"
                swap_widget.update(
                    f"[bold green]● {proxy_label} running[/bold green]"
                    f"  [dim]localhost:{swap_port}[/dim]"
                )
            else:
                proxy_label = "proxy" if config.get("use_builtin_proxy") else "llama-swap"
                swap_widget.update(
                    f"[dim red]○ {proxy_label} stopped[/dim red]"
                    "  [dim]press Swap On to start[/dim]"
                )

            table = self.query_one("#agent-table", DataTable)
            saved_cursor = table.cursor_row
            names_changed = agent_names != self._agent_list

            table.clear()
            self._agent_list = agent_names[:]
            for ag, api_status, persistent, slots_info, gen_str, pp_str, kv_str, model, ctx_str in rows:
                mode_text = (
                    Text("🔒 Persistent", style="bold magenta")
                    if persistent else Text("⟳ Ephemeral", style="dim")
                )
                if slots_info is None:
                    activity_text = Text("—", style="dim")
                elif slots_info["processing"] > 0:
                    activity_text = Text(
                        f"● GENERATING {slots_info['processing']}/{slots_info['total']}",
                        style="bold green"
                    )
                else:
                    activity_text = Text("○ IDLE", style="dim cyan")
                table.add_row(
                    _make_status_text(api_status, self._agent_transients.get(ag)),
                    Text(ag, style="bold cyan"),
                    mode_text,
                    activity_text,
                    Text(gen_str, style="yellow"),
                    Text(pp_str, style="cyan"),
                    Text(kv_str, style="blue"),
                    Text(model, style="magenta"),
                    Text(ctx_str, style="green"),
                    key=ag,
                )
            if 0 <= saved_cursor < table.row_count:
                table.move_cursor(row=saved_cursor)

            if names_changed:
                log_select = self.query_one("#log-agent-select", Select)
                try:
                    log_select.set_options(
                        [(ag, ag) for ag in agent_names] + [("llama-swap (server log)", "llama-swap")]
                    )
                except Exception:
                    pass

        self.call_from_thread(update_ui)

    _EMA_ALPHA = 0.35  # smoothing factor: higher = faster response, more jitter

    @work(thread=True)
    def refresh_metrics(self) -> None:
        """Fast (1 s) metrics-only poll: updates gen tok/s, pp tok/s, and KV% via EMA."""
        try:
            config = load_config()
        except Exception:
            return

        if self._agent_transients:
            return  # skip during load/unload to avoid triggering model loads

        swap_url = get_swap_url(config)
        agent_names = list(config.get("agents", {}))
        now = time.monotonic()
        updates: Dict[str, tuple] = {}

        for ag in agent_names:
            m = get_model_metrics(swap_url, ag)
            if m is None:
                continue

            tok_pred     = m.get("tokens_predicted", 0.0)
            pred_secs    = m.get("pred_seconds_total", 0.0)
            prompt_toks  = m.get("prompt_tokens_total", 0.0)
            prompt_secs  = m.get("prompt_seconds_total", 0.0)
            gen_gauge    = m.get("gen_rate_gauge", -1.0)
            pp_gauge     = m.get("pp_rate_gauge", -1.0)
            reqs         = m.get("requests_processing", 0.0)
            kv_ratio     = m.get("kv_cache_ratio", -1.0)

            prev = self._metric_snapshots.get(ag)
            gen_rate = 0.0
            pp_rate  = 0.0
            if gen_gauge >= 0:
                # Prefer the server-computed rate gauge (most accurate)
                gen_rate = gen_gauge
            elif prev is not None:
                # Fall back: delta tokens / delta inference time (or wall-clock)
                p_tok_pred, p_pred_secs, p_prompt_toks, p_prompt_secs, p_time = prev
                delta_t   = now - p_time
                delta_gen = tok_pred - p_tok_pred
                delta_dur = pred_secs - p_pred_secs
                if delta_gen >= 0:
                    if delta_dur > 0:
                        gen_rate = delta_gen / delta_dur
                    elif delta_t > 0:
                        gen_rate = delta_gen / delta_t

            if pp_gauge >= 0:
                pp_rate = pp_gauge
            elif prev is not None:
                p_tok_pred, p_pred_secs, p_prompt_toks, p_prompt_secs, p_time = prev
                delta_t   = now - p_time
                delta_pp  = prompt_toks - p_prompt_toks
                delta_pe  = prompt_secs - p_prompt_secs
                if delta_pp >= 0:
                    if delta_pe > 0:
                        pp_rate = delta_pp / delta_pe
                    elif delta_t > 0 and delta_pp > 0:
                        pp_rate = delta_pp / delta_t

            self._metric_snapshots[ag] = (tok_pred, pred_secs, prompt_toks, prompt_secs, now)

            # EMA smoothing (reduces single-poll noise)
            prev_ema = self._rate_ema.get(ag, (0.0, 0.0, 0.0, -1.0))
            alpha = self._EMA_ALPHA
            new_gen = alpha * gen_rate + (1 - alpha) * prev_ema[0]
            new_pp  = alpha * pp_rate  + (1 - alpha) * prev_ema[1]
            new_req = alpha * reqs     + (1 - alpha) * prev_ema[2]
            updates[ag] = (new_gen, new_pp, new_req, kv_ratio)

        def apply():
            self._rate_ema.update(updates)
            # Refresh table cells in-place without a full clear/rebuild
            try:
                table = self.query_one("#agent-table", DataTable)
                for ag, (gen_ema, pp_ema, req_ema, kv_r) in updates.items():
                    gen_str = f"{gen_ema:.1f}" if gen_ema > 0 else "—"
                    pp_str  = f"{pp_ema:.1f}"  if pp_ema  > 0 else "—"
                    req_str = str(int(round(req_ema))) if req_ema > 0 else "—"
                    try:
                        table.update_cell(ag, "toks", Text(gen_str, style="yellow"), update_width=False)
                        table.update_cell(ag, "pp",   Text(pp_str,  style="cyan"),   update_width=False)
                        table.update_cell(ag, "kv",   Text(req_str, style="blue"),   update_width=False)
                    except Exception:
                        pass
            except Exception:
                pass

        self.call_from_thread(apply)

    # ── Button / key actions ──────────────────────────────────────────────────

    def _get_selected_agent(self) -> Optional[str]:
        table = self.query_one("#agent-table", DataTable)
        idx = table.cursor_row
        if 0 <= idx < len(self._agent_list):
            return self._agent_list[idx]
        return None

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        actions = {
            "btn-refresh": self.refresh_status,
            "btn-start": self.action_start_selected,
            "btn-stop": self.action_stop_selected,
            "btn-restart": self.action_restart_selected,
            "btn-toggle-persist": self.action_toggle_persistent,
            "btn-swap-start": self._start_swap_worker,
            "btn-swap-stop": self._stop_swap_worker,
            "btn-kill-orphans": self.action_kill_orphans,
            "btn-configure": self.action_configure,
            "btn-open-configure": self.action_configure,
            "btn-load-logs": self._load_log,
            "btn-refresh-logs": self._load_log,
            "btn-clear-logs": lambda: self.query_one("#log-viewer", RichLog).clear(),
        }
        fn = actions.get(bid)
        if fn:
            fn()

    @work(thread=True)
    def refresh_messages(self) -> None:
        """Update the Messages tab from the captured proxy message queue."""
        msgs = list(_proxy_messages)  # deque iteration is thread-safe

        def update_ui() -> None:
            try:
                table = self.query_one("#msg-table", DataTable)
            except Exception:
                return
            table.clear()
            for msg in msgs[:100]:
                t = time.strftime("%H:%M:%S", time.localtime(msg.timestamp))
                tok_str = (
                    f"{msg.tokens_prompt}→{msg.tokens_completion}"
                    if msg.tokens_prompt or msg.tokens_completion
                    else "—"
                )
                dur_str = f"{msg.duration_ms:.0f}"
                prompt_preview = msg.prompt[:60] + "…" if len(msg.prompt) > 60 else msg.prompt
                resp_preview = msg.response[:60] + "…" if len(msg.response) > 60 else msg.response
                table.add_row(
                    Text(t, style="dim"),
                    Text(msg.agent, style="bold cyan"),
                    Text(prompt_preview, style="white"),
                    Text(resp_preview, style="dim"),
                    Text(tok_str, style="yellow"),
                    Text(dur_str, style="green"),
                    key=msg.id,
                )

        self.call_from_thread(update_ui)

    def action_refresh(self) -> None:
        self.refresh_status()

    def action_configure(self) -> None:
        self.push_screen(ConfigureScreen())

    def action_toggle_persistent(self) -> None:
        agent = self._get_selected_agent()
        if not agent:
            self.notify("Select an agent row first.", severity="warning")
            return
        config = load_config()
        ac = config.get("agents", {}).get(agent, {})
        now_persistent = not ac.get("persistent", False)
        if now_persistent:
            ac["persistent"] = True
        else:
            ac.pop("persistent", None)
        config["agents"][agent] = ac
        if save_config(config):
            label = "🔒 Persistent" if now_persistent else "⟳ Ephemeral"
            self.notify(f"{agent} → {label}", timeout=3)
            self.refresh_status()
        else:
            self.notify("Failed to save config.", severity="error")

    def action_kill_orphans(self) -> None:
        """Kill any orphaned llama-server processes on backend ports."""
        config = load_config()
        orphans = find_orphaned_backends(config)
        if not orphans:
            self.notify("No orphaned processes found.", timeout=2)
            return
        killed = kill_orphaned_backends(config)
        if killed:
            pids = ", ".join(str(p) for p in killed)
            self.notify(f"Killed orphaned processes: {pids}", severity="warning", timeout=4)
            self.refresh_status()
        else:
            self.notify("Could not kill orphaned processes.", severity="error", timeout=3)

    def action_start_selected(self) -> None:
        agent = self._get_selected_agent()
        if agent:
            self._start_agent_worker(agent)
        else:
            self.notify("Select an agent row first.", severity="warning")

    def action_stop_selected(self) -> None:
        agent = self._get_selected_agent()
        if agent:
            self._stop_agent_worker(agent)
        else:
            self.notify("Select an agent row first.", severity="warning")

    def action_restart_selected(self) -> None:
        agent = self._get_selected_agent()
        if agent:
            self._restart_agent_worker(agent)
        else:
            self.notify("Select an agent row first.", severity="warning")

    def action_logs_selected(self) -> None:
        agent = self._get_selected_agent()
        if not agent:
            self.notify("Select an agent row first.", severity="warning")
            return
        log_select = self.query_one("#log-agent-select", Select)
        try:
            log_select.value = agent
        except Exception:
            pass
        self.query_one(TabbedContent).active = "logs"
        self._load_log()

    # ── Per-agent workers ────────────────────────────────────────────────────

    @work(thread=True)
    def _start_agent_worker(self, agent: str) -> None:
        config = load_config()

        # Check for orphaned backends before attempting to load.
        # An orphaned llama-server on a backend port will cause the swap to
        # fail or produce the "flashing" behaviour the user sees.
        orphans = find_orphaned_backends(config)
        if orphans:
            pids = ", ".join(f"PID {o['pid']} :{o['port']}" for o in orphans)
            def warn_orphan():
                self.notify(
                    f"⚠ Orphaned llama-server detected ({pids}). "
                    f"Press K to kill before loading.",
                    severity="warning",
                    timeout=8,
                )
            self.call_from_thread(warn_orphan)
            return

        def begin():
            self._agent_transients[agent] = "loading"
            self.refresh_status()
            self.notify(f"Loading {agent}…", timeout=2)
        self.call_from_thread(begin)

        ok = preload_model(get_swap_url(config), agent)

        def done():
            self._agent_transients.pop(agent, None)
            self.refresh_status()
            if ok:
                self.notify(f"✓ {agent} loaded!", severity="information", timeout=3)
            else:
                self.notify(f"✗ Failed to load {agent}. Is swap running?", severity="error", timeout=4)
        self.call_from_thread(done)

    @work(thread=True)
    def _stop_agent_worker(self, agent: str) -> None:
        def begin():
            self._agent_transients[agent] = "unloading"
            self.refresh_status()
            self.notify(f"Unloading {agent}…", timeout=2)
        self.call_from_thread(begin)

        config = load_config()
        unload_model(get_swap_url(config), agent)

        def done():
            self._agent_transients.pop(agent, None)
            self.refresh_status()
            self.notify(f"{agent} unloaded.", timeout=2)
        self.call_from_thread(done)

    @work(thread=True)
    def _restart_agent_worker(self, agent: str) -> None:
        def set_unloading():
            self._agent_transients[agent] = "unloading"
            self.refresh_status()
            self.notify(f"Reloading {agent}…", timeout=3)
        self.call_from_thread(set_unloading)

        config = load_config()
        swap_url = get_swap_url(config)
        unload_model(swap_url, agent)

        def set_loading():
            self._agent_transients[agent] = "loading"
            self.refresh_status()
        self.call_from_thread(set_loading)

        ok = preload_model(swap_url, agent)

        def done():
            self._agent_transients.pop(agent, None)
            self.refresh_status()
            if ok:
                self.notify(f"↺ {agent} reloaded.", timeout=3)
            else:
                self.notify(f"✗ Failed to reload {agent}.", severity="error", timeout=4)
        self.call_from_thread(done)

    @work(thread=True)
    def _start_swap_worker(self) -> None:
        config = load_config()
        if config.get("use_builtin_proxy"):
            self.call_from_thread(lambda: self.notify("Starting built-in proxy…", timeout=2))
            ok = start_builtin_proxy(config, silent=True)
            label = "✓ Built-in proxy started!" if ok else "✗ Failed to start proxy (port in use?)."
        else:
            self.call_from_thread(lambda: self.notify("Starting llama-swap…", timeout=2))
            ok = start_swap(config, silent=True)
            label = "✓ llama-swap started!" if ok else "✗ Failed to start llama-swap."

        def done():
            self.refresh_status()
            self.notify(label, severity="information" if ok else "error", timeout=3)
        self.call_from_thread(done)

    @work(thread=True)
    def _stop_swap_worker(self) -> None:
        config = load_config()
        if config.get("use_builtin_proxy"):
            self.call_from_thread(lambda: self.notify("Stopping proxy…", timeout=2))
            stop_builtin_proxy(silent=True)
            label = "Built-in proxy stopped."
        else:
            self.call_from_thread(lambda: self.notify("Stopping llama-swap…", timeout=2))
            stop_swap(config, silent=True)
            label = "llama-swap stopped."

        def done():
            self.refresh_status()
            self.notify(label, timeout=2)
        self.call_from_thread(done)

    # ── Log viewer ────────────────────────────────────────────────────────────

    def _load_log(self) -> None:
        log_select = self.query_one("#log-agent-select", Select)
        if log_select.value is Select.BLANK:
            self.notify("Select an agent to view logs.", severity="warning")
            return
        self._load_log_worker(str(log_select.value))

    @work(thread=True)
    def _load_log_worker(self, agent: str) -> None:
        try:
            config = load_config()
            log_path = get_swap_log_path(config) if agent == "llama-swap" else get_log_path(config, agent)
            if not log_path.exists():
                def no_log():
                    lw = self.query_one("#log-viewer", RichLog)
                    lw.clear()
                    lw.write(f"No log file yet for '{agent}'.")
                self.call_from_thread(no_log)
                return
            result = subprocess.run(
                ["tail", "-n", "300", str(log_path)],
                capture_output=True, text=True,
            )
            lines = result.stdout.splitlines()

            def update_log():
                lw = self.query_one("#log-viewer", RichLog)
                lw.clear()
                lw.write(f"── {agent}  ({log_path}) ──\n")
                for line in lines:
                    lw.write(Text.from_ansi(line))
                lw.scroll_end(animate=False)

            self.call_from_thread(update_log)
        except Exception as e:
            self.call_from_thread(lambda: self.notify(f"Log error: {e}", severity="error"))


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    try:
        config = load_config()
        for k in ["data_dir", "pid_dir", "log_dir", "cache_dir", "models_dir"]:
            if k in config:
                Path(str(config[k])).expanduser().mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    if len(sys.argv) > 1:
        app()
    else:
        LLauncherTUI().run()
