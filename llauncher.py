#!/usr/bin/env python3
"""
LLauncher - Agent-based llama-server manager
Manages multiple llama.cpp servers for different AI agents.
"""

import contextlib
import os
import shlex
import sys
import time
import subprocess
import shutil
import socket
from pathlib import Path
from typing import Dict, Any, Optional, List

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
from textual.containers import Container, Horizontal, Vertical, Grid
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
    for flag in agent_config.get("extra_flags", []):
        for part in shlex.split(str(flag)):
            cmd.append(os.path.expanduser(part) if part.startswith("~") else part)
    cmd.extend(["--cont-batching", "--no-mmap"])
    return cmd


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


# ── Setup helpers ─────────────────────────────────────────────────────────────

def create_default_config(config_path: Path) -> None:
    default: Dict[str, Any] = {
        "llama_server_bin": "llama-server",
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
    flags_str = Prompt.ask("Extra flags (comma-sep)", default=",".join(existing.get("extra_flags", ["--flash-attn"])))
    extra_flags = [f.strip() for f in flags_str.split(",") if f.strip()]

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

#btn-open-configure {
    margin: 1 0;
}

/* ── Configure screen ─────────────────────────────────────── */
ConfigureScreen Container {
    width: 82%;
    height: 92%;
    border: round #30363d;
    background: #161b22;
    padding: 1 2;
}
#cfg-form-grid {
    grid-size: 2;
    grid-gutter: 1 3;
    padding: 1 0;
    height: auto;
}
#cfg-model-list {
    height: 8;
    border: round #30363d;
    margin-bottom: 1;
}
#cfg-model-list:focus {
    border: round #58a6ff;
}
Label.cfg-title {
    text-style: bold;
    color: #58a6ff;
    text-align: center;
    padding: 0 0 1 0;
}
#cfg-actions {
    margin-top: 1;
    height: 3;
    align: left middle;
}
"""


def _make_status_text(running: bool, transient: Optional[str] = None) -> Text:
    """Return a coloured status cell for the DataTable."""
    if transient == "starting":
        return Text("⏳ STARTING", style="bold yellow")
    if transient == "stopping":
        return Text("⏳ STOPPING", style="bold yellow")
    if running:
        return Text("● RUNNING", style="bold green")
    return Text("○ STOPPED", style="dim red")


class ConfigureScreen(Screen):
    """Guided agent configuration screen with animated model browser."""

    BINDINGS = [Binding("escape", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with Container():
            yield Label("⚙  Configure Agent", classes="cfg-title")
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
                yield Label("Extra flags (comma-sep):")
                yield Input(placeholder="--flash-attn", id="cfg-flags")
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
        self._model_list.clear()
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
        self.query_one("#cfg-flags", Input).value = ",".join(ac.get("extra_flags", []))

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
        flags = [
            f.strip()
            for f in (self.query_one("#cfg-flags", Input).value or "").split(",")
            if f.strip()
        ]

        config = load_config()
        config.setdefault("agents", {})[name] = {
            "model": model, "port": port, "ctx_size": ctx,
            "ngl": ngl, "threads": threads, "extra_flags": flags,
        }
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
    ]

    def on_mount(self) -> None:
        self._agent_list: List[str] = []
        self._agent_transients: Dict[str, str] = {}  # agent -> "starting"|"stopping"
        self._setup_table()
        self.refresh_status()
        self.set_interval(3.0, self.refresh_status)

    def _setup_table(self) -> None:
        table = self.query_one("#agent-table", DataTable)
        table.add_column("Status", key="status", width=14)
        table.add_column("Agent", key="agent", width=14)
        table.add_column("Port", key="port", width=7)
        table.add_column("Model", key="model")
        table.add_column("PID", key="pid", width=9)
        table.add_column("CTX", key="ctx", width=7)

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with TabbedContent(initial="dashboard"):
            with TabPane("Dashboard", id="dashboard"):
                yield DataTable(id="agent-table", cursor_type="row", zebra_stripes=True)
                with Horizontal(id="dashboard-actions"):
                    yield Button("▶ Start", id="btn-start")
                    yield Button("■ Stop", id="btn-stop")
                    yield Button("↺ Restart", id="btn-restart")
                    yield Button("▶▶ All On", id="btn-start-all")
                    yield Button("■■ All Off", id="btn-stop-all")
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

            with TabPane("Configure", id="configure-tab"):
                yield Label(
                    "Press [bold cyan]c[/bold cyan] or the button below to open the agent configuration form.",
                    id="configure-hint",
                )
                yield Button("⚙ Open Configure Form", id="btn-open-configure", variant="primary")

    # ── Status refresh ────────────────────────────────────────────────────────

    @work(thread=True)
    def refresh_status(self) -> None:
        """Poll all agent statuses in a background thread, then update the UI."""
        try:
            config = load_config()
        except Exception:
            return
        agents = config.get("agents", {})
        agent_names = list(agents)

        rows = []
        for ag in agent_names:
            ac = agents[ag]
            pid_path = get_pid_path(config, ag)
            running = is_running(pid_path)
            pid = read_pid(pid_path)
            port = ac.get("port", "N/A")
            model = Path(ac.get("model", "")).name
            ctx_val = ac.get("ctx_size", config.get("default_ctx"))
            ctx_str = f"{ctx_val // 1024}K" if isinstance(ctx_val, int) else str(ctx_val or "—")
            rows.append((ag, running, pid, port, model, ctx_str))

        def update_ui() -> None:
            table = self.query_one("#agent-table", DataTable)
            saved_cursor = table.cursor_row
            names_changed = agent_names != self._agent_list

            if names_changed:
                table.clear()
                self._agent_list = agent_names[:]
                for ag, running, pid, port, model, ctx_str in rows:
                    table.add_row(
                        _make_status_text(running, self._agent_transients.get(ag)),
                        Text(ag, style="bold cyan"),
                        Text(str(port), style="blue"),
                        Text(model, style="magenta"),
                        Text(str(pid or "—"), style="yellow"),
                        Text(ctx_str, style="green"),
                        key=ag,
                    )
                if 0 <= saved_cursor < table.row_count:
                    table.move_cursor(row=saved_cursor)
                # Keep log agent select in sync
                log_select = self.query_one("#log-agent-select", Select)
                try:
                    log_select.set_options([(ag, ag) for ag in agent_names])
                except Exception:
                    pass
            else:
                for ag, running, pid, _port, _model, _ctx in rows:
                    try:
                        table.update_cell(
                            ag, "status",
                            _make_status_text(running, self._agent_transients.get(ag)),
                            update_width=False,
                        )
                        table.update_cell(
                            ag, "pid",
                            Text(str(pid or "—"), style="yellow"),
                            update_width=False,
                        )
                    except Exception:
                        pass

        self.call_from_thread(update_ui)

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
            "btn-start-all": self._start_all_workers,
            "btn-stop-all": self._stop_all_workers,
            "btn-configure": self.action_configure,
            "btn-open-configure": self.action_configure,
            "btn-load-logs": self._load_log,
            "btn-refresh-logs": self._load_log,
            "btn-clear-logs": lambda: self.query_one("#log-viewer", RichLog).clear(),
        }
        fn = actions.get(bid)
        if fn:
            fn()

    def action_refresh(self) -> None:
        self.refresh_status()

    def action_configure(self) -> None:
        self.push_screen(ConfigureScreen())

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
        def begin():
            self._agent_transients[agent] = "starting"
            self.refresh_status()
            self.notify(f"Starting {agent}…", timeout=2)

        self.call_from_thread(begin)
        config = load_config()
        ok = start_agent(config, agent, verbose=False, silent=True)

        def done():
            self._agent_transients.pop(agent, None)
            self.refresh_status()
            if ok:
                self.notify(f"✓ {agent} started!", severity="information", timeout=3)
            else:
                self.notify(f"✗ Failed to start {agent}.", severity="error", timeout=4)

        self.call_from_thread(done)

    @work(thread=True)
    def _stop_agent_worker(self, agent: str) -> None:
        def begin():
            self._agent_transients[agent] = "stopping"
            self.refresh_status()
            self.notify(f"Stopping {agent}…", timeout=2)

        self.call_from_thread(begin)
        config = load_config()
        stop_agent(config, agent, silent=True)

        def done():
            self._agent_transients.pop(agent, None)
            self.refresh_status()
            self.notify(f"{agent} stopped.", timeout=2)

        self.call_from_thread(done)

    @work(thread=True)
    def _restart_agent_worker(self, agent: str) -> None:
        def set_stopping():
            self._agent_transients[agent] = "stopping"
            self.refresh_status()
            self.notify(f"Restarting {agent}…", timeout=3)

        self.call_from_thread(set_stopping)
        config = load_config()
        stop_agent(config, agent, silent=True)
        time.sleep(1)

        def set_starting():
            self._agent_transients[agent] = "starting"
            self.refresh_status()

        self.call_from_thread(set_starting)
        ok = start_agent(config, agent, verbose=False, silent=True)

        def done():
            self._agent_transients.pop(agent, None)
            self.refresh_status()
            if ok:
                self.notify(f"↺ {agent} restarted.", timeout=3)
            else:
                self.notify(f"✗ Failed to restart {agent}.", severity="error", timeout=4)

        self.call_from_thread(done)

    def _start_all_workers(self) -> None:
        for ag in self._agent_list:
            self._start_agent_worker(ag)

    def _stop_all_workers(self) -> None:
        for ag in reversed(self._agent_list):
            self._stop_agent_worker(ag)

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
            log_path = get_log_path(config, agent)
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
