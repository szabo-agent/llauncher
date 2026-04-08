#!/usr/bin/env python3
"""
LLauncher - Agent-based llama-server manager
Manages multiple llama.cpp servers for different AI agents.
"""

import os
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
from rich import print as rprint

# Textual TUI imports
from textual.app import App, ComposeResult
from textual.widgets import Header, Footer, Button, Static, DataTable, Input, Label, Select, TabbedContent, TabPane
from textual.containers import Container, Horizontal, Vertical, Grid
from textual.screen import Screen
from textual import work
from textual.reactive import reactive

app = typer.Typer(
    name="llauncher",
    help="Launch and manage llama-servers for different agents like brain, coder, researcher.",
    add_completion=False,
)
console = Console()

# Default config path
DEFAULT_CONFIG = Path("config.yaml")
CONFIG_PATH = os.getenv("LLAUNCHER_CONFIG", str(DEFAULT_CONFIG))

def load_config() -> Dict[str, Any]:
    """Load configuration from YAML."""
    config_path = Path(CONFIG_PATH).expanduser()
    if not config_path.exists():
        console.print(f"[red]Config file not found: {config_path}. Please create one.[/red]")
        raise typer.Exit(1)
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Expand user paths
    for key in ["data_dir", "log_dir", "pid_dir", "cache_dir"]:
        if key in config:
            config[key] = Path(config[key]).expanduser()
    
    if "llama_server_bin" in config:
        bin_path = Path(config["llama_server_bin"]).expanduser()
        if not bin_path.is_absolute():
            # Assume in PATH for now
            pass
        config["llama_server_bin"] = str(bin_path)
    
    for agent_name, agent_config in config.get("agents", {}).items():
        if "model" in agent_config:
            agent_config["model"] = str(Path(agent_config["model"]).expanduser())
    
    return config


def save_config(config: Dict[str, Any], config_path: str = CONFIG_PATH) -> bool:
    """Save updated config back to YAML (without expanded paths)."""
    try:
        config_path = Path(config_path).expanduser()
        # Convert Path objects to strings — yaml.safe_dump can't serialize pathlib.Path
        save_data = {}
        for k, v in config.items():
            if isinstance(v, Path):
                save_data[k] = str(v)
            elif k == "agents" and isinstance(v, dict):
                save_data[k] = {
                    agent_name: {
                        kk: str(vv) if isinstance(vv, Path) else vv
                        for kk, vv in ac.items()
                    }
                    for agent_name, ac in v.items()
                }
            else:
                save_data[k] = v
        with open(config_path, "w") as f:
            yaml.safe_dump(save_data, f, sort_keys=False, indent=2)
        console.print(f"[green]Config saved to {config_path}[/green]")
        return True
    except Exception as e:
        console.print(f"[red]Failed to save config: {e}[/red]")
        return False


def get_agent_config(config: Dict, agent: str) -> Dict:
    """Get config for specific agent."""
    agents = config.get("agents", {})
    if agent not in agents:
        console.print(f"[red]Unknown agent: {agent}. Available: {list(agents.keys())}[/red]")
        raise typer.Exit(1)
    return agents[agent]


def get_pid_path(config: Dict, agent: str) -> Path:
    """Get PID file path for agent."""
    pid_dir = config.get("pid_dir", Path("~/.llauncher/pids").expanduser())
    pid_dir.mkdir(parents=True, exist_ok=True)
    return pid_dir / f"{agent}.pid"


def get_log_path(config: Dict, agent: str) -> Path:
    """Get log file path for agent."""
    log_dir = config.get("log_dir", Path("~/.llauncher/logs").expanduser())
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{agent}.log"


def is_running(pid_path: Path) -> bool:
    """Check if process is running."""
    if not pid_path.exists():
        return False
    try:
        with open(pid_path, "r") as f:
            pid = int(f.read().strip())
        process = psutil.Process(pid)
        # Check if it's still a llama-server process
        if "llama-server" in " ".join(process.cmdline()).lower():
            return True
        else:
            # Stale PID
            pid_path.unlink()
            return False
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, FileNotFoundError):
        if pid_path.exists():
            pid_path.unlink()
        return False


def read_pid(pid_path: Path) -> Optional[int]:
    """Read PID from file."""
    if not pid_path.exists():
        return None
    try:
        with open(pid_path, "r") as f:
            return int(f.read().strip())
    except:
        return None


def save_pid(pid_path: Path, pid: int):
    """Save PID to file."""
    with open(pid_path, "w") as f:
        f.write(str(pid))


def build_server_command(config: Dict, agent: str, agent_config: Dict) -> List[str]:
    """Build the llama-server command."""
    cmd = [
        config.get("llama_server_bin", "llama-server"),
        "--model", agent_config["model"],
        "-c", str(agent_config.get("ctx_size", config.get("default_ctx", 32768))),
        "--port", str(agent_config.get("port", config.get("base_port", 8080) + 1)),
        "-ngl", str(agent_config.get("ngl", config.get("default_ngl", 43))),
        "-t", str(agent_config.get("threads", config.get("default_threads", 8))),
        "--host", agent_config.get("host", config.get("default_host", "0.0.0.0")),
    ]
    
    # Add extra flags
    for flag in agent_config.get("extra_flags", []):
        cmd.append(flag)
    
    # Note: System prompts are now handled client-side via the /v1/chat/completions API
    # using a "system" role message. See llama.cpp server docs.
    # --system-prompt flag was removed from llama-server.
    
    # Useful additional defaults
    cmd.extend([
        "--cont-batching",  # continuous batching for better performance
        "--no-mmap",        # sometimes better with certain setups
    ])
    
    return cmd


def start_agent(config: Dict, agent: str, verbose: bool = True):
    """Start a specific agent server."""
    agent_config = get_agent_config(config, agent)
    pid_path = get_pid_path(config, agent)
    log_path = get_log_path(config, agent)
    
    if is_running(pid_path):
        console.print(f"[yellow]{agent} is already running.[/yellow]")
        return
    
    # Ensure model exists
    model_path = Path(agent_config["model"])
    if not model_path.exists():
        console.print(f"[red]Model not found for {agent}: {model_path}[/red]")
        console.print("[yellow]Update config.yaml with correct model paths.[/yellow]")
        return
    
    cmd = build_server_command(config, agent, agent_config)
    
    if verbose:
        console.print(f"[green]Starting {agent} on port {agent_config.get('port', 8081)}...[/green]")
        console.print(f"[dim]Command: {' '.join(cmd)}[/dim]")
    
    try:
        # Start process with log redirection
        with open(log_path, "w") as log_file:
            process = subprocess.Popen(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # detach somewhat
                cwd=config.get("data_dir", Path.cwd())
            )
        
        save_pid(pid_path, process.pid)
        console.print(f"[green]✓ {agent} started with PID {process.pid}[/green]")
        console.print(f"[blue]Log: {log_path}[/blue]")
        console.print(f"[blue]API available at http://localhost:{agent_config.get('port', 8081)}[/blue]")
        
    except FileNotFoundError:
        console.print("[red]llama-server binary not found. Install llama.cpp or update config.[/red]")
        console.print("[yellow]See: https://github.com/ggerganov/llama.cpp[/yellow]")
    except Exception as e:
        console.print(f"[red]Failed to start {agent}: {e}[/red]")


def stop_agent(config: Dict, agent: str, force: bool = False):
    """Stop a specific agent server."""
    pid_path = get_pid_path(config, agent)
    pid = read_pid(pid_path)
    
    if not pid:
        if is_running(pid_path):  # double check
            console.print(f"[yellow]{agent} PID file missing but may be running.[/yellow]")
        else:
            console.print(f"[yellow]{agent} is not running.[/yellow]")
        return
    
    try:
        process = psutil.Process(pid)
        if force:
            process.kill()
            console.print(f"[red]Force killed {agent} (PID {pid})[/red]")
        else:
            process.terminate()
            console.print(f"[yellow]Stopping {agent} (PID {pid})...[/yellow]")
            try:
                process.wait(timeout=5)
                console.print(f"[green]✓ {agent} stopped.[/green]")
            except psutil.TimeoutExpired:
                process.kill()
                console.print(f"[red]{agent} did not stop gracefully, killed.[/red]")
        
        if pid_path.exists():
            pid_path.unlink()
    except psutil.NoSuchProcess:
        console.print(f"[yellow]{agent} process not found. Cleaning up.[/yellow]")
        if pid_path.exists():
            pid_path.unlink()
    except Exception as e:
        console.print(f"[red]Error stopping {agent}: {e}[/red]")


@app.command()
def start(
    agent: str = typer.Argument(None, help="Agent name (brain, coder, researcher) or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Start all agents"),
    verbose: bool = typer.Option(True, "--verbose", "-v", help="Verbose output"),
):
    """Start one or all agent servers."""
    config = load_config()
    agents = config.get("agents", {})
    
    if all_agents:
        for ag in agents.keys():
            start_agent(config, ag, verbose)
    elif agent:
        start_agent(config, agent, verbose)
    else:
        console.print("[red]Specify an agent or use --all.[/red]")
        raise typer.Exit(1)


@app.command()
def stop(
    agent: str = typer.Argument(None, help="Agent name or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Stop all agents"),
    force: bool = typer.Option(False, "--force", "-f", "--kill", help="Force kill processes"),
):
    """Stop one or all agent servers."""
    config = load_config()
    agents = config.get("agents", {})
    
    if all_agents:
        for ag in list(agents.keys())[::-1]:  # reverse to avoid dependency issues
            stop_agent(config, ag, force)
    elif agent:
        stop_agent(config, agent, force)
    else:
        console.print("[red]Specify an agent or use --all.[/red]")
        raise typer.Exit(1)


@app.command()
def restart(
    agent: str = typer.Argument(None, help="Agent name or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Restart all agents"),
):
    """Restart one or all agent servers."""
    config = load_config()
    agents_dict = config.get("agents", {})
    
    if all_agents:
        for ag in agents_dict.keys():
            console.print(f"[blue]Restarting {ag}...[/blue]")
            stop_agent(config, ag)
            time.sleep(2)  # give time to shutdown
            start_agent(config, ag)
    elif agent:
        console.print(f"[blue]Restarting {agent}...[/blue]")
        stop_agent(config, agent)
        time.sleep(2)
        start_agent(config, agent)
    else:
        console.print("[red]Specify an agent or use --all.[/red]")
        raise typer.Exit(1)


@app.command()
def status(
    agent: str = typer.Argument(None, help="Specific agent or omit for all"),
    all_agents: bool = typer.Option(True, "--all", "-a", help="Show all agents"),
):
    """Show status of agents."""
    config = load_config()
    agents = config.get("agents", {})
    targets = [agent] if agent and not all_agents else list(agents.keys())
    
    table = Table(title="LLauncher Agent Status")
    table.add_column("Agent", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("PID", style="yellow")
    table.add_column("Port", style="blue")
    table.add_column("Model", style="magenta")
    table.add_column("Log", style="dim")
    
    for ag in targets:
        if ag not in agents:
            continue
        ag_config = agents[ag]
        pid_path = get_pid_path(config, ag)
        running = is_running(pid_path)
        pid = read_pid(pid_path) or "N/A"
        port = ag_config.get("port", "N/A")
        model = Path(ag_config.get("model", "")).name
        log_path = get_log_path(config, ag).name
        
        status_str = "[bold green]RUNNING[/bold green]" if running else "[bold red]STOPPED[/bold red]"
        table.add_row(ag, status_str, str(pid), str(port), model, log_path)
    
    console.print(table)


@app.command()
def logs(
    agent: str = typer.Argument(..., help="Agent name"),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output (tail -f)"),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of lines to show"),
):
    """Show logs for an agent."""
    config = load_config()
    log_path = get_log_path(config, agent)
    
    if not log_path.exists():
        console.print(f"[yellow]No log file yet for {agent}.[/yellow]")
        return
    
    if follow:
        console.print(f"[blue]Following {log_path}... (Ctrl+C to stop)[/blue]")
        try:
            subprocess.call(["tail", "-f", str(log_path)])
        except KeyboardInterrupt:
            pass
    else:
        try:
            result = subprocess.run(["tail", "-n", str(lines), str(log_path)], capture_output=True, text=True)
            console.print(f"[dim]Last {lines} lines of {log_path}:[/dim]")
            console.print(result.stdout)
        except Exception as e:
            console.print(f"[red]Error reading logs: {e}[/red]")


@app.command("list")
def list_agents():
    """List all configured agents."""
    config = load_config()
    agents = config.get("agents", {})
    
    table = Table(title="Available Agents")
    table.add_column("Agent", style="cyan")
    table.add_column("Port", style="blue")
    table.add_column("Context", style="green")
    table.add_column("Model", style="magenta")
    
    for name, cfg in agents.items():
        table.add_row(
            name,
            str(cfg.get("port", "N/A")),
            str(cfg.get("ctx_size", config.get("default_ctx", "N/A"))),
            Path(cfg.get("model", "unknown")).name
        )
    
    console.print(table)
    console.print("\n[blue]Use `llauncher status` for runtime status.[/blue]")


@app.command()
def clear_cache(
    agent: str = typer.Argument(None, help="Agent name or omit with --all"),
    all_agents: bool = typer.Option(False, "--all", "-a", help="Clear cache for all agents"),
):
    """Clear cache for agent(s). Removes temporary files, PID if stopped, etc."""
    config = load_config()
    cache_dir = config.get("cache_dir", Path("~/.llauncher/cache").expanduser())
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    if all_agents or not agent:
        targets = list(config.get("agents", {}).keys())
    else:
        targets = [agent]
    
    for ag in targets:
        if ag not in config.get("agents", {}):
            continue
        pid_path = get_pid_path(config, ag)
        log_path = get_log_path(config, ag)
        
        stopped = not is_running(pid_path)
        
        if stopped and pid_path.exists():
            pid_path.unlink()
            console.print(f"[yellow]Removed stale PID for {ag}[/yellow]")
        
        # Clear any agent-specific cache (placeholder - extend for model cache dirs if needed)
        agent_cache = cache_dir / ag
        if agent_cache.exists():
            shutil.rmtree(agent_cache)
            console.print(f"[green]Cleared cache directory for {ag}[/green]")
        else:
            console.print(f"[dim]No cache directory for {ag}[/dim]")
    
    console.print("[green]Cache clear completed.[/green]")


@app.command()
def setup():
    """Setup directories and validate config."""
    config = load_config()  # will create dirs via getters
    data_dir = config.get("data_dir", Path("~/.llauncher").expanduser())
    data_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[green]Setup complete. Directories created under {data_dir}[/green]")
    console.print("[yellow]Remember to update model paths in config.yaml![/yellow]")
    list_agents()


class ConfigureScreen(Screen):
    """Screen for adding or modifying agents with guided configuration."""
    BINDINGS = [("escape", "dismiss", "Close")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with Container():
            yield Label("🛠 Configure Agents", classes="title")
            yield Label("Select an existing agent to edit or leave blank to add new.")
            self.agent_select = Select(
                options=[("New Agent", "new")] + [(name, name) for name in self.app.agents.keys()],
                id="agent-select"
            )
            yield self.agent_select

            with Grid(id="form-grid"):
                yield Label("Agent Name:")
                self.name_input = Input(placeholder="e.g. analyst", id="name-input")
                yield self.name_input

                yield Label("Model Path:")
                self.model_input = Input(placeholder="/path/to/model.gguf", id="model-input")
                yield self.model_input

                yield Label("Port (manual selection required):")
                self.port_input = Input(placeholder="8084", id="port-input")
                yield self.port_input

                yield Label("Context Size:")
                self.ctx_input = Input(value="32768", id="ctx-input")
                yield self.ctx_input

                yield Label("NGPU Layers (ngl):")
                self.ngl_input = Input(value="99", id="ngl-input")
                yield self.ngl_input

                yield Label("Threads:")
                self.threads_input = Input(value="8", id="threads-input")
                yield self.threads_input

                yield Label("Extra Flags (comma-separated):")
                self.flags_input = Input(placeholder="--flash-attn,--cont-batching", id="flags-input")
                yield self.flags_input

            with Horizontal():
                yield Button("Test Configuration", variant="primary", id="test-btn")
                yield Button("Save Agent", variant="success", id="save-btn")
                yield Button("Cancel", variant="error", id="cancel-btn")

    def on_mount(self) -> None:
        config = load_config()
        self.app.agents = config.get("agents", {})
        # Update select options
        self.agent_select.options = [("New Agent", "new")] + [(name, name) for name in self.app.agents.keys()]

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel-btn":
            self.dismiss()
            return

        agent_name = self.name_input.value.strip() or self.agent_select.value
        if not agent_name or agent_name == "new":
            self.notify("Please provide a valid agent name.", severity="error")
            return

        model_path = self.model_input.value.strip()
        if not model_path or not Path(model_path).expanduser().exists():
            self.notify("Model path is invalid or file does not exist.", severity="error")
            return

        try:
            port = int(self.port_input.value.strip())
            if not (1024 < port < 65535):
                raise ValueError
        except:
            self.notify("Port must be a valid number between 1025-65534.", severity="error")
            return

        # Check port availability roughly
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
        except:
            self.notify(f"Port {port} may be in use. Choose another.", severity="warning")

        ctx = int(self.ctx_input.value or 32768)
        ngl = int(self.ngl_input.value or 43)
        threads = int(self.threads_input.value or 8)
        extra_flags = [f.strip() for f in (self.flags_input.value or "").split(",") if f.strip()]

        new_agent_config = {
            "model": model_path,
            "port": port,
            "ctx_size": ctx,
            "ngl": ngl,
            "threads": threads,
            "extra_flags": extra_flags,
        }

        if event.button.id == "test-btn":
            self.notify(f"Testing {agent_name} config (model exists, port checked). Command would be: llama-server --model {model_path} --port {port} ...")
            # Could extend to temp start + healthcheck here
            config = load_config()
            temp_config = config.copy()
            temp_config.setdefault("agents", {})[agent_name] = new_agent_config
            # For full test, could call start but it's complex in TUI; this is guided validation
            self.notify("Configuration looks good! Ready to save.", severity="information")
            return

        if event.button.id == "save-btn":
            config = load_config()
            config.setdefault("agents", {})[agent_name] = new_agent_config
            if save_config(config):
                self.notify(f"Agent '{agent_name}' saved successfully!", severity="success")
                self.dismiss()
                # Refresh main app if possible
                if hasattr(self.app, "refresh_status"):
                    self.app.refresh_status()
            else:
                self.notify("Failed to save config.", severity="error")


class LLauncherTUI(App):
    """Interactive TUI for llauncher using Textual."""
    TITLE = "🦙 LLauncher - Agent Model Manager"
    SUB_TITLE = "Manage llama-servers for your AI agents"
    CSS_PATH = None  # Could add CSS file later
    BINDINGS = [
        ("q", "quit", "Quit"),
        ("r", "refresh", "Refresh Status"),
        ("c", "configure", "Configure Agents"),
        ("s", "status", "Show Status"),
    ]

    agents: reactive[Dict] = reactive({})

    def compose(self) -> ComposeResult:
        yield Header()
        yield Footer()
        with TabbedContent(initial="dashboard"):
            with TabPane("Dashboard", id="dashboard"):
                yield Static("Loading status...", id="status-placeholder")
                with Horizontal():
                    yield Button("Refresh Status", id="refresh-btn", variant="primary")
                    yield Button("Start All", id="start-all-btn")
                    yield Button("Stop All", id="stop-all-btn")
                    yield Button("Clear Cache", id="clear-btn")

            with TabPane("Actions", id="actions"):
                yield Label("Quick Actions")
                with Grid():
                    yield Button("List Agents", id="list-btn")
                    yield Button("View Logs (brain)", id="logs-brain-btn")
                    yield Button("Setup Directories", id="setup-btn")

            with TabPane("Configure", id="configure-tab"):
                yield Label("Click the Configure button or press 'c' to open the guided form.")
                yield Button("Open Agent Config Form", id="open-config-btn", variant="primary")

    def on_mount(self) -> None:
        self.refresh_status()

    @work(thread=True)
    def refresh_status(self) -> None:
        """Update the dashboard with current status."""
        config = load_config()
        agents = config.get("agents", {})
        status_text = "Agent Status:\n"
        for ag, cfg in agents.items():
            pid_path = get_pid_path(config, ag)
            running = is_running(pid_path)
            port = cfg.get("port", "N/A")
            status = "🟢 RUNNING" if running else "🔴 STOPPED"
            status_text += f"{ag}: {status} (port {port})\n"

        def update_ui() -> None:
            self.agents = agents
            self.query_one("#status-placeholder", Static).update(status_text)
            self.notify("Status refreshed", timeout=1)

        self.call_from_thread(update_ui)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if btn_id == "refresh-btn":
            self.refresh_status()
        elif btn_id == "start-all-btn":
            self.action_start_all()
        elif btn_id == "stop-all-btn":
            self.action_stop_all()
        elif btn_id == "clear-btn":
            clear_cache(all_agents=True)
            self.notify("Cache cleared")
            self.refresh_status()
        elif btn_id == "list-btn":
            list_agents()
            self.notify("See terminal for list (or run in CLI)")
        elif btn_id == "logs-brain-btn":
            self.notify("Opening logs for brain (follow in terminal for now)")
            # Could launch logs in background or use Textual log viewer; simplified
        elif btn_id == "setup-btn":
            setup()
            self.notify("Setup completed")
        elif btn_id == "open-config-btn":
            self.push_screen(ConfigureScreen())

    def action_refresh(self) -> None:
        self.refresh_status()

    def action_configure(self) -> None:
        self.push_screen(ConfigureScreen())

    def action_status(self) -> None:
        self.refresh_status()
        self.notify("Status updated in Dashboard tab.")

    def action_start_all(self) -> None:
        config = load_config()
        for ag in list(self.agents.keys()):
            start_agent(config, ag, verbose=False)
        self.notify("Started all agents (check status)")
        self.refresh_status()

    def action_stop_all(self) -> None:
        config = load_config()
        for ag in list(self.agents.keys())[::-1]:
            stop_agent(config, ag)
        self.notify("Stopped all agents")
        self.refresh_status()


# Update main to launch TUI by default if no subcommand/args provided
if __name__ == "__main__":
    # Create dirs on import if run directly
    try:
        config = load_config()
        for d in ["data_dir", "pid_dir", "log_dir", "cache_dir"]:
            if d in config:
                config[d].mkdir(parents=True, exist_ok=True)
    except:
        pass
    
    if len(sys.argv) > 1:
        # Run CLI if any args provided (e.g. start brain, status, etc.)
        app()
    else:
        # No flags = launch nice interactive TUI menu
        LLauncherTUI().run()
