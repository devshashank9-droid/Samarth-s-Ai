"""Launcher for Samarth's AI Sovereign Workbench Frontend & API Server.

Initializes the local FastAPI backend with Uvicorn, launches the sovereign workbench,
and automatically opens the Web UI in the default browser.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Ensure UTF-8 output on Windows consoles to prevent charmap emoji encoding errors
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Ensure working directory is always the project root
ROOT_DIR = Path(__file__).resolve().parent
os.chdir(ROOT_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import uvicorn
from rich.console import Console
from rich.panel import Panel

console = Console()

HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def find_free_port(start_port: int = 8000, max_attempts: int = 10) -> int:
    """Find an open TCP port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return port
            except OSError:
                continue
    return start_port


def open_browser(url: str, delay_seconds: float = 1.2) -> None:
    """Open the web browser after a short delay allowing Uvicorn to bind."""
    time.sleep(delay_seconds)
    try:
        webbrowser.open(url)
    except Exception as e:
        console.print(f"[yellow]Could not automatically launch browser: {e}[/yellow]")


def main() -> None:
    port = find_free_port(DEFAULT_PORT)
    url = f"http://{HOST}:{port}"

    banner_text = (
        "[bold cyan]SAMARTH'S AI WORKBENCH - WEB FRONTEND & API[/bold cyan] [green]v2.0[/green]\n"
        "[bold yellow]Developed by Devill KK 😈😈assisted by Shashank Dev, and co-assisted by team Code Samarth.[/bold yellow]\n\n"
        f"🌐 Web UI URL: [bold underline green]{url}[/bold underline green]\n"
        f"📡 API Documentation: [cyan]{url}/docs[/cyan]\n"
        f"⚡ Operational Mode: [bold]100% Air-Gapped / Local GPU Acceleration[/bold]\n\n"
        "[yellow]Quick Features Available in Frontend:[/yellow]\n"
        "  • Interactive Slash Commands Autocomplete (/tree, /files, /status, /models, etc.)\n"
        "  • Real-Time Visual Project Directory Tree Explorer\n"
        "  • Persistent File Memory Browser\n"
        "  • Drag-and-Drop Local Document RAG Ingestion into ChromaDB\n"
        "  • Interactive File Edit Diff Approvals\n"
        "  • Voice Push-to-Talk & Text-to-Speech\n\n"
        "[dim]Press Ctrl+C to shut down the server.[/dim]"
    )
    console.print(Panel(banner_text, border_style="cyan", expand=False))

    # Launch browser in background thread
    threading.Thread(target=open_browser, args=(url,), daemon=True).start()

    # Start FastAPI / Uvicorn server
    uvicorn.run(
        "backend.server.app:app",
        host=HOST,
        port=port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
