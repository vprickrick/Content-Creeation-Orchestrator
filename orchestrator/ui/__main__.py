"""Launch the local orchestrator UI with ``python -m orchestrator.ui``."""

from __future__ import annotations

import socket
import threading
import webbrowser
from typing import Optional

from waitress import serve

from .app import create_app


HOST = "127.0.0.1"
DEFAULT_PORT = 8765


def find_available_port(host: str = HOST, preferred: int = DEFAULT_PORT) -> int:
    """Choose the preferred localhost port or the next available one."""
    for port in range(preferred, preferred + 25):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError("No available local port found for the Orchestrator UI.")


def run(*, port: Optional[int] = None, open_browser: bool = True) -> None:
    selected_port = port if port is not None else find_available_port()
    url = f"http://{HOST}:{selected_port}"
    app = create_app()

    print("Orchestrator UI running at:", flush=True)
    print(url, flush=True)

    if open_browser:
        opener = threading.Timer(0.7, webbrowser.open, args=(url,))
        opener.daemon = True
        opener.start()

    serve(app, host=HOST, port=selected_port, threads=4)


if __name__ == "__main__":
    run()
