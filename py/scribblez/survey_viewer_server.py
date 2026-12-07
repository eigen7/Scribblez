"""Serving a precomputed viewer's data: the sim-survey viewer's (web
?tool=survey, py/scripts/sim_survey_viewer.py) and the prefilter viewer's
(?tool=prefilter, py/scripts/deep_bot/prefilter_viewer.py). The data is
answered at /api/<tool> on a loopback API server, and the Vite dev server
that the browser loads proxies /api to it."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from scribblez.dashboard.react_server import WEB_DIR, reclaim_port
from scribblez.service_urls import service_url

DEFAULT_API_PORT = 8091
DEFAULT_DEV_PORT = 5181


def data_handler(route: str, payload: bytes) -> type[BaseHTTPRequestHandler]:
    """A request handler answering GET `route` with `payload`."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == route:
                self._send(payload)
            else:
                self.send_error(404)

        def _send(self, body: bytes):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass  # one line per request is noise under the viewer's banner

    return Handler


def serve(
    data: dict,
    api_port: int,
    dev_port: int,
    banner: str,
    tool: str = "survey",
    default_dev_port: int = DEFAULT_DEV_PORT,
) -> int:
    """Serve `data` to the web viewer `tool` (its devenv.toml service name and
    ?tool= value, whose default port is `default_dev_port`) until the dev
    server exits or Ctrl-C, printing `banner` beside the viewer's URL."""
    reclaim_port(api_port)
    reclaim_port(dev_port)
    # Loopback only: the browser reaches it through Vite's /api proxy.
    handler = data_handler(f"/api/{tool}", json.dumps(data).encode())
    server = ThreadingHTTPServer(("127.0.0.1", api_port), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    env = {
        **os.environ,
        "VITE_TOOL": tool,
        "VITE_DEV_PORT": str(dev_port),
        "VITE_API_PORT": str(api_port),
    }
    vite = subprocess.Popen(
        ["npm", "run", "dev"],
        cwd=WEB_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = service_url(tool, dev_port, default_dev_port)
    print(f"\n{banner} Viewer: {url}\n", file=sys.stderr)
    try:
        vite.wait()
    except KeyboardInterrupt:
        pass
    finally:
        vite.terminate()
    return 0
