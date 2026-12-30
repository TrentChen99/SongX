import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
import urllib.request
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, abort, request, send_from_directory
from waitress import create_server

root = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
LIMIT = 300 * 1024**2
app.config["MAX_CONTENT_LENGTH"] = LIMIT
library = Path(os.environ.get("SONGX_LIBRARY", root / "Tracks")).resolve()
library.mkdir(exist_ok=True)
port = 48729
url = f"http://127.0.0.1:{port}"
guard = threading.RLock()
state = {"busy": False}
cancel = threading.Event()
worker = None


def update(**kw):
    with guard:
        state.update(kw)


def process(tmp, title, mode):
    global worker
    error = None
    try:
        with tmp as d:
            path = Path(d)
            for attempt in range(2):
                env = os.environ.copy()
                if attempt:
                    env["STEM_CPU"] = "1"
                    update(message="Retrying on CPU", percent=1)
                with guard:
                    if cancel.is_set():
                        return
                    worker = subprocess.Popen(
                        [sys.executable, str(root / "engine.py"), d, mode],
                        stdout=subprocess.PIPE,
                        encoding="utf8",
                        env=env,
                    )
                with worker as proc:
                    for line in proc.stdout:
                        if line.startswith("["):
                            n, message = json.loads(line)
                            if n < 0:
                                error = message
                            else:
                                update(message=message, percent=n)
                    result = proc.wait()
                with guard:
                    worker = None
                if cancel.is_set():
                    return
                if result != 42:
                    break
            if result:
                raise RuntimeError("Audio worker failed")
            meta = json.loads((path / "result.json").read_text())
            (path / "result.json").unlink()
            (path / "input").unlink()
            song = "Mix-" + uuid.uuid4().hex[:12]
            meta.update(id=song, title=title)
            (path / "song.json").write_text(json.dumps(meta))
            with guard:
                if cancel.is_set():
                    return
                path.rename(library / song)
                update(result=song, message="Ready", percent=100)
    except Exception:
        if not cancel.is_set():
            traceback.print_exc()
            update(
                error=error
                or "Separation failed. Check disk space and try a shorter WAV."
            )
    finally:
        with guard:
            worker = None
            if cancel.is_set():
                update(message="Canceled", percent=0)
            update(busy=False)


@app.before_request
def local():
    if request.host != f"127.0.0.1:{port}":
        abort(403)
    if request.method == "POST" and request.headers.get("Origin") != url:
        abort(403)


@app.after_request
def headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
    )
    if request.endpoint != "audio":
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/")
def index():
    return send_from_directory(root, "index.html")


@app.get("/desk.js")
def script():
    return send_from_directory(root, "desk.js")


@app.get("/songs")
def songs():
    out = []
    for p in library.glob("*/song.json"):
        try:
            m = json.loads(p.read_text())
            if (
                m["id"] != p.parent.name
                or not m["tracks"]
                or not isinstance(m["title"], str)
            ):
                continue
            if not all(
                re.fullmatch("[a-z]+", n) and (p.parent / (n + ".wav")).is_file()
                for n in m["tracks"]
            ):
                continue
            m["saved"] = p.stat().st_mtime
            out.append(m)
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return sorted(out, key=lambda s: s["saved"], reverse=True)


@app.get("/audio/<song>/<name>")
def audio(song, name):
    if not re.fullmatch("[a-z]+[.]wav", name):
        abort(404)
    return send_from_directory(library, song + "/" + name, conditional=True)


@app.get("/status")
def status():
    with guard:
        return dict(state, app="SongX 2")


@app.post("/cancel")
def stop():
    with guard:
        if (
            not state["busy"]
            or request.args.get("id") != state["id"]
            or state.get("result")
        ):
            abort(409)
        cancel.set()
        if worker and worker.poll() is None:
            worker.terminate()
        return {}


@app.post("/split")
def split():
    mode = request.args.get("mode", "guitar")
    if mode not in ("guitar", "4", "6"):
        abort(400)
    if not request.content_length:
        abort(400)
    if request.content_length > LIMIT:
        abort(413)
    title = request.args.get("title", "Song").strip()[:120] or "Untitled"
    with guard:
        if state["busy"]:
            abort(409)
        if shutil.disk_usage(root).free < 2300 * 1024**2:
            return {"error": "Free at least 2.3 GB before separating."}, 507
        cancel.clear()
        state.clear()
        state.update(
            busy=True,
            id=uuid.uuid4().hex,
            title=title,
            message="Reading file",
            percent=1,
        )
    try:
        tmp = tempfile.TemporaryDirectory(dir=root, prefix=".job-")
        with open(Path(tmp.name) / "input", "wb") as f:
            shutil.copyfileobj(request.stream, f)
        threading.Thread(target=process, args=(tmp, title, mode), daemon=False).start()
    except Exception:
        update(busy=False, error="Could not save input. Check free space.")
        raise
    return status(), 202


if __name__ == "__main__":
    import socket

    quiet = "--quiet" in sys.argv
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass
    except OSError:
        server = create_server(
            app,
            host="127.0.0.1",
            port=port,
            threads=8,
            max_request_body_size=LIMIT + 1024,
        )
        print("SongX ready at", url, flush=True)
        if not quiet:
            webbrowser.open(url)
        server.run()
    else:
        local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with local_opener.open(url + "/status", timeout=4) as r:
            if json.load(r).get("app") != "SongX 2":
                raise RuntimeError("Local port already in use.")
        print("Reusing SongX at", url)
        if not quiet:
            webbrowser.open(url)
