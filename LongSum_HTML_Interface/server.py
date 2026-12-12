from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import json, os, subprocess, sys, urllib.parse, uuid

APP_DIR = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
JOBS = {}

def discover_project():
    configured = os.environ.get("LONGSUM_PROJECT_DIR")
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates += [
        APP_DIR.parent / "03_CODE",
        APP_DIR.parent / "PROJECT_07_Long_Document_Summarization" / "03_CODE",
        APP_DIR.parent.parent / "PROJECT_07_Long_Document_Summarization" / "03_CODE",
        APP_DIR / "03_CODE",
    ]
    for p in candidates:
        if (p / "src" / "longsum").is_dir():
            return p.resolve()
    return APP_DIR

def send_json(handler, status, data):
    raw = json.dumps(data).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Access-Control-Allow-Origin", "http://127.0.0.1:8765")
    handler.end_headers()
    handler.wfile.write(raw)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            page = (APP_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if parsed.path == "/api/config":
            project = discover_project()
            send_json(self, 200, {"project": str(project), "valid": (project / "src" / "longsum").is_dir()})
            return
        if parsed.path == "/api/result":
            q = urllib.parse.parse_qs(parsed.query)
            job = JOBS.get(q.get("id", [""])[0])
            send_json(self, 200, job or {"error": "Result not found"})
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/upload":
            length = int(self.headers.get("Content-Length", "0"))
            filename = self.headers.get("X-Filename", "document.txt")
            safe = Path(urllib.parse.unquote(filename)).name
            ext = Path(safe).suffix.lower()
            if ext not in {".txt", ".md", ".pdf", ".docx"}:
                send_json(self, 400, {"error": "Supported formats: TXT, MD, PDF, DOCX."})
                return
            data = self.rfile.read(length)
            upload_dir = APP_DIR / "uploads"
            upload_dir.mkdir(exist_ok=True)
            dest = upload_dir / f"{uuid.uuid4().hex[:8]}_{safe}"
            dest.write_bytes(data)
            send_json(self, 200, {"path": str(dest), "name": safe, "size": len(data)})
            return
        if self.path == "/api/run":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                project = Path(payload["project"]).expanduser().resolve()
                document = Path(payload["document"]).expanduser().resolve()
                operation = payload.get("operation", "summarize")
                if operation not in {"inspect", "summarize"}:
                    raise ValueError("Unknown operation.")
                if not (project / "src" / "longsum").is_dir():
                    raise ValueError("Project folder must contain src/longsum.")
                if not document.is_file() or document.suffix.lower() not in {".txt", ".md", ".pdf", ".docx"}:
                    raise ValueError("Choose a valid TXT, MD, PDF, or DOCX document.")
                chunk = int(payload.get("chunk_size", 2000))
                overlap = int(payload.get("overlap", 200))
                max_words = int(payload.get("max_words", 300))
                context = int(payload.get("context_window", 8192))
                model = str(payload.get("model", "llama3")).strip() or "llama3"
                if chunk < 1 or overlap < 0 or overlap >= chunk or max_words < 1 or context < 1:
                    raise ValueError("Check your numeric settings. Overlap must be smaller than chunk size.")
                output = Path(payload.get("output", "")).expanduser().resolve() if operation == "summarize" else None
                if operation == "summarize" and not str(payload.get("output", "")).strip():
                    raise ValueError("Choose an output file path.")
                python_exe = project / ".venv" / "Scripts" / "python.exe"
                if not python_exe.is_file():
                    python_exe = Path(sys.executable)
                cmd = [str(python_exe), "-m", "longsum.cli", operation,
                       "--input", str(document), "--chunk-size", str(chunk), "--overlap", str(overlap)]
                if operation == "summarize":
                    output.parent.mkdir(parents=True, exist_ok=True)
                    cmd += ["--out", str(output), "--model", model,
                            "--max-words", str(max_words), "--context-window", str(context)]
                env = os.environ.copy()
                env["PYTHONPATH"] = str(project / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
                completed = subprocess.run(cmd, cwd=str(project), env=env, capture_output=True,
                                           text=True, encoding="utf-8", errors="replace")
                if completed.returncode != 0:
                    detail = (completed.stderr or completed.stdout).strip()
                    raise RuntimeError(detail or "The command failed without details.")
                result = completed.stdout.strip()
                if operation == "summarize" and output.exists():
                    result = output.read_text(encoding="utf-8")
                job_id = uuid.uuid4().hex
                JOBS[job_id] = {"id": job_id, "operation": operation, "result": result,
                                "output": str(output) if output else "", "stdout": completed.stdout.strip()}
                send_json(self, 200, JOBS[job_id])
            except Exception as e:
                send_json(self, 400, {"error": str(e)})
            return
        send_json(self, 404, {"error": "Not found"})

if __name__ == "__main__":
    print(f"LongSum is ready at http://{HOST}:{PORT}")
    print("Keep this window open while using the interface.")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
