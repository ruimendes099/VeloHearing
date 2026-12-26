"""Minimal web front end for testing the pipeline: upload, status, report download, delete.

    VH_PASSWORD=... python -m velohearing.webapp

Listens on 127.0.0.1 only; publish it through an HTTPS tunnel or reverse proxy.
Jobs run one at a time. Status lives in data/<case>/job.json and unfinished jobs resume.
"""
import html
import json
import os
import queue
import secrets
import shutil
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .analyze import analyze_case
from .config import DEFAULT_CONFIG, Config, load_config
from .ingest import CASE_ID_RE, case_dir, ingest

PAGE = """<!doctype html><html lang="pt"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>VeloHearing</title>
<style>body{{font:16px system-ui;max-width:40em;margin:auto;padding:1em}}
li{{margin:.8em 0}}form.i{{display:inline}}small{{color:#666}}</style>
<h1>VeloHearing — testes</h1>
<form method="post" action="/upload" enctype="multipart/form-data">
<p><input type="file" name="audio" accept="audio/*,video/mp4" required>
<p><label><input type="checkbox" name="review" value="1"> Revisão de texto
(envia o texto, não o áudio, para a API da Anthropic)</label>
<p><button>Transcrever</button></form>
<p><small>Versão de teste: usar apenas gravações não confidenciais.</small>
<ul>{items}</ul></html>"""


def create_app(cfg: Config, password: str, analyze=analyze_case) -> FastAPI:
    jobs: queue.Queue[str] = queue.Queue()

    def job_file(case_id: str) -> Path:
        return case_dir(cfg, case_id) / "job.json"

    def save(job: dict) -> None:
        path = job_file(job["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job))
        tmp.replace(path)

    def all_jobs() -> list[dict]:
        found = [json.loads(p.read_text()) for p in cfg.data_dir.glob("*/job.json")]
        return sorted(found, key=lambda j: j["created"], reverse=True)

    def get_job(case_id: str) -> dict:
        if not CASE_ID_RE.match(case_id) or not job_file(case_id).exists():
            raise HTTPException(404)
        return json.loads(job_file(case_id).read_text())

    def worker() -> None:
        while True:
            job = get_job(jobs.get())
            job["status"] = "a processar"
            save(job)
            try:
                ingest(case_dir(cfg, job["id"]) / "source" / job["name"], job["id"], cfg)
                [report] = analyze(job["id"], cfg, review=job["review"])
                job["status"], job["report"] = "concluído", str(report)
            except Exception as e:  # one bad file must not stop the queue
                job["status"] = f"erro: {e}"
            save(job)

    @asynccontextmanager
    async def lifespan(_):
        for job in reversed(all_jobs()):
            if job["status"] in ("em fila", "a processar"):
                jobs.put(job["id"])
        threading.Thread(target=worker, daemon=True).start()
        yield

    def auth(c: HTTPBasicCredentials = Depends(HTTPBasic())) -> None:
        if not secrets.compare_digest(c.password.encode(), password.encode()):
            raise HTTPException(401, headers={"WWW-Authenticate": "Basic"})

    app = FastAPI(lifespan=lifespan, dependencies=[Depends(auth)],
                  docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index():
        items, busy = [], False
        for j in all_jobs():
            done = j["status"] == "concluído"
            pending = j["status"] in ("em fila", "a processar")
            busy |= pending
            links = (f' · <a href="/transcript/{j["id"]}">transcrição</a>'
                     f' · <a href="/report/{j["id"]}">relatório</a>') if done else ""
            if not pending:
                links += (f' · <form class="i" method="post" action="/delete/{j["id"]}">'
                          '<button>apagar</button></form>')
            items.append(f'<li>{html.escape(j["name"])}<br><small>{j["created"]} · '
                         f'{html.escape(j["status"])}</small>{links}</li>')
        # refresh only while something is running, so a chosen file is not lost when idle
        refresh = '<meta http-equiv="refresh" content="20">' if busy else ""
        return PAGE.format(items="".join(items), refresh=refresh)

    @app.post("/upload")
    def upload(audio: UploadFile = File(...), review: bool = Form(False)):
        case_id = "t-" + secrets.token_hex(6)
        name = Path(audio.filename or "audio").name
        src = case_dir(cfg, case_id) / "source"
        src.mkdir(parents=True)
        with open(src / name, "wb") as f:
            shutil.copyfileobj(audio.file, f)
        save({"id": case_id, "name": name, "review": review, "status": "em fila",
              "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")})
        jobs.put(case_id)
        return RedirectResponse("/", status_code=303)

    @app.get("/transcript/{case_id}")
    def transcript(case_id: str):
        job = get_job(case_id)
        if "report" not in job:
            raise HTTPException(404)
        path = Path(job["report"].removesuffix(".relatorio.md") + ".analysis.json")
        lines = json.loads(path.read_text())["transcript"]
        # plain text, so it opens in the browser and nothing in it is run as markup
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.get("/report/{case_id}")
    def report(case_id: str):
        job = get_job(case_id)
        if "report" not in job:
            raise HTTPException(404)
        return FileResponse(job["report"], media_type="text/markdown; charset=utf-8",
                            filename=f"{Path(job['name']).stem}.relatorio.md")

    @app.post("/delete/{case_id}")
    def delete(case_id: str):
        if get_job(case_id)["status"] in ("em fila", "a processar"):
            raise HTTPException(409)
        shutil.rmtree(case_dir(cfg, case_id))
        shutil.rmtree(cfg.outputs_dir / case_id, ignore_errors=True)
        return RedirectResponse("/", status_code=303)

    return app


def main() -> None:
    import uvicorn

    password = os.environ.get("VH_PASSWORD", "")
    if len(password) < 12:
        raise SystemExit("set VH_PASSWORD (12+ characters)")
    uvicorn.run(create_app(load_config(DEFAULT_CONFIG), password), host="127.0.0.1",
                port=int(os.environ.get("VH_PORT", "8000")))


if __name__ == "__main__":
    main()
