"""API locale (FastAPI): ispezione input, lavori di analisi asincroni, referto PDF, dati del tracciato. Solo 127.0.0.1 + token."""
from __future__ import annotations

import base64
import json
import queue
import threading
import time
import traceback
import uuid
from datetime import datetime

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import i18n as L
from . import images as I
from . import report as RP
from . import signal as S
from . import tools as T
from .engine import Cancelled

EEG_MIN_P = 0.5          # soglia "è un EEG?" (modello base)
MAX_JOBS = 20            # risultati tenuti in memoria (sessione)


def _err(code: str, it: str, en: str, status: int = 400):
    return JSONResponse({"error": {"code": code, "it": it, "en": en}}, status_code=status)


class Jobs:
    def __init__(self, engine, th, settings):
        self.engine, self.th, self.s = engine, th, settings
        self.jobs: dict[str, dict] = {}
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True, name="gpu-worker").start()

    def submit(self, payload: dict) -> str:
        jid = uuid.uuid4().hex[:12]
        self.jobs[jid] = {"id": jid, "state": "queued", "progress": 0.0, "stage": "queued", "created": time.time(),
                          "cancel": False, "payload": payload, "result": None, "error": None, "meta": None}
        for old in sorted(self.jobs.values(), key=lambda j: j["created"])[:-MAX_JOBS]:
            self.jobs.pop(old["id"], None)
        self.q.put(jid)
        return jid

    def public(self, jid: str) -> dict | None:
        j = self.jobs.get(jid)
        if not j:
            return None
        return {k: j[k] for k in ("id", "state", "progress", "stage", "result", "error", "meta")}

    def _worker(self):
        while True:
            jid = self.q.get()
            j = self.jobs.get(jid)
            if not j or j["cancel"]:
                if j:
                    j["state"] = "cancelled"
                continue
            j["state"] = "running"
            t0 = time.time()

            def prog(f, stage=None):
                j["progress"] = round(float(f), 4)
                if stage:
                    j["stage"] = stage
            try:
                j["result"], j["meta"] = self._run(j["payload"], prog, lambda: j["cancel"])
                j["meta"]["elapsed_s"] = round(time.time() - t0, 1)
                j["progress"], j["stage"], j["state"] = 1.0, "done", "done"
            except Cancelled:
                j["state"], j["error"] = "cancelled", {"code": "cancelled", **L.ERRORS["cancelled"]}
            except I.InputError as e:
                j["state"], j["error"] = "error", {"code": e.code, "it": e.it, "en": e.en}
            except Exception as e:  # mai crash: messaggio umano + dettaglio tecnico
                traceback.print_exc()
                j["state"], j["error"] = "error", {"code": "internal", **L.ERRORS["internal"], "detail": f"{type(e).__name__}: {e}"}
            finally:
                j["payload"] = None  # niente dati utente trattenuti oltre il necessario

    def _run(self, p: dict, prog, cancel):
        lang, tools = p["lang"], p["tools"]
        meta = {"input": {"name": p["name"], "kind": p["kind"]}, "model": dict(self.engine.status),
                "thresholds_version": self.th.version, "app_version": self.s.version,
                "timestamp": datetime.now().isoformat(timespec="seconds"), "reliability": self.th.reliability(), "lang": lang}
        if p["kind"] == "edf":
            res = T.run_edf(self.engine, self.th, p["rec"], tools, lang, prog, cancel, use_signal=p.get("use_signal", True))
            res["rec_ref"] = p["rec_id"]
        else:
            img = p["image"]
            prog(0.0, "eeg_check")
            pe = float(self.engine.is_eeg([img.resize(I.SIZE)])[0])
            meta["eeg_check"] = round(pe, 4)
            if pe < EEG_MIN_P and not p.get("force"):
                raise I.InputError("not_eeg", L.ERRORS["not_eeg"]["it"], L.ERRORS["not_eeg"]["en"])
            res = T.run_image(self.engine, self.th, img, p["seconds"], tools, lang, prog, cancel, alt=p.get("alt"), photo=p.get("photo", False))
            res["quality"] = I.quality(img)
            res["preview"] = base64.b64encode(I.to_png(img, 1600)).decode()
        return res, meta


def create_app(engine, settings, token: str, th=None) -> FastAPI:
    th = th or T.Thresholds(settings.thresholds_path)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    jobs = Jobs(engine, th, settings)
    models = {m["id"]: m for m in settings.models}
    active = {"id": settings.model_id if settings.model_id in models else None}

    def model_pub(m):
        return {k: m.get(k, "") for k in ("id", "label", "status", "milestone", "recipe", "note")}
    recs: dict[str, S.Recording] = {}
    app.state.jobs, app.state.recs = jobs, recs

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = (request.headers.get("host") or "").split(":")[0]
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return _err("host", "Accesso negato.", "Access denied.", 403)
        if request.url.path.startswith("/api/") and request.headers.get("x-token") != token and request.query_params.get("t") != token:
            return _err("token", "Accesso negato.", "Access denied.", 403)
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    web = settings.web_dir

    @app.get("/")
    def index():
        return FileResponse(web / "index.html")

    if (web / "assets").exists():
        app.mount("/assets", StaticFiles(directory=web / "assets"), name="assets")
    for f in ("app.css", "app.js"):
        def _mk(name=f):
            return lambda: FileResponse(web / name)
        app.add_api_route(f"/{f}", _mk(), methods=["GET"])

    @app.get("/api/status")
    def status():
        t = jobs.th
        return {"engine": engine.status, "idle_minutes": int(getattr(engine, "idle_s", 0) // 60), "version": settings.version, "thresholds": t.version,
                "reliability": t.reliability(), "experimental": sorted(T.EXPERIMENTAL), "tools": T.TOOLS,
                "bands": {k: v["band"] for k, v in t.d.items() if isinstance(v, dict) and "band" in v},
                "model": model_pub(models[active["id"]]) if active["id"] else None,
                "signal_detector": S.signal_available()}

    @app.post("/api/idle")
    def set_idle(minutes: int = Form(...)):
        """Minuti di inattività dopo cui il modello lascia la GPU (0 = mai)."""
        if minutes not in (0, 5, 10, 30):
            return _err("idle", "Valore non ammesso.", "Value not allowed.", 400)
        engine.idle_s = minutes * 60
        return {"idle_minutes": minutes}

    @app.get("/api/models")
    def list_models():
        return {"models": [model_pub(m) for m in models.values()], "active": active["id"]}

    @app.post("/api/model")
    def set_model(id: str = Form(...)):
        m = models.get(id)
        if m is None:
            return _err("nomodel", "Modello non trovato.", "Model not found.", 404)
        if any(j["state"] in ("queued", "running") for j in jobs.jobs.values()):
            return _err("busy", L.ERRORS["busy"]["it"], L.ERRORS["busy"]["en"], 409)
        if not engine.status.get("ready"):
            return _err("model", L.ERRORS["model"]["it"], L.ERRORS["model"]["en"], 503)
        engine.switch(m)
        jobs.th = T.Thresholds(m["thresholds_path"])
        active["id"] = id
        return {"active": id, "engine": engine.status}

    async def _read(f: UploadFile) -> bytes:
        data = await f.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise I.InputError("too_large", L.ERRORS["too_large"]["it"], L.ERRORS["too_large"]["en"])
        return data

    @app.post("/api/inspect")
    async def inspect(file: UploadFile = File(...)):
        try:
            data = await _read(file)
            name = file.filename or "file"
            if S.is_signal(name):
                rec = S.load(data, name)
                rid = uuid.uuid4().hex[:12]
                recs.clear(); recs[rid] = rec  # una registrazione per sessione
                return {"kind": "edf", "rec_id": rid, "name": name, "info": rec.info, "duration_s": round(rec.duration_s, 2)}
            pages = I.decode(data, name, settings.max_pdf_pages)
            return {"kind": "pdf" if name.lower().endswith(".pdf") else "image", "name": name, "pages": len(pages),
                    "quality": [I.quality(p) for p in pages], "previews": [base64.b64encode(I.to_png(p, 1600)).decode() for p in pages]}
        except I.InputError as e:
            return _err(e.code, e.it, e.en)

    @app.post("/api/analyze")
    async def analyze(file: UploadFile | None = File(None), rec_id: str = Form(""), tools: str = Form("full"), lang: str = Form("it"),
                      seconds: float = Form(10.0), page: int = Form(0), crop: str = Form(""), force: bool = Form(False), rotate: int = Form(0),
                      use_signal: bool = Form(True)):
        try:
            if not engine.status.get("ready"):
                return _err("model", L.ERRORS["model"]["it"], L.ERRORS["model"]["en"], 503)
            tl = T.normalize_tools(tools)
            lang = "it" if lang == "it" else "en"
            if rec_id:
                rec = recs.get(rec_id)
                if rec is None:
                    return _err("expired", "La registrazione non è più disponibile: ricaricala.", "The recording is no longer available: upload it again.")
                payload = {"kind": "edf", "rec": rec, "rec_id": rec_id, "name": rec.info.get("file", "EDF"), "tools": tl, "lang": lang,
                           "use_signal": use_signal}
            else:
                if file is None:
                    return _err("nofile", "Nessun file caricato.", "No file uploaded.")
                data = await _read(file)
                pages = I.decode(data, file.filename or "image", settings.max_pdf_pages)
                img = I.rotate(pages[max(0, min(page, len(pages) - 1))], rotate)
                box = json.loads(crop) if crop else None
                alt = []
                img = I.crop(img, tuple(box) if box else None)
                if not box:  # foto di schermo/foglio: trova la pagina e correggi la prospettiva (se non la trova, resta com'è)
                    rect = I.rectify(img)
                    if rect is not None and rect.width * rect.height < 0.9 * img.width * img.height:
                        alt = [img]  # anche la foto intera: media delle due viste (più stabile)
                        img = rect
                if I.is_vertical(img) and not force:  # tracce verticali: risultato non affidabile, va raddrizzata
                    raise I.InputError("rotated", L.ERRORS["rotated"]["it"], L.ERRORS["rotated"]["en"])
                if not 1.0 <= seconds <= 60.0:
                    return _err("seconds", "La durata deve essere tra 1 e 60 secondi.", "Duration must be between 1 and 60 seconds.")
                payload = {"kind": "image", "image": img, "name": file.filename or "image", "seconds": float(seconds), "tools": tl,
                           "lang": lang, "force": bool(force), "alt": alt, "photo": bool(alt) or I.is_camera_photo(data)}
            return {"job_id": jobs.submit(payload)}
        except I.InputError as e:
            return _err(e.code, e.it, e.en)

    @app.get("/api/job/{jid}")
    def job(jid: str):
        j = jobs.public(jid)
        return j if j else _err("nojob", "Analisi non trovata.", "Analysis not found.", 404)

    @app.post("/api/job/{jid}/cancel")
    def cancel(jid: str):
        j = jobs.jobs.get(jid)
        if not j:
            return _err("nojob", "Analisi non trovata.", "Analysis not found.", 404)
        j["cancel"] = True
        return {"ok": True}

    @app.get("/api/job/{jid}/report")
    def report_json(jid: str, lang: str = "it"):
        j = jobs.jobs.get(jid)
        if not j or j["state"] != "done":
            return _err("nojob", "Referto non disponibile.", "Report not available.", 404)
        return RP.build(j["result"], j["meta"], lang)

    @app.post("/api/job/{jid}/report.pdf")
    def report_pdf(jid: str, lang: str = Form("it"), text: str = Form("")):
        j = jobs.jobs.get(jid)
        if not j or j["state"] != "done":
            return _err("nojob", "Referto non disponibile.", "Report not available.", 404)
        return Response(RP.pdf(j["result"], j["meta"], lang, edited_text=text or None), media_type="application/pdf")

    @app.get("/api/trace/{rid}")
    def trace(rid: str, start: float = 0.0, dur: float = 10.0):
        rec = recs.get(rid)
        if rec is None:
            return _err("expired", "Registrazione non disponibile.", "Recording not available.", 404)
        dur = min(max(dur, 2.0), 30.0)
        start = min(max(0.0, start), max(0.0, rec.duration_s - dur))
        a, b = int(start * rec.fs), int((start + dur) * rec.fs)
        x = S.lb18(rec.x19[:, a:b], rec.fs, 100.0)
        from render import LB18
        return {"start": start, "dur": dur, "fs": 100.0, "labels": [f"{p}-{q}" for p, q in LB18],
                "data": [[round(float(v), 1) for v in ch] for ch in x], "duration_s": round(rec.duration_s, 2)}

    return app
