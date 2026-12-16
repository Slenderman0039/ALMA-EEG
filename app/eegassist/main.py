"""Avvio di ALMA-EEG: server locale (127.0.0.1, porta libera, token) + finestra desktop (pywebview/WebView2).

Uso:  python -m eegassist.main            (modello reale)
      python -m eegassist.main --demo     (dati finti, senza GPU)
      python -m eegassist.main --browser  (apre nel browser invece della finestra, per debug)
"""
from __future__ import annotations

import argparse
import atexit
import secrets
import shutil
import socket
import tempfile
import threading
import time
import webbrowser


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class JsApi:
    """Funzioni Python chiamabili dalla pagina (window.pywebview.api.*)."""

    def __init__(self, app, settings):
        self._app, self._s, self._window = app, settings, None  # privati: pywebview non li espone alla pagina

    def save_pdf(self, job_id: str, lang: str, text: str = "") -> bool:
        import webview
        from . import report as RP
        j = self._app.state.jobs.jobs.get(job_id)
        if not j or j["state"] != "done":
            return False
        name = f"referto-eeg-{time.strftime('%Y%m%d-%H%M')}.pdf"
        path = self._window.create_file_dialog(webview.FileDialog.SAVE, save_filename=name, file_types=("PDF (*.pdf)",))
        if not path:
            return False
        path = path if isinstance(path, str) else path[0]
        with open(path, "wb") as f:
            f.write(RP.pdf(j["result"], j["meta"], lang, edited_text=text or None))
        return True


def main():
    import os
    import sys
    if sys.stdout is None or sys.stderr is None:  # avvio senza console (pythonw): niente uscita su cui scrivere
        sys.stdout = sys.stderr = open(os.devnull, "w")
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--browser", action="store_true")
    ap.add_argument("--serve", action="store_true", help="solo server, stampa l'URL (test automatici)")
    ap.add_argument("--port", type=int, default=0)
    a = ap.parse_args()

    from . import config
    settings = config.load()
    tmp = tempfile.mkdtemp(prefix="eegassist-")
    tempfile.tempdir = tmp  # i file temporanei della sessione finiscono qui
    atexit.register(shutil.rmtree, tmp, True)

    if a.demo:
        from .demo import DemoEngine
        engine = DemoEngine()
    else:
        from .engine import Engine
        engine = Engine(settings)
    threading.Thread(target=lambda: _safe_load(engine), daemon=True, name="model-loader").start()

    import uvicorn
    from .api import create_app
    token = secrets.token_urlsafe(32)
    app = create_app(engine, settings, token)
    port = a.port or free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False))
    threading.Thread(target=server.run, daemon=True, name="api").start()
    while not server.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{port}/?t={token}"

    if a.browser or a.serve:
        if a.serve:
            print("URL", url, flush=True)
        else:
            webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        return
    import webview
    if sys.platform == "win32":  # icona ALMA-EEG nella barra delle applicazioni (non quella di Python)
        import ctypes
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Alma.EEG.1")
        except Exception:  # noqa: BLE001
            pass
    js = JsApi(app, settings)
    win = webview.create_window("ALMA-EEG", url, js_api=js, width=1440, height=920, min_size=(1100, 720),
                                background_color="#0B1218", text_select=True, zoomable=True)
    js._window = win
    icon = str(settings.web_dir / "assets" / "alma-eeg.ico")
    webview.start(gui="edgechromium", private_mode=True, icon=icon)
    server.should_exit = True


def _safe_load(engine):
    try:
        engine.load()
        if hasattr(engine, "warm"):
            engine.warm()
        if hasattr(engine, "start_idle_watch"):
            engine.start_idle_watch()
    except Exception:
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
