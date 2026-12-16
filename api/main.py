"""FastAPI backend and dashboard for the misinformation detection system.

Run from the project root:
    uvicorn api.main:app                 (add --reload while editing; models then reload on every change)
then open http://127.0.0.1:8000  (API docs: /docs).

The pipeline (config.SYSTEM_VERSION, currently "final") is built once at startup and its models are loaded
before the first request, so each check only pays for evidence retrieval and inference. Set FYP_PRELOAD=0 to skip
the preload (faster start; the first check then loads the models), FYP_REQUEST_LOG to log to another file, and
FYP_SYSTEM_VERSION to run another system version ("v1", "v2" the fallback, "v3" the previous final system).

Endpoints:
    GET  /          the dashboard (api/static/)
    POST /verify    {"article": "..."} -> verdict, score breakdown, claims, evidence, explanation
    GET  /system    the running system's settings (version, fusion weights, thresholds, limits)
    GET  /health    liveness and whether the models are loaded
    GET  /stats     request-log analytics (api/storage.py)
"""
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import SystemInfo, VerifyRequest, VerifyResponse
from api.storage import RequestLog
from src.config import ROOT, SUPPORTED_LANGUAGES
from src.pipeline import MisinformationPipeline, count_words

log = logging.getLogger("api")
STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_DB = Path(os.environ.get("FYP_REQUEST_LOG", ROOT / "logs" / "requests.sqlite3"))   # env: another log file


def warm_up(pipe: MisinformationPipeline) -> None:
    """Load every model now rather than inside the first request."""
    for lang in pipe.classifier.available_languages():
        pipe.classifier._model(lang)
    pipe.matcher.encode(["warm-up"])
    pipe.verifier.verify("warm-up", ["warm-up"])
    translator = getattr(pipe.retriever, "translator", None) if getattr(pipe.retriever, "cross_lingual", False) else None
    if translator is not None and getattr(translator, "_model", None) is None and hasattr(translator, "_load"):
        translator._load()


def create_app(pipeline: MisinformationPipeline | None = None, db_path: Path | str = DEFAULT_DB,
               preload: bool | None = None) -> FastAPI:
    """pipeline / db_path are injectable so tests can use a stub pipeline and a temporary database."""
    preload = os.environ.get("FYP_PRELOAD", "1") != "0" if preload is None else preload
    state = {"ready": False}
    lock = threading.Lock()          # one check at a time: the models are shared and CPU-bound

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or MisinformationPipeline(**({"version": os.environ["FYP_SYSTEM_VERSION"]}
                                                                   if os.environ.get("FYP_SYSTEM_VERSION") else {}))
        app.state.requests = RequestLog(db_path)
        if preload:
            log.info("loading models for system version %s ...", app.state.pipeline.version)
            warm_up(app.state.pipeline)
        state["ready"] = preload
        yield

    app = FastAPI(title="Multilingual Misinformation Detection", version="1.0", lifespan=lifespan,
                  description="Hybrid English/Malay news verification: content classifier + evidence retrieval, "
                              "semantic matching, NLI and source credibility, combined by weighted fusion.")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "system_version": app.state.pipeline.version, "models_ready": state["ready"]}

    @app.get("/system", response_model=SystemInfo)
    def system():
        p = app.state.pipeline
        f = p.fusion_params
        return SystemInfo(system_version=p.version, w1=f["w1"], w2=f["w2"], true_threshold=f["true_threshold"],
                          false_threshold=f["false_threshold"], no_evidence_margin=f["no_evidence_margin"],
                          min_words=p.min_words, max_words=p.max_words, claims_per_article=p.claims_per_article,
                          languages=list(SUPPORTED_LANGUAGES),
                          fact_check_api=bool(os.environ.get("GOOGLE_FACTCHECK_API_KEY")), models_ready=state["ready"])

    @app.post("/verify", response_model=VerifyResponse)
    def verify(req: VerifyRequest):
        # a plain (non-async) endpoint: FastAPI runs it in a worker thread, so the server stays responsive
        p, requests = app.state.pipeline, app.state.requests
        n_words = count_words(req.article)
        try:
            with lock:
                result = p.verify(req.article).to_dict()
        except ValueError as e:                       # input rejected by the pipeline (length, empty)
            requests.log_failure("rejected", str(e), req.article, p.version, n_words)
            raise HTTPException(status_code=400, detail=str(e)[:1].upper() + str(e)[1:] + ".")
        except Exception as e:                        # a component failed; logged, reported without internals
            log.exception("verification failed")
            requests.log_failure("error", f"{type(e).__name__}: {e}", req.article, p.version, n_words)
            raise HTTPException(status_code=500, detail="The check failed inside the system. Please try again.")
        state["ready"] = True
        request_id = requests.log_result(result, p.version, n_words)
        result.pop("article", None)                   # the client already has it
        return {"request_id": request_id, "system_version": p.version, **result}

    @app.get("/stats")
    def stats(days: int = 14):
        return app.state.requests.stats(days=max(1, min(days, 90)))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
