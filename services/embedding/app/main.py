import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, make_asgi_app
from pydantic import BaseModel

SERVICE = os.getenv("SERVICE_NAME", "embedding")
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH_SIZE = 32
MAX_TEXTS = 256

# ---------- metrics ----------
HTTP_REQS = Counter("ragops_http_requests_total", "HTTP requests",
                    ["service", "route", "status"])
HTTP_DUR = Histogram("ragops_http_request_duration_seconds", "HTTP duration",
                     ["service", "route"])
STAGE_DUR = Histogram("ragops_stage_duration_seconds", "Stage duration",
                      ["service", "stage"])

# ---------- structured logging ----------
def log(level: str, event: str, request_id: str = "", **extra):
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time()*1000)%1000:03d}Z",
        "level": level, "service": SERVICE, "request_id": request_id,
        "event": event, "duration_ms": extra.pop("duration_ms", None),
        "doc_ids": extra.pop("doc_ids", []), "num_results": extra.pop("num_results", None),
        "error": extra.pop("error", None),
    }
    rec.update(extra)
    print(json.dumps(rec), flush=True)

# ---------- model state ----------
state = {"model": None, "ready": False, "error": None}

def load_model():
    try:
        from sentence_transformers import SentenceTransformer
        t0 = time.time()
        m = SentenceTransformer(MODEL_NAME, device="cpu")
        m.encode(["warmup"], normalize_embeddings=True)  # warm up
        state["model"] = m
        state["ready"] = True
        log("INFO", "model_loaded", duration_ms=int((time.time() - t0) * 1000))
    except Exception as e:  # noqa
        state["error"] = str(e)
        log("ERROR", "model_load_failed", error=str(e))

@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=load_model, daemon=True).start()
    yield

app = FastAPI(title="embedding", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())

# ---------- request-id + HTTP metrics middleware ----------
@app.middleware("http")
async def instrument(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    route = request.url.path
    t0 = time.time()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        if route != "/metrics":
            HTTP_REQS.labels(SERVICE, route, str(status)).inc()
            HTTP_DUR.labels(SERVICE, route).observe(time.time() - t0)

# ---------- error format ----------
def err(status: int, code: str, message: str):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})

@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return err(422, "validation_error", str(exc.errors())[:300])

# ---------- schemas ----------
class EmbedRequest(BaseModel):
    texts: list[str]
    kind: Literal["query", "passage"] = "passage"

class EmbedResponse(BaseModel):
    model: str
    dim: int
    embeddings: list[list[float]]

# ---------- endpoints ----------
@app.get("/health")
def health():
    if not state["ready"]:
        return JSONResponse(status_code=503, content={"status": "loading"})
    return {"status": "ok"}

@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest, request: Request):
    rid = request.state.request_id
    if not state["ready"]:
        return err(503, "model_not_ready", "Embedding model is still loading")
    if not req.texts:
        return err(400, "empty_input", "texts must not be empty")
    if len(req.texts) > MAX_TEXTS:
        return err(400, "too_many_texts", f"max {MAX_TEXTS} texts per request")

    texts = [QUERY_PREFIX + t for t in req.texts] if req.kind == "query" else req.texts
    t0 = time.time()
    try:
        vecs = state["model"].encode(
            texts, batch_size=BATCH_SIZE, normalize_embeddings=True, show_progress_bar=False
        )
    except Exception as e:  # noqa
        log("ERROR", "embed_failed", rid, error=str(e))
        return err(500, "embed_failed", "Embedding failed")
    dt = time.time() - t0
    STAGE_DUR.labels(SERVICE, "embed").observe(dt)
    log("INFO", "embed_done", rid, duration_ms=int(dt * 1000), num_results=len(texts), kind=req.kind)
    return {"model": "bge-small-en-v1.5", "dim": 384, "embeddings": vecs.tolist()}