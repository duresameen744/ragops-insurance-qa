import random
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_client import make_asgi_app

app = FastAPI(title="embedding (stub)")
app.mount("/metrics", make_asgi_app())


class EmbedRequest(BaseModel):
    texts: list[str]
    kind: Literal["query", "passage"] = "passage"


class EmbedResponse(BaseModel):
    model: str
    dim: int
    embeddings: list[list[float]]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    vecs = [[random.uniform(-1, 1) for _ in range(384)] for _ in req.texts]
    return {"model": "bge-small-en-v1.5", "dim": 384, "embeddings": vecs}