"""Serve one local policy corpus through a single CPU inference worker."""

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from model_answers import CORPUS, ContextLimitError, PolicyQA


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(strict=True, min_length=1, max_length=1000)


class Citation(BaseModel):
    source: str
    quote: str


class Answer(BaseModel):
    status: Literal["answered", "abstained", "rejected", "unverified"]
    answer: str
    citations: list[Citation]
    reason: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.environ.get("POLICY_CORPUS", CORPUS))
    passages = json.loads(path.read_text(encoding="utf-8"))["passages"]
    if not passages:
        raise ValueError("The policy corpus must contain at least one passage")
    yield {"qa": PolicyQA(passages), "slot": Lock()}


app = FastAPI(title="Policy Evidence Copilot", lifespan=lifespan)


@app.get("/health")
async def health(request: Request):
    if not hasattr(request.state, "qa"):
        raise HTTPException(503, "Model unavailable")
    return {"status": "ready"}


@app.post("/v1/answers", response_model=Answer, response_model_exclude_none=True,
          responses={503: {"description": "Model unavailable or busy. Retry later."}})
def answer(payload: Question, request: Request):
    """Ask a question about the corpus loaded at startup."""
    if not hasattr(request.state, "qa"):
        raise HTTPException(503, "Model unavailable")
    if not request.state.slot.acquire(blocking=False):
        raise HTTPException(503, "Inference is busy", headers={"Retry-After": "5"})
    try:
        return request.state.qa.answer(payload.question)
    except ContextLimitError as error:
        raise HTTPException(422, "Question and evidence exceed the model context") from error
    finally:
        request.state.slot.release()
