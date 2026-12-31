"""Serve one policy corpus and serialize answer requests on the local machine."""

from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
import json
import logging
import os
from pathlib import Path
import re
from threading import Lock
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, UploadFile

from policy_copilot import tracing
from policy_copilot.access import EVERYONE, ROLE
from policy_copilot.luna import Luna, LunaError
from policy_copilot.model_answers import CORPUS, ContextLimitError, PolicyQA, SensitiveEvidenceError
from policy_copilot.indexing import IndexJobs, redis_client
from policy_copilot.personal_data import find_personal_data
from policy_copilot.web_library import (
    MAX_BODY_BYTES, MAX_FILE_BYTES, MAX_FILES, build_library, initial_library, log_failure,
    validate_names,
)

logger = logging.getLogger("policy.api")

WEB = Path(__file__).parent / "web"
MAX_RATED_ANSWERS = 1000
LOCAL_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.I)


def check_key(name, key):
    if len(key) < 16 or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError(f"{name} needs at least 16 ASCII characters without spaces")


def editor_key():
    """Return the key that lets an editor replace the library, or None when nobody may."""
    key = os.environ.get("POLICY_EDITOR_KEY", "")
    if key:
        check_key("POLICY_EDITOR_KEY", key)
    return key or None


def role_keys():
    """Read POLICY_ROLE_KEYS, such as "compliance=KEY,branch-manager=KEY", as {key: role}."""
    keys = {}
    for entry in filter(None, os.environ.get("POLICY_ROLE_KEYS", "").split(",")):
        role, _, key = entry.strip().partition("=")
        if not ROLE.fullmatch(role) or role == EVERYONE:
            raise ValueError("POLICY_ROLE_KEYS needs role=key pairs separated by commas")
        check_key("Every key in POLICY_ROLE_KEYS", key)
        if key in keys or key == editor_key():
            raise ValueError("Every role and the editor need different keys")
        keys[key] = role
    return keys


def caller_role(request):
    """Return the role behind the access key, or None without a key. The question cannot set it."""
    header = request.headers.get("authorization")
    if header is None:
        return None
    scheme, _, given = header.partition(" ")
    if scheme.lower() == "bearer":
        for key, role in request.state.role_keys.items():
            if compare_digest(given.encode(), key.encode()):
                return role
    # A wrong key must not look like an answer from the public rules.
    raise HTTPException(401, "Unknown access key", headers={"WWW-Authenticate": "Bearer"})


def refuse_reader(key, headers):
    """Everyone may read and ask. Return why this request may not change the library, or None."""
    if key is None:
        return "Uploads are turned off"
    scheme, _, given = headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not compare_digest(given.encode(), key.encode()):
        return "Only an editor can change the library. Check the editor key."
    return None


class LocalBoundary:
    """Restrict the local UI to loopback hosts and same-origin browser requests."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get("host", "")
        if scope.get("state", {}).get("luna") and (scope.get("client") or (None,))[0] not in ("127.0.0.1", "::1"):
            await JSONResponse({"detail": "Luna requires a local connection"}, status_code=403)(scope, receive, send)
            return
        test_client = (host == "testserver" and (scope.get("client") or (None,))[0] == "testclient")
        if not LOCAL_HOST.fullmatch(host) and not test_client:
            await JSONResponse({"detail": "Untrusted host"}, status_code=403)(scope, receive, send)
            return
        origin = headers.get("origin")
        fetch_site = headers.get("sec-fetch-site")
        if origin is not None:
            try:
                parsed = urlsplit(origin)
                valid_origin = (parsed.scheme == scope["scheme"] and parsed.netloc.lower() == host.lower()
                                and not parsed.path and not parsed.query and not parsed.fragment)
            except ValueError:
                valid_origin = False
            if not valid_origin:
                await JSONResponse({"detail": "Cross-origin request rejected"}, status_code=403)(scope, receive, send)
                return
        if fetch_site and fetch_site not in {"same-origin", "none"}:
            await JSONResponse({"detail": "Cross-origin request rejected"}, status_code=403)(scope, receive, send)
            return
        if scope["method"] == "POST" and scope["path"] == "/api/library":
            # Refuse readers before reading the body or taking the slot that editors share.
            refusal = refuse_reader(scope.get("state", {}).get("editor_key"), headers)
            if refusal:
                await JSONResponse({"detail": refusal}, status_code=403)(scope, receive, send)
                return
            upload_slot = scope.get("state", {}).get("upload_slot")
            if upload_slot is not None and not upload_slot.acquire(blocking=False):
                await JSONResponse({"detail": "An upload is already being processed"}, status_code=409)(scope, receive, send)
                return
            try:
                await self.bounded_upload(scope, receive, send, headers)
            finally:
                if upload_slot is not None:
                    upload_slot.release()
            return
        await self.app(scope, receive, send)

    async def bounded_upload(self, scope, receive, send, headers):
        # Bound the entire multipart body before the multipart parser allocates storage.
        length = headers.get("content-length")
        if length and (not length.isdecimal() or int(length) > MAX_BODY_BYTES):
            await JSONResponse({"detail": "Upload is too large"}, status_code=413)(scope, receive, send)
            return
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > MAX_BODY_BYTES:
                await JSONResponse({"detail": "Upload is too large"}, status_code=413)(scope, receive, send)
                return
            if not message.get("more_body", False):
                break
        sent = False
        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        await self.app(scope, replay, send)


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(strict=True, min_length=1, max_length=1000)


class WebQuestion(Question):
    revision: str = Field(strict=True, min_length=1, max_length=100)


class Citation(BaseModel):
    source: str
    quote: str


class Answer(BaseModel):
    status: Literal["answered", "abstained", "rejected", "unverified"]
    answer: str
    citations: list[Citation]
    reason: str | None = None


class WebAnswer(BaseModel):
    status: Literal["answered", "abstained", "rejected", "unverified"]
    answer: str
    citations: list[Citation]
    before: list[Citation]
    after: list[Citation]
    answer_id: str | None = None


class Rating(BaseModel):
    # Fixed reasons only: free text would invite personal data.
    model_config = ConfigDict(extra="forbid")
    answer_id: str = Field(strict=True, max_length=100)
    helpful: bool = Field(strict=True)
    reason: Literal["other product", "incomplete", "answer exists", "unclear question"] | None = None

    @model_validator(mode="after")
    def reason_explains_a_problem(self):
        if self.helpful and self.reason:
            raise ValueError("Only an unhelpful answer has a reason")
        return self


class Document(BaseModel):
    name: str
    chunks: int
    skipped_pages: list[int] | None = None


class LibraryDescription(BaseModel):
    documents: list[Document]
    revision: str
    demo: bool
    uploads: bool
    role: str | None = None
    role_access: bool = False
    job_id: str | None = None
    answer_model: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    key, roles = editor_key(), role_keys()
    path = Path(os.environ.get("POLICY_CORPUS", CORPUS))
    passages = json.loads(path.read_text(encoding="utf-8"))["passages"]
    if not passages:
        raise ValueError("The policy corpus must contain at least one passage")
    provider = os.environ.get("POLICY_ANSWER_PROVIDER", "server")
    if provider not in ("server", "luna"):
        raise ValueError("POLICY_ANSWER_PROVIDER must be server or luna")
    luna = provider == "luna"
    qa = PolicyQA(passages, model=Luna()) if luna else PolicyQA(passages)
    # A mutable holder lets requests observe one complete replacement at a time.
    library = {"current": initial_library(qa, passages, path.resolve() == CORPUS.resolve())}
    url = os.environ.get("POLICY_REDIS_URL")
    jobs = IndexJobs(redis_client(url)) if url else None
    try:
        yield {"qa": qa, "slot": Lock(), "library": library, "jobs": jobs, "luna": luna,
               "upload_slot": Lock() if jobs else None, "editor_key": key, "role_keys": roles, "rateable": {}}
    finally:
        if jobs is not None:
            await run_in_threadpool(jobs.close)


app = FastAPI(title="Policy Evidence Copilot", lifespan=lifespan)
app.add_middleware(LocalBoundary)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    # The default reply repeats the input, which can hold personal data.
    return JSONResponse({"detail": "Invalid request"}, status_code=422)


def acquire_slot(request):
    if not hasattr(request.state, "qa"):
        raise HTTPException(503, "Model unavailable")
    if not request.state.slot.acquire(blocking=False):
        raise HTTPException(503, "Inference is busy", headers={"Retry-After": "5"})


def check_question(request, question):
    # A client written for the local model must opt in before sending evidence to OpenAI.
    if getattr(request.state, "luna", False) and request.headers.get("X-Policy-Model") != Luna.name:
        raise HTTPException(400, "To send questions and retrieved text to OpenAI, set X-Policy-Model to gpt-6-luna")
    found = find_personal_data(question)
    if found:
        raise HTTPException(422, f"Your question seems to contain {' and '.join(found)}. "
                                 "Remove personal data and ask about the rule in general.")


@app.get("/health")
async def health(request: Request):
    if not hasattr(request.state, "qa"):
        raise HTTPException(503, "Model unavailable")
    return {"status": "ready", **model_info(request)}


def model_info(request):
    return {"answer_model": Luna.name} if request.state.luna else {}


def checked_answer(qa, question, role, **options):
    try:
        return qa.answer(question, role=role, **options)
    except SensitiveEvidenceError:
        raise HTTPException(422, "Possible personal data in retrieved documents. Use synthetic data.") from None
    except LunaError as error:
        log_failure(logger, "Unable to answer a question", error)
        raise HTTPException(503, "GPT-6 Luna unavailable. Check Codex sign-in and usage limits.") from None
    except ContextLimitError as error:
        raise HTTPException(422, "Question and evidence exceed the model context") from error
    except Exception as error:
        log_failure(logger, "Unable to answer a question", error)
        raise HTTPException(500, "Unable to answer the question") from error


@app.post("/v1/answers", response_model=Answer, response_model_exclude_none=True,
          responses={503: {"description": "Model unavailable or busy. Retry later."}})
def answer(payload: Question, request: Request):
    """Ask a question about the corpus loaded at startup."""
    role = caller_role(request)
    check_question(request, payload.question)
    acquire_slot(request)
    try:
        return checked_answer(request.state.qa, payload.question, role)
    finally:
        request.state.slot.release()


@app.get("/api/library", response_model=LibraryDescription, response_model_exclude_none=True)
def get_library(request: Request):
    role = caller_role(request)
    jobs = request.state.jobs
    library = (jobs.describe(request.state.library, role) if jobs
               else request.state.library["current"].describe(role))
    return {**library, **model_info(request), "uploads": request.state.editor_key is not None,
            "role": role, "role_access": bool(request.state.role_keys)}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, request: Request):
    jobs = request.state.jobs
    result = jobs.get(job_id) if jobs else None
    if result is None:
        raise HTTPException(404, "Job not found")
    return result


@app.post("/api/library", response_model=LibraryDescription, response_model_exclude_none=True,
          responses={202: {"description": "Indexing queued"}, 409: {"description": "Upload already pending"}})
async def replace_library(request: Request):
    # The route decides. The earlier check in LocalBoundary compares paths, and a path can be written in other ways.
    refusal = refuse_reader(request.state.editor_key, request.headers)
    if refusal:
        raise HTTPException(403, refusal)
    jobs = request.state.jobs
    if jobs is None:
        acquire_slot(request)
    try:
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            raise HTTPException(415, "Expected multipart form data")
        async with request.form(max_files=MAX_FILES, max_fields=0) as form:
            files = []
            for field, upload in form.multi_items():
                if field != "files" or not isinstance(upload, UploadFile):
                    raise HTTPException(422, "Use the files field for uploads")
                data = await upload.read(MAX_FILE_BYTES + 1)
                files.append((upload.filename or "", data))
        try:
            validate_names(files)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        if jobs is not None:
            try:
                job = await run_in_threadpool(jobs.submit, files, request.state.library, request.state.qa)
            except Exception as error:
                log_failure(logger, "Unable to queue an upload", error)
                raise HTTPException(503, "Indexing service unavailable") from error
            if job is None:
                raise HTTPException(409, "An upload is already being indexed")
            return JSONResponse({"job_id": job, "status": "queued"}, status_code=202)
        try:
            candidate = await run_in_threadpool(build_library, request.state.qa, files)
        except (ValueError, OSError) as error:
            # Parser errors can contain document text. Keep responses independent of input.
            log_failure(logger, "Unable to read an upload", error)
            raise HTTPException(422, "Unable to read or index the supplied documents") from error
        except Exception as error:
            log_failure(logger, "Unable to index an upload", error)
            raise HTTPException(500, "Unable to index the supplied documents") from error
        request.state.library["current"] = candidate
        return {**candidate.describe(), **model_info(request), "uploads": True, "role_access": bool(request.state.role_keys)}
    finally:
        if jobs is None:
            request.state.slot.release()


@app.post("/api/ask", response_model=WebAnswer, response_model_exclude_none=True)
def web_ask(payload: WebQuestion, request: Request):
    role = caller_role(request)
    check_question(request, payload.question)
    acquire_slot(request)
    try:
        library = request.state.library["current"]
        if payload.revision != library.revision:
            raise HTTPException(409, "Library changed. Refresh and try again.")
        result = checked_answer(library.qa, payload.question, role, include_evidence=True)
        # A worker can publish a replacement while inference is running.
        # Serialize the final revision check and registration with publication.
        jobs = getattr(request.state, "jobs", None)
        with jobs.lock if jobs else nullcontext():
            if request.state.library["current"].revision != payload.revision:
                raise HTTPException(409, "Library changed. Refresh and try again.")
            if "answer_id" in result:
                # The slot is held, so one request at a time changes this.
                rateable = request.state.rateable
                rateable[result["answer_id"]] = datetime.now(timezone.utc)
                if len(rateable) > MAX_RATED_ANSWERS:
                    del rateable[next(iter(rateable))]
            return result
    finally:
        request.state.slot.release()


@app.post("/api/ratings", status_code=204)
def rate(payload: Rating, request: Request):
    """Store the reader's rating on the Langfuse trace of an answer this server gave."""
    rateable, key = request.state.rateable, payload.answer_id
    answered = rateable.get(key)
    if answered is None:
        raise HTTPException(404, "This answer can no longer be rated")
    try:
        tracing.rate(key, payload.helpful, payload.reason, answered)
        if key in rateable:
            # A later rating must be newer, but keep the date of the answer.
            later = answered + timedelta(milliseconds=1)
            rateable[key] = later if later.date() == answered.date() else answered
    except Exception as error:
        log_failure(logger, "Unable to save a rating", error)
        raise HTTPException(503, "Unable to save the rating") from error


@app.get("/", include_in_schema=False)
def home():
    if not (WEB / "index.html").is_file():
        raise HTTPException(404, "Web interface unavailable")
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB, check_dir=False), name="static")
