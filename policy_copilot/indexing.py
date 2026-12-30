"""Redis-backed document indexing for the local demo. Run with python -m policy_copilot.indexing."""

import base64
import json
import logging
import multiprocessing
import os
import re
from threading import Event, Lock, Thread
import time
from urllib.parse import quote
from uuid import uuid4

from policy_copilot.dense_retrieval import MiniLMEncoder, unit_vectors
from policy_copilot.ingest import MAX_CHARS
from policy_copilot.web_library import (
    MAX_BODY_BYTES, MAX_PASSAGES, log_failure, make_library, parse_uploads, persist_library,
    validate_names,
)

logger = logging.getLogger("policy.indexing")

PREFIX = "policy:index:v1:"
QUEUE = PREFIX + "queue"
MAX_PAYLOAD = MAX_BODY_BYTES * 4 // 3 + 64 * 1024
MAX_RESULT = 32 * 1024 * 1024
FAILURE = "Unable to read or index the supplied documents."
TIMEOUT = "Indexing timed out. Please try again."


def timeout_seconds():
    return max(1, min(1800, int(os.environ.get("POLICY_INDEX_TIMEOUT_SECONDS", "600"))))


def redis_client(url):
    from redis import Redis
    return Redis.from_url(url, socket_connect_timeout=3, socket_timeout=4, decode_responses=False)


def key(job, kind):
    return PREFIX + job + ":" + kind


def pack_files(files):
    return json.dumps([[name, base64.b64encode(data).decode("ascii")] for name, data in files],
                      ensure_ascii=True).encode("ascii")


def unpack_files(payload):
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("Invalid payload")
    rows = json.loads(payload)
    if not isinstance(rows, list) or len(rows) > 10:
        raise ValueError("Invalid payload")
    files = [(name, base64.b64decode(data, validate=True)) for name, data in rows]
    validate_names(files)
    return files


def index_files(files, encoder):
    passages = parse_uploads(files)
    vectors = encoder.encode([row["text"] for row in passages])
    # Validate before sending results to the API.
    unit_vectors(vectors, len(passages), encoder.dimensions)
    return {"passages": passages, "vectors": vectors,
            "model": {**encoder.identity, "dimensions": encoder.dimensions}}


def validate_result(raw, names, encoder):
    if len(raw) > MAX_RESULT:
        raise ValueError("Invalid result")
    data = json.loads(raw)
    if data.get("model") != {**encoder.identity, "dimensions": encoder.dimensions}:
        raise ValueError("Unexpected model")
    passages, vectors = data["passages"], data["vectors"]
    if not isinstance(passages, list) or not 1 <= len(passages) <= MAX_PASSAGES:
        raise ValueError("Invalid passages")
    expected = {quote(name) for name in names}
    seen, files = set(), set()
    for row in passages:
        source, text = row["id"], row["text"]
        if not isinstance(source, str) or not isinstance(text, str):
            raise ValueError("Invalid passage")
        name, sep, location = source.partition("#")
        if (name not in expected or not sep
                or not re.fullmatch(r"(?:P[1-9][0-9]*-)?L[1-9][0-9]*-C[0-9]+", location)
                or source in seen or not text.strip() or len(text) > MAX_CHARS or "\x00" in text):
            raise ValueError("Invalid passage")
        seen.add(source)
        files.add(name)
    if files != expected:
        raise ValueError("Incomplete document set")
    unit_vectors(vectors, len(passages), encoder.dimensions)
    return passages, vectors


# A lease prevents late workers from recreating expired or cancelled jobs.
WRITE = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
redis.call('SET', KEYS[2], ARGV[1], 'EX', ARGV[3])
if ARGV[2] ~= '' then redis.call('SET', KEYS[3], ARGV[2], 'EX', ARGV[3]) end
return 1
"""


def worker_write(client, job, status, result=b"", ttl=630):
    return client.eval(WRITE, 3, key(job, "lease"), key(job, "status"),
                       key(job, "result"), status, result, ttl)


def process_job(url, job, ttl):
    """Child process limits the lifetime of PDF parsing and embedding."""
    client = redis_client(url)
    try:
        payload = client.get(key(job, "payload"))
        if payload is None:
            return
        files = unpack_files(payload)
        if not worker_write(client, job, "indexing", ttl=ttl):
            return
        result = json.dumps(index_files(files, MiniLMEncoder()), allow_nan=False).encode()
        if len(result) > MAX_RESULT:
            raise ValueError("Result too large")
        worker_write(client, job, "finished", result, ttl)
    except Exception as error:
        # Never return parser/model diagnostics or uploaded content.
        log_failure(logger, f"Indexing job {job} failed", error)
        try:
            worker_write(client, job, "failed", ttl=ttl)
        except Exception as write_error:
            log_failure(logger, f"Unable to report failure of job {job}", write_error)
    finally:
        client.close()


def worker():
    url = os.environ["POLICY_REDIS_URL"]
    timeout = timeout_seconds()
    client = redis_client(url)
    failing = False
    while True:
        try:
            item = client.blpop(QUEUE, timeout=1)
            failing = False
            if not item:
                continue
            job = item[1].decode("ascii")
            if not re.fullmatch(r"[0-9a-f]{32}", job) or not client.exists(key(job, "lease")):
                continue
            child = multiprocessing.get_context("spawn").Process(
                target=process_job, args=(url, job, timeout + 30))
            child.start()
            child.join(timeout)
            if child.is_alive():
                logger.error("Indexing job %s exceeded %s seconds", job, timeout)
                child.terminate()
                child.join(2)
                if child.is_alive():
                    child.kill()
                    child.join()
                worker_write(client, job, "failed", ttl=timeout + 30)
            elif child.exitcode:
                logger.error("Indexing job %s exited with code %s", job, child.exitcode)
                worker_write(client, job, "failed", ttl=timeout + 30)
        except Exception as error:
            if not failing:  # Log an outage once, not on every retry.
                log_failure(logger, "Indexing worker error", error)
            failing = True
            time.sleep(1)


class IndexJobs:
    """API-owned publication. Jobs from previous API processes can never publish."""
    def __init__(self, client, timeout=None):
        self.client = client
        self.timeout = timeout if timeout is not None else timeout_seconds()
        self.lock = Lock()
        self.stop = Event()
        self.pending = None
        self.jobs = {}
        self.thread = None

    def submit(self, files, library, qa):
        with self.lock:
            if self.pending is not None:
                return None
            job = uuid4().hex
            ttl = self.timeout + 30
            payload = pack_files(files)
            if len(payload) > MAX_PAYLOAD:
                raise ValueError("Payload too large")
            try:
                pipe = self.client.pipeline(transaction=True)
                pipe.set(key(job, "lease"), "1", ex=ttl)
                pipe.set(key(job, "payload"), payload, ex=ttl)
                pipe.set(key(job, "status"), "queued", ex=ttl)
                pipe.rpush(QUEUE, job)
                pipe.expire(QUEUE, ttl)
                pipe.execute()
            except Exception:
                self.cleanup(job)
                raise
            self.pending = job
            self.jobs[job] = {"status": "queued"}
            if len(self.jobs) > 32:
                del self.jobs[next(iter(self.jobs))]
            self.thread = Thread(target=self.monitor, args=(job, [name for name, _ in files], library, qa), daemon=True)
            self.thread.start()
            return job

    def cleanup(self, job):
        try:
            pipe = self.client.pipeline(transaction=True)
            pipe.delete(*(key(job, kind) for kind in ("lease", "payload", "status", "result")))
            pipe.lrem(QUEUE, 0, job)
            pipe.execute()
        except Exception as error:
            # Redis TTLs still bound the lifetime of all job data.
            log_failure(logger, f"Unable to clean up job {job}", error)

    def monitor(self, job, names, library, qa):
        deadline = time.monotonic() + self.timeout
        detail = FAILURE
        try:
            while not self.stop.is_set():
                if time.monotonic() >= deadline:
                    detail = TIMEOUT
                    logger.error("Job %s timed out before publication", job)
                    break
                status = self.client.get(key(job, "status"))
                if status == b"indexing":
                    with self.lock:
                        self.jobs[job] = {"status": "indexing"}
                elif status == b"finished":
                    raw = self.client.get(key(job, "result"))
                    if raw is None:
                        break
                    passages, vectors = validate_result(raw, names, qa.search.encoder)
                    candidate = make_library(qa, passages, names, vectors)
                    def can_commit():
                        return not self.stop.is_set() and time.monotonic() < deadline

                    with self.lock:
                        if not can_commit() or not persist_library(passages, can_commit):
                            detail = TIMEOUT
                            break
                        # Once the atomic replace commits, publish the same revision in memory.
                        library["current"] = candidate
                        self.jobs[job] = {"status": "ready", "library": candidate.describe()}
                        self.pending = None
                    return
                elif status != b"queued":
                    break
                self.stop.wait(0.2)
        except Exception as error:
            log_failure(logger, f"Unable to publish job {job}", error)
        finally:
            self.cleanup(job)
            with self.lock:
                if self.pending == job:
                    self.jobs[job] = {"status": "failed", "detail": detail}
                    self.pending = None

    def describe(self, library, role=None):
        with self.lock:
            result = library["current"].describe(role)
            if self.pending:
                result["job_id"] = self.pending
            return result

    def get(self, job):
        with self.lock:
            return self.jobs.get(job)

    def close(self):
        with self.lock:
            self.stop.set()
        if self.thread:
            self.thread.join(timeout=6)
        self.client.close()


if __name__ == "__main__":
    worker()
