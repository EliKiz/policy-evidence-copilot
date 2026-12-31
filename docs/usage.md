# Usage

All examples run from the repository root. Use synthetic documents only: the
service has no user accounts and is meant for one local machine.

## Personal workspace with GPT-6 Luna

Install Python 3.11 or 3.12 and the [Codex CLI](https://learn.chatgpt.com/docs/auth).
Use ChatGPT sign-in. The launcher rejects API key sign-in. For a first run on
macOS, set up the environment from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.10.0 -r requirements/embeddings.txt -r requirements/api.txt -r requirements/pdf.txt
codex login status
bash start_luna.sh
```

After setup, run only `bash start_luna.sh`. Open <http://127.0.0.1:8000> and
look for **GPT-6 Luna** above the question. Stop with Ctrl+C. The launcher
sets `POLICY_ANSWER_PROVIDER=luna` for the API and runs one worker on loopback.
Use it only on your own trusted machine. Do not expose it through a proxy,
public tunnel or shared service. Local processes can use the signed-in account's
allowance by asking questions. See [Codex non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode).

The question, matching passages and sometimes their source IDs go to OpenAI.
Use synthetic files and questions only. Review [training settings](https://help.openai.com/en/articles/7730893-data-controls-in-chatgpt)
before use. Each selection and evidence check runs in a fresh ephemeral Codex
session at low effort. This uses the same adapter as the [Luna exam](exam.md#with-gpt-6-luna).
The launcher uses local MiniLM search without a separate Qwen server, Redis
or Qdrant by default. To allow uploads, set `POLICY_EDITOR_KEY` in your shell
before launching. A native run does not load Compose's `.env`.

`GET /health` and `GET /api/library` report `answer_model: gpt-6-luna` in
this mode. The web client shows the destination before asking. Direct API
clients must acknowledge the remote model on both answer routes, including
when using a role key. The header cannot change the server's provider.

```sh
curl -H 'Content-Type: application/json' -H 'X-Policy-Model: gpt-6-luna' \
  http://127.0.0.1:8000/v1/answers \
  -d '{"question":"Can I lock a misplaced debit card?"}'
```

A missing or wrong model header returns HTTP 400. A Codex failure returns
HTTP 503. A malformed reply produces an unverified answer without citations.
There is no automatic fallback to another provider. To run with local
inference instead, stop the launcher and start Compose. Compose and the
standard CI quality checks continue to use Qwen and need no ChatGPT login.

## Use the workspace

By default the workspace starts with the 299 synthetic Riverglass passages. Select a
suggested question or enter your own, then ask. The answer includes source
quotes. The API response also lists the candidates before and after reranking.

An [editor](#readers-and-editors) can upload UTF-8 text, Markdown or text-based PDF
files. Compose queues indexing in a separate worker. You can keep asking
questions about the current library while the new one is indexing. The new
library replaces it only after indexing succeeds. A failed or timed-out job
leaves the previous library available. Parsing uses temporary files that are
removed after indexing.
By default, uploaded vectors and passages are held in memory only. Restarting the API
restores the startup corpus, which can be configured with `POLICY_CORPUS`.
Failed uploads, indexing jobs and answers are logged with the error type and
code location. Error messages, filenames and document text are left out.
The `POST /v1/answers` endpoint always uses the startup corpus.

This is a local demo without user accounts. Keep the published port
on loopback and use synthetic documents. Anyone with access to the service
can view the active library and its excerpts, except passages limited to a role. Uploads are limited to 10 files
of 5 MiB each and 2,000 passages per library. Scanned PDFs require OCR before
upload. For a PDF that combines text and images, the document list shows
the page numbers skipped because they had no extractable text. Citations
keep the original page numbers. Run OCR and upload again to include scans.
When running Uvicorn directly, install `requirements/pdf.txt` to
enable PDF uploads.

The Compose CI job exercises the workspace in Chromium at desktop and mobile
sizes, checks queued and failed uploads and the successful replacement, and
uploads screenshots as the `workspace-screenshots` artifact.

The `models` volume caches downloads and `corpus` stores the embedding index and
any ingested document text. Both survive `docker compose down`. Adding
`--volumes` deletes them, including the ingested text.

## Readers and editors

Whoever can open the page is a reader: they can ask questions and see the library.
Uploading replaces the library for everyone, so a forged document would be quoted as
word for word truth. It is therefore off until you set an editor key of at least 16
characters, for example in the ignored `.env` file:

```sh
echo "POLICY_EDITOR_KEY=$(openssl rand -hex 16)" >> .env
docker compose up --build --wait --wait-timeout 900
```

Without Docker, export the variable before you start the API. The page then shows "Edit the library", which asks for the key. The browser forgets it
when the page is reloaded. In the API, send it with `POST /api/library`:

```sh
. ./.env
curl -H "Authorization: Bearer $POLICY_EDITOR_KEY" -F files=@policy.txt http://127.0.0.1:8000/api/library
```

All editors share one key, and uploads are not tied to a person or approved by a second
one. A real deployment needs the company login, named document owners and an approval step.

## Documents for one role

A passage can name the roles that may see it:

```json
{"id": "fee-waivers/v1#1", "text": "A branch manager can waive up to 100 dollars.", "allowed_roles": ["branch-manager"]}
```

Without `allowed_roles` everyone sees it. Give each role a key of at least 16 characters,
for example in the ignored `.env` file, and restart:

```sh
echo "POLICY_ROLE_KEYS=compliance=$(openssl rand -hex 16),branch-manager=$(openssl rand -hex 16)" >> .env
docker compose up --build --wait --wait-timeout 900
```

The page then shows "Role access", which asks for the key. The browser forgets it when the
page is reloaded. In the API, send it as `Authorization: Bearer KEY` to `/api/library`,
`/api/ask` or `/v1/answers`. An unknown key returns HTTP 401.

The bundled corpus has two such documents. Ask *How much can a branch manager waive in
fees for one member per calendar year?* with and without the `branch-manager` key.

- The server takes the role from the key, never from the question or the model.
- The search itself filters by role, in the same step as the dates. A limited passage
  reaches neither the reranker nor the answer model.
- The library list leaves out limited documents, and the refusal is the same whether a
  limited rule exists or not.

What this does not cover:

- A key stands for a role, not for a person. A real deployment takes the role from the
  company login and logs who asked.
- Uploaded files have no roles. Everyone can read them, and an upload replaces the whole
  library on the page, limited documents included. `/v1/answers` keeps the startup corpus
  with its roles.
- Langfuse stores questions and source IDs of all roles. Limit access to it.
- Someone with access to the server, its volumes or Qdrant can read every passage.

## Personal data in questions

The API refuses a question that seems to contain an email address, a number of nine
or more digits in one group or split by spaces or dashes, or a name introduced by words such as "Mr." or "my name is". It
returns HTTP 422 and asks for a general question. The value is not logged, repeated
or sent to the answer model.

This catches common mistakes, not everything. It accepts a range of two
round amounts such as "5000-10000", so it misses an identifier that looks the same.
It also misses names without such words,
street addresses and details that identify someone together. The Luna workspace
also checks retrieved text and decoded source names before the first model call.
A match blocks that request with HTTP 422. This is a heuristic and does not
sanitize uploads. Keep real personal or confidential data out of this demo.

## Indexing jobs

In Compose, the API and worker communicate through a private Redis service.
Redis has no published port or disk persistence. It temporarily holds uploaded
file contents and indexing results in memory. The worker uses a temporary
memory filesystem for parsing and loads the embedding model offline from the
shared cache populated by the API. The API validates results and
publishes the new revision after success. Job data is removed after completion
or expires; stopping Redis discards queued work. The worker shares the model
cache with the API and loads the embedding model for each job. It does not
load the answer model. The default job deadline is 600 seconds, including
queue time and writing a temporary snapshot. The API rechecks the deadline
just before replacing the saved snapshot. After that commit, the new library
also becomes active in memory. To change the deadline, set `POLICY_INDEX_TIMEOUT_SECONDS` in both the API
and worker environments in `compose.yaml` to a value from 1 to 1800.

`POST /api/library` accepts multipart `files` and returns HTTP 202 with a
`job_id` and `status: "queued"`. Poll `GET /api/jobs/{job_id}` for `queued`,
`indexing`, `ready` or `failed`. A ready response includes the new `library`.
A failed response includes a `detail` message. `GET /api/library` includes
`job_id` while a job is pending. Use the current library's `revision` when
calling `POST /api/ask`. Jobs and their status belong to the running API
process and do not survive an API restart.

For native Uvicorn runs, leaving `POLICY_REDIS_URL` unset keeps uploads
synchronous. To use jobs natively, start Redis on a private interface, set
the same `POLICY_REDIS_URL` in the API and worker environments, and run
`python -m policy_copilot.indexing` alongside the API. Keep Redis private and use only
synthetic files.

## Keep the web library across restarts

To opt in, start the service with this setting **before** uploading.

```sh
POLICY_SAVE_LIBRARY=1 docker compose up --build --wait --wait-timeout 900
```

Each successful upload replaces one plaintext snapshot of extracted passages
and source IDs, including filenames. Only the latest library is retained.
The snapshot lives at `/app/.rag-cache/workspace-v1.json` in the Compose
`corpus` volume or `.rag-cache/workspace-v1.json` for native runs.
Keep that path reserved. Original files and questions are excluded.
Indexing finishes before the snapshot is replaced. An unsuccessful upload
leaves the active library and saved snapshot intact.

Use the same setting on subsequent starts to rebuild the in-memory index
and issue a fresh revision. The startup corpus still serves `/v1/answers`.
Disabling the setting ignores the saved library without erasing it.
To forget the snapshot, stop the API and remove just that file. For Compose,
run `docker compose run --rm --no-deps api rm -f .rag-cache/workspace-v1.json`.
If the snapshot is damaged, startup fails with persistence enabled. Move it
aside or remove it before restarting.

## Use your own files with Compose

After building the image above, try this synthetic example in a POSIX shell.
The ingestion command mounts one file read-only. The API reads the resulting
JSON from the shared volume on startup.

```sh
mkdir -p .rag-cache
printf '%s\n' 'The library opens at noon on Sundays.' > .rag-cache/library.txt
docker compose run --rm -T -v "$PWD/.rag-cache/library.txt:/library.txt:ro" api python -m policy_copilot.ingest /library.txt
POLICY_CORPUS=.rag-cache/local-corpus.json docker compose up --force-recreate --wait --wait-timeout 900
curl -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/answers \
  -d '{"question":"When does the library open on Sundays?"}'
```

The expected citation is `library.txt#L1-C0`. For other inputs, mount each
readable text, Markdown or PDF file and pass its container path to
`policy_copilot.ingest`. The container runs as UID 10001. Each successful ingestion
replaces the local corpus. Recreate the API with the same `POLICY_CORPUS`
setting after updates. Running the first startup command with that variable
unset selects Riverglass again.

## Leave out rules that are no longer in force

A passage in a corpus JSON file can carry the first and the last day on which it
applies. Both are optional:

```json
{"id": "fees#1", "text": "The monthly fee is 6 dollars.", "valid_from": "2025-01-01", "valid_to": "2026-12-31"}
```

The dates are stored next to the vector, in the Qdrant payload. Each search skips
passages that are not in force today, so the answer model never sees them. They stay
in the file. A new day needs no restart. Set `TZ`, for example `TZ=Asia/Manila`, because
Compose uses UTC by default.

Only a file selected with `POLICY_CORPUS` can carry dates. Uploaded and ingested files
have none and are always in force.

## Develop locally

Run the API from your checkout and keep only the answer model in Docker. Its
server listens on `127.0.0.1:8081`, where the API and the command line look for it
by default.

```sh
docker compose up --detach --wait --wait-timeout 900 llm
```

Docker on a Mac cannot use the GPU, but [Ollama](https://ollama.com/download) can.
Install it as a normal Mac application, then use it instead of the command above.
It runs the same model file.

```sh
ollama pull hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M
export POLICY_LLM_URL=http://127.0.0.1:11434
export POLICY_LLM_MODEL=hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M
```

In the Ollama settings, set the context length to at least 16k. With a shorter one,
Ollama can cut a long request without an error.

Then install the Python packages as described in the next two sections and start the
API, or measure the answers with your local model:

```sh
python -m evaluation.answers --output report.json
python -m evaluation.coverage report.json
```

On the held-out questions, Ollama and the pinned llama.cpp server gave the same
scores. Another model, build or machine can still change single answers, so compare
releases on one setup.

To move to a server, set the same two variables to any OpenAI-compatible endpoint in
your network, such as vLLM on a GPU machine. Questions and document passages are sent
there. Requests carry no API key, so do not expose the endpoint. For the Compose API,
use an address that works from inside the container, not `127.0.0.1`.

## Run without Docker

Start an answer model server as described above. Use Python 3.11 on Linux.
Inference runs on CPU.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements/embeddings.txt
python -m policy_copilot.demo
```

The demo indexes 30 temporary text files and asks two questions. One must be
answered with an exact quote and the other refused. It exits with an error if
either check fails.

## Run the local REST API

After installing the dependencies above, add
FastAPI for request validation and interactive docs, and Uvicorn to serve HTTP.
These packages are optional for the CLI.

```sh
python -m pip install -r requirements/api.txt
python -m uvicorn policy_copilot.api:app --host 127.0.0.1 --port 8000 --workers 1
```

The service loads the corpus, index and models once at startup. Wait for
startup to finish, then open [Swagger UI](http://127.0.0.1:8000/docs) or
try these development questions in another terminal.

```sh
curl http://127.0.0.1:8000/health
curl -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/answers \
  -d '{"question":"I misplaced my debit card at home. Can I turn off spending and switch it back on?"}'
curl -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/answers \
  -d '{"question":"What monthly fee will I pay for international card purchases?"}'
```

- The first question should return `answered` with an `answer` and a
  `citations` array containing a verbatim `quote` from `riverglass/card/v1#2` or its
  copy `riverglass/call-center-faq/v1#5`.
- The fee is missing. Expect `abstained` or `rejected`, a `reason`, an
  insufficient-evidence message and no citations. An `unverified` response
  means the model output could not be validated. All are HTTP 200 results.
- Send only a string `question` with 1–1,000 characters after trimming.
  Invalid requests or inputs exceeding the model context return HTTP 422.
  The single worker accepts one inference at a time. On HTTP 503, wait for
  the indicated `Retry-After` interval before retrying.

To use [local files](#ask-about-local-files), run ingestion first and set
`POLICY_CORPUS=.rag-cache/local-corpus.json` in the server environment.
Restart after updating the corpus. Keep this unauthenticated demo on
loopback. Anyone with access can read excerpts from the configured corpus,
except passages limited to a role.

For offline API tests, install `requirements/api-test.txt` (includes HTTPX
for the in-process test client) and run
`python -m unittest discover -s tests -p test_api.py -v`. Set
`RUN_MODEL_API_TESTS=1` with the demo dependencies installed to also check
the two requests against the real CPU models. CI runs both checks.

## Trace answers with Langfuse

[Langfuse](https://langfuse.com) shows each question as a trace: which passages the
search and the reranker returned, which sentences the model picked, what the check
said and how long each step took. It is off until you set the keys.

Run Langfuse on your own machine from a separate folder, with the
[official Compose file](https://langfuse.com/self-hosting/deployment/docker-compose).
The Python package here needs Langfuse 4.59 or newer. Create a project in its web interface, then:

```sh
python -m pip install -r requirements/api.txt  # includes the Langfuse package
export LANGFUSE_BASE_URL=http://127.0.0.1:3000
export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...
python -m evaluation.answers --output report.json
```

An evaluation run becomes one session. Each answerable question gets the score
`complete answer` and each unanswerable one `correct refusal`, counted as in the
quality gate. Compare the averages of two sessions to compare two models.

On the page, "Was this helpful?" appears below each answer while Langfuse is on. The rating
becomes the score `helpful to the reader` on the trace of that answer, with one of four
fixed reasons as its comment. There is no free text, because people would write customer
details there. A second click replaces the first. If Langfuse does not accept the rating,
the page says so. After a restart, or 1,000 newer answers,
an answer can no longer be rated.

To find weak spots, filter the traces by this score at 0. Check each one, then add the real
mistakes as labeled development questions. Do not use the share of "Yes" as a measure of
correctness: a reader may like a confident answer without knowing that it is wrong.

The API and the command line send traces with the same variables. For the Compose API
on a Mac or Windows, use `http://host.docker.internal:3000` as the address.

Traces hold the question, passage IDs (which include file names), sentence numbers,
the outcome, token counts and error types. They leave out document text, prompts and
error messages. A question that the [personal data check](#personal-data-in-questions)
recognizes is withheld, but the check misses some, so keep Langfuse inside your
network. The address is required, because the Langfuse package would otherwise
send traces to its cloud. When Langfuse is down, answers still work and the traces are lost,
but a command can take up to a few minutes to exit after a long evaluation.

## Ask about local files

After installing the dependencies above, try this synthetic example from
the repository root.

```sh
mkdir -p .rag-cache
printf '%s\n' 'The library opens at noon on Sundays.' > .rag-cache/library.txt
python -m policy_copilot.ingest .rag-cache/library.txt
python -m policy_copilot.model_answers --corpus .rag-cache/local-corpus.json "When does the library open on Sundays?"
```

You can combine UTF-8 text, Markdown and PDF files with distinct filenames.
Markdown is read as plain text. Each run replaces the local corpus with
the supplied files. Keep local inputs outside the checkout or in the
ignored `.rag-cache/` directory. Changed passages invalidate the embedding
cache the next time you ask a question.

Chunks contain at most 600 characters. They end at a paragraph break where
possible, then at the end of a sentence, a line or a word. Sentence ends are found
by punctuation followed by a space, so an abbreviation such as `Dr.` can also end
a chunk, and unusual endings can be missed. Chunks do not overlap.
A citation such as
`library.txt#L1-C0` identifies the URL-escaped filename, one-based starting
line and zero-based character offset from the start of the file after BOM
removal and newline normalization. Long lines can span multiple chunks.

## PDF page citations

Install the optional PDF reader and supply a PDF with selectable text.

```sh
python -m pip install -r requirements/pdf.txt
python -m policy_copilot.ingest .rag-cache/guide.pdf
python -m policy_copilot.model_answers --corpus .rag-cache/local-corpus.json "What are the opening hours?"
```

Each PDF chunk stays on a single page. A source such as
`guide.pdf#P2-L1-C0` points to the second physical page, with line
and character offsets relative to its extracted text. Layout and reading
order depend on the PDF text layer. The command lists pages without text
on stderr and preserves the original page numbering. Run OCR separately
for scans. Encrypted PDFs and files without any extractable text stop
ingestion before the previous corpus is replaced.
