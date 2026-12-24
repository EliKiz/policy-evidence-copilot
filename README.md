# Policy Evidence Copilot

Independent portfolio project using **synthetic data only**. No employer code, documents, customers, or proprietary policies. AI-assisted development is disclosed in the commit history.

## Start with Docker Compose

With Docker and Compose v2 installed, run this from the repository root.

```sh
docker compose up --build --wait --wait-timeout 900
```

Open the [workspace](http://127.0.0.1:8000/) to ask a question and inspect
the cited evidence and retrieval rankings. The [Swagger UI](http://127.0.0.1:8000/docs)
and [curl examples](#run-the-local-rest-api) are also available. There is no need to
install Python on the host. The initial build and model downloads require
network access and several GB of disk space. Allow enough memory for
Qwen in float32 (about 6 GB of weights alone), both retrieval models and
runtime overhead. Inference uses CPU. CI exercises Linux x86-64.

Compose publishes the unauthenticated API on `127.0.0.1:8000` and waits
for `/health`. Use `docker compose logs -f api worker` to follow startup.
Run `docker compose down` to stop. Two named volumes survive this command.
The `models` volume caches downloads and `corpus` stores the embedding index
and any ingested document text. Adding `--volumes` deletes both, including
the local corpus. The image includes only the synthetic Riverglass corpus.

### Use the workspace

By default the workspace starts with the synthetic Riverglass policies. Select a
suggested question or enter your own, then ask. The answer includes source
quotes and the candidate rankings before and after reranking.

Use the document library to upload UTF-8 text, Markdown or text-based PDF
files. Compose queues indexing in a separate worker. You can keep asking
questions about the current library while the new one is indexing. The new
library replaces it only after indexing succeeds. A failed or timed-out job
leaves the previous library available. Parsing uses temporary files that are
removed after indexing.
By default, uploaded vectors and passages are held in memory only. Restarting the API
restores the startup corpus, which can be configured with `POLICY_CORPUS`.
Failed uploads, indexing jobs and answers are logged with the error type and
code location. Error messages, filenames and document text are left out.
The existing
`POST /v1/answers` endpoint continues to use the startup corpus.

This is an unauthenticated, single-user local demo. Keep the published port
on loopback and use synthetic documents. Anyone with access to the service
can view the active library and its excerpts. Uploads are limited to 10 files
of 5 MiB each and 2,000 passages per library. Scanned PDFs require OCR before
upload. When running Uvicorn directly, install `requirements-pdf.txt` to
enable PDF uploads.

The Compose CI job exercises the workspace in Chromium at desktop and mobile
sizes, checks queued and failed uploads and the successful replacement, and
uploads screenshots as the `workspace-screenshots` artifact.

### Indexing jobs

In Compose, the API and worker communicate through a private Redis service.
Redis has no published port or disk persistence. It temporarily holds uploaded
file contents and indexing results in memory. The worker uses a temporary
memory filesystem for parsing and loads the embedding model offline from the
shared cache populated by the API. The API validates results and
publishes the new revision after success. Job data is removed after completion
or expires; stopping Redis discards queued work. The worker shares the model
cache with the API and loads the embedding model for each job. It does not
load the answer model. The default job deadline is 600 seconds, including
queue time. To change it, set `POLICY_INDEX_TIMEOUT_SECONDS` in both the API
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
`python indexing.py` alongside the API. Keep Redis private and use only
synthetic files.

### Keep the web library across restarts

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

### Use your own files with Compose

After building the image above, try this synthetic example in a POSIX shell.
The ingestion command mounts one file read-only. The API reads the resulting
JSON from the shared volume on startup.

```sh
mkdir -p .rag-cache
printf '%s\n' 'The library opens at noon on Sundays.' > .rag-cache/library.txt
docker compose run --rm -T -v "$PWD/.rag-cache/library.txt:/library.txt:ro" api python ingest.py /library.txt
POLICY_CORPUS=.rag-cache/local-corpus.json docker compose up --force-recreate --wait --wait-timeout 900
curl -H 'Content-Type: application/json' http://127.0.0.1:8000/v1/answers \
  -d '{"question":"When does the library open on Sundays?"}'
```

The expected citation is `library.txt#L1-C0`. For other inputs, mount each
readable text, Markdown or PDF file and pass its container path to
`ingest.py`. The container runs as UID 10001. Each successful ingestion
replaces the local corpus. Recreate the API with the same `POLICY_CORPUS`
setting after updates. Running the first startup command with that variable
unset selects Riverglass again.

## Compare local search and Qdrant

See the [scale benchmark](SCALE.md) for Python, NumPy, Qdrant exact
search and HNSW on 1,000 to 100,000 synthetic passages.
In the [measured runs](SCALE.md#measured-results), NumPy had the lowest
median among exact methods at 1k and 10k. At 100k, exact Qdrant was
faster and found a relevant passage for every answerable held-out query.
HNSW at ef=256 found one for only two of those 16 queries.

Compose uses a private Qdrant service for exact cosine search. Only vectors
and numeric IDs go to Qdrant. The indexing worker receives uploaded documents
through Redis as described above.
The database uses temporary storage. Restart the API after restarting
Qdrant to replay the vectors from the local cache. Changing the corpus
selects a separate collection. Stop the stack to discard old collections.
The Python CLI still uses the in-memory scan by default.

With Compose running, execute the comparison from the repository root.

```sh
docker compose run --rm -T --no-deps api python benchmark_vectors.py
```

Both methods use the same 30 passages and normalized MiniLM vectors.
Each question gets one untimed lookup per method for quality, followed by
ten timed lookups per method in alternating order. Mean and median include
HTTP for Qdrant and exclude embedding, indexing, reranking and generation.
Ranking metrics use answerable questions only. This small fixture tests
parity and overhead, not production throughput.

## Run the end-to-end demo

From a fresh checkout on Linux with Python 3.11, run these commands at
the repository root. The first run downloads dependencies and model weights.
Inference runs on CPU.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
python -m pip install -r requirements-embeddings.txt
python demo.py
```

The demo writes 30 synthetic Riverglass policies as text files in a temporary
directory, ingests them, builds an isolated embedding index, and prints two
JSON records. Each shows the five leading sources before and after reranking.

- For `q04`, check the cited instructions for locking and unlocking a misplaced
  card. The demo checks the quote against the original file.
- For `q17`, the documents omit the international card fee. Expect an
  insufficient-evidence message and an empty citation list.

The demo exits with an error if either check fails. It uses two development
examples. See [answer results](#riverglass-answer-results) for missed answers
and the [held-out retrieval report](#held-out-retrieval-questions) for a case
where reranking reduced quality.

## Run the local REST API

After installing the CPU and embedding dependencies in the demo above, add
FastAPI for request validation and interactive docs, and Uvicorn to serve HTTP.
These packages are optional for the CLI.

```sh
python -m pip install -r requirements-api.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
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
  `citations` array containing the source ID `riverglass/card/v1#2` and
  a verbatim `quote`.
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
loopback. Anyone with access can read excerpts from the configured corpus.

For offline API tests, install `requirements-api-test.txt` (includes HTTPX
for the in-process test client) and run
`python -m unittest discover -s tests -p test_api.py -v`. Set
`RUN_MODEL_API_TESTS=1` with the demo dependencies installed to also check
the two requests against the real CPU models. CI runs both checks.

## Ask a question with citations

In a Python 3.11 virtual environment, install the model dependencies and ask a
question about the bundled synthetic Riverglass policies.

```sh
python -m pip install -r requirements-embeddings.txt
python model_answers.py "How long does it usually take to mail a replacement?"
python model_answers.py "What monthly fee will I pay for international card purchases?"
```

The first run downloads the pinned embedding, reranking and Qwen2.5-1.5B-Instruct
models. All inference runs on CPU. Supply your own chunked JSON using
`--corpus path/to/corpus.json`, with a `passages` array of unique `id` and
`text` pairs in the [Riverglass format](data/retrieval_v1/corpus.json).

Dense search selects 20 candidates. The cross-encoder reranks them and Qwen
reads the first five. It constructs an extractive answer by selecting sentence IDs.
The application copies those sentences and appends stable passage IDs.
The JSON includes the full source text so a reader can check the context.
Qwen checks the complete selection for sufficiency. If a selected sentence
omits context, it can check the full text of the same cited passages once.
If that check also returns NO, the application can ask one more question
about the full passage. This requires a single selected source ranked first
by both retrieval stages. An English heuristic skips common compound requests
because the extra prompt can accept partial evidence. It cannot detect every
compound question. Only an explicit YES releases the complete cited passage.
This adds at most one model call and never retries an empty selection or a
malformed verdict. Run `python prompt_probe.py` to inspect the prompt in
isolation on development passages and synthetic negative controls, including
a partial answer. The historical Q4 benchmark uses frozen reranked hits
without the dense first result, so the extra check stays off there. Qwen can
still misjudge relevance or omit details. If the selector finds no answer or the verifier rejects a selection, the user sees an explicit insufficient-evidence message. The report distinguishes these outcomes as `abstained` and `rejected`.
After a successful full-passage retry with two sources and a simple request,
Qwen checks each full passage separately. If exactly one gets YES and the
other gets NO, the response keeps just the verified passage and its citation.
This costs two additional calls in that case. Ambiguous or malformed pruning
decisions preserve the verified pair. Compound requests detected by the
English heuristic skip pruning. The heuristic and model can miss conditions,
so check the full sources when the distinction matters.
Malformed selections or unreadable initial verification verdicts produce an
unverified response.

Run `python evaluate_answers.py --output answer-report.json` to inspect all
21 development cases, their generated answers, citations, and expected source
IDs. The evaluation counts answers on unanswerable questions and reports
correct refusals separately from malformed output. It distinguishes direct model refusals from drafts rejected during verification. A match to a labeled source
does not establish that every generated claim is correct.

Run `python evaluate_answers.py --split held-out --output .rag-cache/held-out.json`
for the 20 separate questions on the same corpus. The default is development.
For a question with two labeled sources, citing only one can pass
`citations_match_labels`. The stricter `citations_match_all_labels` requires
an answer citing both sources and no others. Neither measure checks whether
the quoted text fully answers the question.

CI publishes `riverglass-answer-report` and `riverglass-answer-report-held-out`
separately. Each artifact contains `answer-report.json` and `coverage.json`.
On development questions, CI rejects any displayed answer that omits a
required sentence. It also requires at least 13 complete answers with exactly
the labeled sources, matching the [FP32 baseline](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/50725770604).
A refusal cannot satisfy that minimum. The existing checks for false answers,
invalid outputs and refusals remain in force. Held-out scores are reported
for inspection without applying development thresholds.

To investigate a rejected answer, compare the dense and reranked top five
in the evaluation JSON. The `rejection` field shows selected sentences and
whether verification also failed on the full cited passages. Compare
`missing_from_top_five` with `missing_from_selection` to locate lost sources.
`extra_in_selection` flags unlabeled sources. Inspect the actual text before
attributing a rejection to the verifier. A correct source ID can still point
to an incomplete sentence. These diagnostics are for the synthetic evaluation
only. Rejected answers in the API keep their citations empty.

### Audit sentence coverage

Run `python sentence_coverage.py answer-report.json` on either split from
`evaluate_answers.py`. This offline check scores the text shown to the user.
For example, citing the card policy in `q04` and explaining only how to
lock the card misses the sentence about restoring purchases. The full quote
in citation metadata cannot fill that gap.

The [sentence labels](data/required_sentences_v1.json) specify mandatory
excerpts by question and source. Each distinct sentence counts once per
source and question. A withheld answer gets zero coverage on an answerable
question. Questions without evidence stay in the separate refusal metrics.
Additional sentences are listed for review and do not cancel coverage.
Exact extractive matches cannot establish semantic correctness.

A retrospective audit of [the FP32 run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/50573717232)
found 18 of 23 required sentences on development questions and 16 of 21 on
previously inspected held-out questions. All 13 development answers and 12
held-out answers included their required sentences. Seven answerable cases
were withheld. The extra citation in `q09` still fails the exact source check.
The labels were written after inspecting these results.

### Locate withheld evidence

The same audit lists unanswered **answerable** cases under `withheld`.
It compares required sentences with the initial selection and reconstructs
the full passages considered on a retry from the versioned synthetic corpus.
A missing ranking or unavailable rejection trace leaves the stage unknown.
Rejected text never contributes to displayed answer coverage.

In the [subsequent FP32 run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/50725770604),
all seven withheld cases had every labeled source in the reranked top five.
The transfer answer in development case `q09` now cited only the relevant
transfer policy. The seven refusals were unchanged.

| Evidence at verification | Development | Previously inspected held-out |
|---|---|---|
| All required sentences selected initially | q01, q03 | h01 |
| Missing sentences supplied by the full-passage retry | None | h02, h05 |
| Required evidence still missing after retry | None | h11 |
| Selector returned no sentences | q15 | None |

For `h05`, the retry supplied the missing disposal instruction but also
included an unrelated passage about unlocking a card. In `h11`, the selected
card renewal policy could never answer the phone-number question.
Presence of all required sentences alone does not establish that a refusal
was a verifier error. Review `extra_sources` and the original question too.

### Replay refusals on one passage

Run `python evaluate_answers.py --split development --output answer-report.json --replay-output replay.json`
or select `--split held-out`. CI includes `replay.json` alongside the original
report and sentence audit. The experiment leaves application responses and
the development checks unchanged.

For each abstention or rejected draft, run the same selector and verifier
on just the first dense hit and separately on the first reranked hit.
Identical leaders share one trial. The extra ranking-agreement check is off
because each trial has only one ranking. Already answered and malformed
outputs are skipped. Labels are used only for scoring.

A complete replay must contain all required sentences and exactly the
labeled sources. A single passage cannot meet a multi-source requirement.
Inspect source mismatches, partial answers and false answers on questions
without evidence before considering any change to the application.
The two methods are paired comparisons. Do not add their recovery counts.

### Ask about local files

After installing the dependencies above, try this synthetic example from
the repository root.

```sh
mkdir -p .rag-cache
printf '%s\n' 'The library opens at noon on Sundays.' > .rag-cache/library.txt
python ingest.py .rag-cache/library.txt
python model_answers.py --corpus .rag-cache/local-corpus.json "When does the library open on Sundays?"
```

You can combine UTF-8 text, Markdown and PDF files with distinct filenames.
Markdown is read as plain text. Each run replaces the local corpus with
the supplied files. Keep local inputs outside the checkout or in the
ignored `.rag-cache/` directory. Changed passages invalidate the embedding
cache the next time you ask a question.

Chunks contain at most 600 characters. They end at a paragraph break where
possible, then at the end of a sentence, a line or a word. A sentence is split
only when it exceeds the limit itself. Sentence ends are found by punctuation,
so an abbreviation such as `Dr.` can also end a chunk. Chunks do not overlap.
A citation such as
`library.txt#L1-C0` identifies the URL-escaped filename, one-based starting
line and zero-based character offset from the start of the file after BOM
removal and newline normalization. Long lines can span multiple chunks.

### PDF page citations

Install the optional PDF reader and supply a PDF with selectable text.

```sh
python -m pip install -r requirements-pdf.txt
python ingest.py .rag-cache/guide.pdf
python model_answers.py --corpus .rag-cache/local-corpus.json "What are the opening hours?"
```

Each PDF chunk stays on a single page. A source such as
`guide.pdf#P2-L1-C0` points to the second physical page, with line
and character offsets relative to its extracted text. Layout and reading
order depend on the PDF text layer. The command lists pages without text
on stderr and preserves the original page numbering. Run OCR separately
for scans. Encrypted PDFs and files without any extractable text stop
ingestion before the previous corpus is replaced.

### Riverglass answer results

On the 21-question development set, the pipeline returned 12 answers to the
16 answerable questions. Eleven cited only labeled passages. For the pending
transfer question (`q09`), the answer quoted the correct transfer policy and
an extra passage about recurring bill payments. Four answerable questions
received an insufficient-evidence message.

All five unanswerable questions received the insufficient-evidence message.
The selector declined four and the verifier rejected the fifth. There were
no malformed outputs. Inspect the full text, citations, and expected sources
in the [December 12 CPU run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/48944837257).

In the [FP32 retry experiment](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/50572963589),
the only changed answer versus the [previous run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/50251544268)
was development case `q12`. The model now cited the branch and identity
check for a printed statement after account closure. Development answers
increased from 12 to 13 of 16, with exact source sets rising from 11 to 12.
On the previously inspected held-out split, 12 of 16 were answered with
exact source sets in both runs. The system withheld answers on all nine
questions without evidence across both splits. This small development gain
does not establish an improvement on new questions.

## Offline lexical baseline

A dependency-free Python CLI retrieves exact policy excerpts with stable source IDs. It returns no evidence when no token matches. It does **not** generate answers, call an LLM, implement a complete RAG system, or determine eligibility. A shared word can still retrieve irrelevant evidence; this is a baseline to measure and improve, not a banking product.

Requires Python 3.11 or newer. From this directory:

```sh
python3 copilot.py "proof of address"
python3 -m unittest discover -s tests -v
```

Example: the first excerpt for `proof of address` is `synthetic/identity/v1#1`. All data is bundled; no credentials or network needed.

## Design

Question -> lowercase tokenization -> weighted lexical ranking -> exact excerpts + source IDs.
Weights use corpus document frequency; ranking ties use source ID. Data is trusted local fixture content. Document instructions are never executed. The model answer command treats retrieved documents as untrusted evidence.

## Agreed target: complete RAG

See [RAG_PLAN.md](RAG_PLAN.md) for completion criteria. The required pipeline is
own documents -> pretrained embeddings -> vector search -> cross-encoder
re-ranking -> model answer with citations. Evaluation must compare retrieval
before and after re-ranking using Hit@5, Recall@5, MRR@5 and candidate recall.

`retrieval_metrics.py` implements top-five metrics with boundary tests. The
versioned synthetic development corpus provides a first comparison baseline.
The dense baseline adds pretrained embeddings and exact cosine search.
A cross-encoder reranks the dense shortlist for both evaluation and cited answers. Other
portfolio projects, UI expansion, and tracing are deferred until the RAG
criteria are met.

## Development

Use short branches, implement one acceptance criterion, run tests, inspect the diff, and commit meaningful changes. CI runs tests on push and pull requests. Document AI assistance. Address Claude findings and wait for `Claude approval`, `Claude review` and CI on the final commit before merging. Public code, documentation, commits, and reviews use English.

## Evaluation

Run `python3 evaluate.py`. The five development cases report Hit@5, Recall@5, MRR@5, and candidate recall at 20, plus the original top-three regression and false evidence checks. The corpus has three chunks, so top-five scores are only a smoke check.

Run `python3 benchmark_retrieval.py` for the expanded development fixture.
The [Riverglass dataset](data/retrieval_v1/) contains 30 fictional policy
passages and 21 labeled queries, including overlapping policies, questions
that require multiple passages, and five unanswerable questions. The JSON
report includes retrieved chunk IDs and individual misses. It counts
unanswerable queries with any candidates separately from ranking metrics.
Returning a candidate does not mean a future answer model should use it.

In the December 10, 2026 lexical run on `riverglass-retrieval-v1`, the 16
answerable queries yielded 93.75% Hit@5, 90.63% Recall@5, and 100% candidate recall at 20.
In that run, the closed-account policy for the “shut down” paraphrase
(`q12`) was in the candidate pool but outside the first five.
The development labels were written alongside the corpus.

### Held-out retrieval questions

Run `python benchmark_retrieval.py --retriever compare --rerank --split held-out`
after installing the model dependencies below. The default split is development.
The [20 additional synthetic questions](data/retrieval_v1/held_out.json) were
written after the ranking pipeline was fixed. They use the same 30 passages
and include three multi-source cases and four questions without evidence.
This measures retrieval on unseen questions over a familiar corpus.
The [answer evaluation](#ask-a-question-with-citations) uses the same two splits.

The [December 14 CPU run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/49213051874)
scored the 16 answerable held-out questions and timed all 20. Each method
found all labeled passages in the first five. The first relevant result
moved down one place on one question after reranking.

| Held-out retriever | Hit@5 | Recall@5 | MRR@5 | Candidate recall@20 | Mean latency |
|---|---:|---:|---:|---:|---:|
| Lexical | 100% | 100% | 0.871875 | 100% | 0.07 ms |
| MiniLM cosine | 100% | 100% | 0.96875 | 100% | 7.45 ms |
| MiniLM cosine + cross-encoder | 100% | 100% | 0.93750 | 100% | 105.26 ms |

On `h11`, a question about codes going to an old phone number, the
cross-encoder promoted an expired-card renewal policy above the phone
update policy. MRR@5 decreased by 0.03125 on this split. In the same run,
development MRR@5 increased from 0.90625 to 0.96875. These small synthetic
splits have limited room for gains at rank five. Use the separate
`retrieval-comparison-held-out` and `retrieval-comparison-development`
artifacts to inspect individual rankings.

### Real pages and questions

Riverglass has 30 short passages, and the 20 dense candidates cover two thirds of
them. Lexical search already finds every labeled held-out passage, so the
fixture cannot show whether embeddings or reranking help. The
[Doc2Dial benchmark](data/doc2dial_v1/README.md) uses 5,113 passages from real
public service pages and 199 questions written by crowd workers.

[Build it](data/doc2dial_v1/README.md#build) from the original archive first.

```sh
python benchmark_retrieval.py --dataset doc2dial --split held-out
python benchmark_retrieval.py --dataset doc2dial --split held-out --retriever compare --rerank
python evaluate_answers.py --dataset doc2dial --split held-out --output .rag-cache/public.json
```

The lexical command needs no models. Its results on answerable
questions follow.
`hit_at_5_ci95` in the report is the 95% Wilson interval.

| Split | Questions | Hit@5 | 95% interval | MRR@5 | Candidate recall@20 |
|---|---:|---:|---:|---:|---:|
| Riverglass held-out | 16 | 100% | 81–100% | 0.872 | 100% |
| Doc2Dial development | 80 | 75.0% | 65–83% | 0.623 | 82.3% |
| Doc2Dial held-out | 79 | 70.9% | 60–80% | 0.562 | 86.1% |

The **Dense retrieval benchmark** workflow reports dense and reranked results for
both datasets. Compare methods within one dataset and split.

### Compare lexical, dense, and reranked retrieval

Use Python 3.11 in a virtual environment for the model dependencies:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-embeddings.txt
python benchmark_retrieval.py --retriever compare --rerank
```

The first run downloads the pinned [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
from Hugging Face. Inference runs locally on CPU. The benchmark embeds queries
and passages into 384-dimensional vectors and compares unit vectors by cosine
similarity. It reuses document vectors in `.rag-cache/` when the model revision
and corpus still match. The `--index` option selects a different local cache.
No model weights or vector caches are committed.

All three methods use the same queries and labels within each split. For each query,
the pinned [MS MARCO MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)
jointly scores the question and each of the original 20 dense candidates. It
uses those scores to reorder the candidates, with ties preserving the dense
order. The scores are ranking signals, not probabilities.

The report records the original candidate IDs, each method's top five, and
the mean query latency. Latency covers search and, where enabled, reranking.
It excludes model downloads, model loading, and index construction. Candidate
recall is measured against the input shortlist. Dense and reranked search
return candidates even for unanswerable queries. The **Dense retrieval
benchmark** workflow publishes the JSON report as a GitHub Actions artifact
and logs the queries whose top-five metrics changed.

The December 11 CPU run scored 16 answerable development queries on
`riverglass-retrieval-v1`. Mean latency includes all 21 queries. The [GitHub
Actions run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/48790126377)
has the per-query report under **Artifacts**.

| Retriever | Hit@5 | Recall@5 | MRR@5 | Candidate recall@20 | Mean query latency |
|---|---:|---:|---:|---:|---:|
| Lexical | 93.75% | 90.625% | 0.7448 | 100% | 0.05 ms |
| MiniLM cosine | 100% | 100% | 0.90625 | 100% | 6.82 ms |
| MiniLM cosine + cross-encoder | 100% | 100% | 0.96875 | 100% | 92.29 ms |

The cross-encoder moved the first relevant passage from second to first for
`q04`, `q05`, and `q10`, and from first to second for `q09` (stopping a
pending transfer). Average latency increased by 85.47 ms on this CPU runner.
MiniLM cosine and the cross-encoder both placed the relevant closed-account
passage first for `q12`, where lexical search missed the top five. All three
methods returned candidates for the five unanswerable queries.

## Daily work policy

A daily Codex task selects one backlog item and prepares a pull request. It
merges only when GitHub shows the required checks green on the PR head
commit: the Python tests, `Claude approval` and `Claude review`. When Claude reports a
finding, Codex fixes the code and pushes. If it disagrees, it replies in the
thread with its reasoning and leaves the decision to the maintainer. Codex
never resolves or unresolves Claude threads, edits bot comments, re-runs or
dispatches the review, or changes `.github/claude-review/` or the review
workflow in a feature pull request. If a check is pending, failed or
unavailable, the pull request stays open.

## Independent Claude review

[Claude PR review](.github/workflows/claude-review.yml) reviews every pull
request, including pull requests from forks. It acts as an independent critic
for the maintainer, for Codex and for outside contributors.

**Independence.** The workflow runs on `pull_request_target`, so GitHub always
takes the workflow, the prompt ([instructions](.github/claude-review/instructions.md))
and the [review rules](.github/claude-review/rules.md) from the default
branch. A pull request cannot change the reviewer that reviews it. Changes to
the reviewer apply only after they are merged. Pull request content is fetched
through the API as data. No job checks out, installs or executes pull request
code. The job that holds the Claude token has no GitHub permissions, and the
jobs that write to GitHub have no Claude token. The job that publishes the
result has `contents: write`, because GitHub refuses to resolve review threads
without it; the `master` ruleset still blocks direct pushes.

**What Claude sees.** The numbered diff, the full text of changed files (up to
240 KB in total, smallest files first), the pull request description, the
project rules and its own earlier findings with their replies. A file that no
longer fits is shown around each change with 80 lines of margin (25 if that
does not fit either). When GitHub omits or truncates a large file's patch, the
reviewer computes the diff from the file at the merge base and at the head
commit, as long as the numbered diff stays under 96,000 bytes. The description
and replies are marked as untrusted claims. Claude Code runs with all tools
disabled.

**Memory across commits.** On each new commit Claude reviews the whole pull
request again and decides, for every open finding from earlier commits,
whether it is fixed, withdrawn or still open. The bot resolves fixed and
withdrawn threads with a short reply, posts that reply once per commit even
when a run is repeated, and does not repeat open ones. It opens threads only
for new findings.

**Approval.** A clean review submits an APPROVE review as `github-actions[bot]`
for the exact head commit. The publisher verifies the returned review ID,
author, commit, verdict marker and latest decision before setting both
`Claude review` and `Claude approval` to success. Open findings of either
severity, failed reviews and changed files that could not be reviewed as text
(binary files, files over 1 MB, or a diff that would not fit) prevent
approval. A finding about the pull request as a whole, or about a file it does
not change or deletes, is posted as a thread on the first changed file that
still exists, so it blocks like any other finding and a maintainer can dismiss
it the same way. A refresh can verify an existing approval only. Run a fresh review
after addressing findings. A new commit needs its own approval.

**Who can dismiss a finding.** A maintainer resolves the thread, then runs
the workflow manually from the Actions tab with the pull request number. That
fresh review sees the dismissed thread and does not repeat it. A plain re-run
of a commit that was already reviewed only refreshes the verdict from the
threads, without calling the model, and cannot approve a commit whose review
had findings. If anyone else, such as the pull request author, resolves a
thread of either severity, the bot reopens it.

**Outside contributors.** Their pull requests are reviewed automatically.
To protect the subscription allowance, automatic reviews of a pull request
from someone without write access are limited to 5 per day (repository
variable `CLAUDE_REVIEW_OUTSIDER_DAILY_LIMIT`). After that the status is
`error` until a maintainer re-runs the workflow. Outside contributors cannot
push to this repository or merge: only people with write access can.

### Setup

1. In a local Claude Code terminal, run `claude setup-token` and authorize it
   with your Claude subscription.
2. Add the token to [this repository's Actions secrets](https://github.com/EliKiz/policy-evidence-copilot/settings/secrets/actions)
   as `CLAUDE_CODE_OAUTH_TOKEN`.
3. Optional [repository variables](https://github.com/EliKiz/policy-evidence-copilot/settings/variables/actions):
   `CLAUDE_REVIEW_MODEL` (default `sonnet`) and
   `CLAUDE_REVIEW_OUTSIDER_DAILY_LIMIT` (default `5`).
4. Allow the trigger. Since December 2, 2026, GitHub blocks
   `pull_request_target` in public repositories by default, and a blocked
   workflow fails at startup without setting the status. In
   [Actions policies](https://github.com/EliKiz/policy-evidence-copilot/settings/actions/rules/28726)
   (Settings → Actions → Policies), keep the active policy that targets only
   `.github/workflows/claude-review.yml` and allows the `pull_request_target`
   and `workflow_dispatch` events. Other workflows stay under the default
   block. This is safe only because the reviewer never checks out or runs pull
   request code.
5. In [Rules](https://github.com/EliKiz/policy-evidence-copilot/settings/rules),
   add a branch ruleset for `master`: require a pull request before merging,
   block force pushes, and require the status checks `Claude approval` (GitHub Actions), `Claude review`,
   `test (3.11)`, `test (3.12)` and `test (3.13)`. Leave the bypass list empty
   so the gate also applies to the maintainer account that Codex uses.

6. In Settings → Actions → General, enable **Allow GitHub Actions to create
   and approve pull requests**. Keep default workflow permissions read-only.

Run the reviewer's tests with the rest of the suite:
`python3 -m unittest discover -s tests -v`.

## Compare Qwen sizes on CPU

Run the Qwen CPU comparison workflow or use its Linux installation steps
and run `python benchmark_qwen.py`. The script downloads the pinned
[1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) and
[7B](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) Q4_K_M weights.
Both models receive the same five reranked passages per question, with an
input digest in each report. The 21 development and 20 held-out questions
are reported separately in `.rag-cache/qwen-*.json`.

Each model runs in a fresh process on the same machine with three CPU
threads, greedy decoding and one untimed warm-up. Latency includes sentence
selection, verification and any full-passage retry. It excludes loading and
shared retrieval. Peak RSS covers the entire answer process, including load
and warm-up. Exact source matches require all and only the labeled sources.
Inspect the returned sentences for missing facts even on a match. A single
pass gives descriptive timings. Quantized results are separate from the
default float32 API evaluation.

### Where model size changed the outcome

In the [three-thread Xeon 8573C run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/50255179058),
7B returned the exact source set on 10 of 16 answerable held-out questions,
compared with 5 for 1.5B. The paired results show which model matched all
and only the expected sources. A refusal on an answerable question counts
as a miss. Questions without evidence are scored separately.

| Answerable questions | Both exact | Only 1.5B | Only 7B | Neither |
|---|---:|---:|---:|---:|
| Development (16) | 3 | 1 | 6 | 6 |
| Held-out (16) | 4 | 1 | 6 | 5 |

On the [held-out questions](data/retrieval_v1/held_out.json), only 7B
matched on `h03`, `h05`, `h09`, `h12`, `h13` and `h14`. For example, on
`h05` both answers covered the renewal order and destruction of the expired
card. The smaller model also included instructions for unrelated scenarios
such as theft. On `h04` only 1.5B answered with the relevant policy for a
pending merchant hold. The 7B verifier rejected its draft. Both models
declined all four held-out and all five development questions without
evidence. These counts measure source selection, not factual completeness.

| Model | Mean across 41 questions | Median | P95 | Peak RSS |
|---|---:|---:|---:|---:|
| 1.5B | 15.65 s | 13.77 s | 23.89 s | 1.91 GiB |
| 7B | 32.97 s | 35.04 s | 49.15 s | 7.64 GiB |

Run `python compare_qwen_reports.py` after the benchmark, or pass the
directory containing both extracted JSON reports as the first argument.
The command checks the shared input digest, pinned models and question
labels before pairing cases by split and ID. Each outcome lists 1.5B first,
then 7B. A mismatch means an answer cited a different source set.
