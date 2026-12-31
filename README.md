# Policy Evidence Copilot

Ask questions about policy documents and get answers made only of exact quotes,
each with its source. When it finds no answer in the documents, it says so.

![A question about a misplaced debit card answered with two quoted sentences and their source](docs/images/answer.png)

## Why

A language model that paraphrases a policy can change its meaning. Here the model
never writes the answer. It picks sentences from the retrieved passages, the
application copies them word for word, and a second check decides whether they
answer the question. If not, the user gets a refusal.

The quotes are always real, but they can be about the wrong rule. On 9 of 60
development questions that the documents do not answer, the Compose model quoted a
similar rule instead of refusing, for example a car loan rule for a mortgage
question. Check that the source is about your product.

## Try it

### Personal workspace with GPT-6 Luna

With the [Python dependencies and Codex CLI](docs/usage.md#personal-workspace-with-gpt-6-luna)
installed, sign in to Codex with ChatGPT and run:

```sh
bash start_luna.sh
```

Open <http://127.0.0.1:8000>. The web workspace and API use GPT-6 Luna.
Search and reranking run on your computer. OpenAI receives the question
and matching excerpts. Use synthetic data only. This mode uses your
subscription limits and is for one person on a trusted machine.

### Local inference with Docker Compose

You need Docker with Compose v2, about 8 GB of memory for Docker and several GB of
disk space. The first start downloads the models. The answer model is a 2.7 GB file.

```sh
docker compose up --build --wait --wait-timeout 900
```

Open <http://127.0.0.1:8000> and try both:

- *I misplaced my debit card at home. Can I turn off spending and switch it back on?*
  is answered with a citation.
- *What monthly fee will I pay for international card purchases?*
  is [refused](docs/images/refusal.png), because no document mentions the fee.

Readers can only ask. To replace the library with your own PDF, Markdown or text files,
[set an editor key](docs/usage.md#readers-and-editors). Some documents can be
[limited to a role](docs/usage.md#documents-for-one-role). Stop with
`docker compose down`.

## How it works

```mermaid
flowchart LR
    A[PDF, Markdown, text] --> B[Chunks with<br/>source locations]
    B --> C[(Vectors)]
    Q[Question] --> D[Vector search<br/>top 20]
    C --> D
    D --> E[Cross-encoder<br/>top 5]
    E --> F[Luna or Qwen selects<br/>sentences]
    F --> G{Do they answer<br/>the question?}
    G -- yes --> H[Exact quotes<br/>with sources]
    G -- no --> I[Refusal]
```

Both modes use MiniLM embeddings, a MiniLM cross-encoder and the same
sentence selection and verification steps. The Luna launcher uses in-memory
search and indexes uploads synchronously. Compose uses Qwen3.5-4B in a
local llama.cpp server, Qdrant for the bundled library and a Redis worker
for uploads. FastAPI serves both the API and the web interface.

## Qwen results in CI

| Questions | Complete answers with the right sources | Unanswerable, correctly refused |
|---|---:|---:|
| Development | 61 or 62 of 73 | 51 of 60 |
| Held-out | 16 of 16 | 4 of 4 |

Measured on 299 synthetic passages with copies, outdated rules and similar
products. Rules past their end date are skipped. The main weakness is visible: when the
documents do not answer a question, the model sometimes quotes a rule that is only similar. CI blocks changes that
make these development results worse. The held-out questions were seen during
development and while the documents were written, so this is a regression check,
not an unbiased benchmark or a quality guarantee. [Evaluation](docs/evaluation.md) covers the
method, retrieval scores and limits.

## More

- [Usage](docs/usage.md): uploads, REST API, command line, running without Docker
- [Evaluation](docs/evaluation.md): measurements and known limits
- [Closed exam](docs/exam.md): a command to measure on questions kept outside the repository
- [Development](docs/development.md): layout, tests and the AI review process

Independent portfolio project using synthetic data only. Developed with AI
assistance. [MIT License](LICENSE).
