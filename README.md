# Policy Evidence Copilot

Ask questions about policy documents and get answers made only of exact quotes,
each with its source. When the documents do not contain the answer, it says so.

![A question about a misplaced debit card answered with two quoted sentences and their source](docs/images/answer.png)

## Why

A language model that paraphrases a policy can change its meaning. Here the model
never writes the answer. It picks sentences from the retrieved passages, the
application copies them word for word, and a second check decides whether they
answer the question. If not, the user gets a refusal instead of a guess.

## Try it

You need Docker with Compose v2 and several GB of disk space. The answer model
alone takes about 6 GB of memory. The first start downloads the models.

```sh
docker compose up --build --wait --wait-timeout 900
```

Open <http://127.0.0.1:8000> and try both:

- *I misplaced my debit card at home. Can I turn off spending and switch it back on?*
  is answered with a citation.
- *What monthly fee will I pay for international card purchases?*
  is [refused](docs/images/refusal.png), because no document mentions the fee.

You can also upload your own PDF, Markdown or text files. Stop with
`docker compose down`.

## How it works

```mermaid
flowchart LR
    A[PDF, Markdown, text] --> B[Chunks with<br/>source locations]
    B --> C[(Vectors)]
    Q[Question] --> D[Vector search<br/>top 20]
    C --> D
    D --> E[Cross-encoder<br/>top 5]
    E --> F[Qwen selects<br/>sentences]
    F --> G{Do they answer<br/>the question?}
    G -- yes --> H[Exact quotes<br/>with sources]
    G -- no --> I[Refusal]
```

Everything runs locally on CPU: MiniLM embeddings, a MiniLM cross-encoder and
Qwen2.5-1.5B-Instruct. FastAPI serves the API and web interface, Qdrant searches
the bundled library, and a Redis worker indexes uploads in the background.

## Results

| Questions | Answered with the right sources | Unanswerable, correctly refused |
|---|---:|---:|
| Development | 13 of 16 | 5 of 5 |
| Held-out | 12 of 16 | 4 of 4 |

The set is small and synthetic, and the held-out questions have been inspected
during development, so read this as a regression check rather than a
quality guarantee. [Evaluation](docs/evaluation.md) covers the method, retrieval
scores and limits.

## More

- [Usage](docs/usage.md): uploads, REST API, command line, running without Docker
- [Evaluation](docs/evaluation.md): measurements and known limits
- [Development](docs/development.md): layout, tests and the AI review process

Independent portfolio project using synthetic data only. Developed with AI
assistance. [MIT License](LICENSE).
