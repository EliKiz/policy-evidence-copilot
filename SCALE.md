# Vector search at scale

Use the **Vector search at scale** workflow to run three isolated CPU jobs.
Each job starts a disposable Qdrant v1.14.1 container on loopback, then
embeds 1,000, 10,000 or 100,000 texts with the pinned 384-dimensional MiniLM.
The first 30 are Riverglass policies. The rest are seeded, short site rules
about unrelated services that share vocabulary with the policies. Larger
corpora extend smaller ones. Only the original policies carry relevance
labels. This tests retrieval under distractors, not generalization to a
large collection of individually annotated policies.

## Protocol

- Upload the vectors once. Record Docker memory before and after indexing.
  Wait for green status and full indexed coverage. Use M=16, ef_construct=100
  and a 10 KB full-scan threshold. Compare exact Qdrant on the same collection
  with HNSW using search ef values of 64 and 256.
- Run the application Python loop and a single-threaded NumPy float32
  matrix scan with partial top-k selection. All methods return 20 IDs.
  They share the same precomputed embeddings. Python renormalizes in
  double precision. Near ties can change order between implementations.
- Time a single client with one warm-up per method. Shuffle method order
  for each question. Record 3 passes over 41 questions for each fast
  method and one for the slower Python loop. Report median, mean and
  nearest-rank p95. Include HTTP for Qdrant. Exclude model inference,
  upload, graph construction, reranking and generation.
- Score the first pass. Overlap measures shared IDs with exact Qdrant
  at the same cutoff, including unanswerable queries. Hit@5, Recall@5
  and MRR@5 use only labeled answerable questions, separately for
  development and held-out. Inspect the per-query IDs and raw samples
  in the scale artifacts.
- NumPy bytes and estimated Python object sizes cover vector storage
  alone. Docker stats cover the database container at two instants,
  including overhead. These are neither peak memory nor total API costs.
  Runners can differ, so compare methods within each size. This is a
  sequential latency test. It does not estimate concurrent throughput.

The workflow contains the exact environment and installation commands.
For a local run, use an isolated Docker host with port 6333 free, the
same container name and settings, then run `python benchmark_scale.py 1000`
(or 10000 or 100000). Start a fresh database for each size. The script
creates and removes its own uniquely named collection. Results are written
to `scale-<size>.json`. The API's search settings remain unchanged.

## Measured results

[December 16 CPU run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/49736646361) using [6267db91](https://github.com/EliKiz/policy-evidence-copilot/tree/6267db914e4fedecdbf74ab4d1e9a6cf30199901). Each size used a different runner. Compare methods **within each size**.
The measured times cover one top-20 lookup from a precomputed query vector.

| Passages | Method | Median ms | p95 ms | Top-5 overlap | Top-20 overlap | Dev hits | Held-out hits |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,000 | Python | 20.157 | 20.809 | 100.00% | 100.00% | 15/16 | 16/16 |
| 1,000 | NumPy | 0.101 | 0.211 | 100.00% | 100.00% | 15/16 | 16/16 |
| 1,000 | Qdrant exact | 0.970 | 1.514 | 100.00% | 100.00% | 15/16 | 16/16 |
| 1,000 | HNSW ef=64 | 0.946 | 1.361 | 96.59% | 98.90% | 15/16 | 14/16 |
| 1,000 | HNSW ef=256 | 1.024 | 1.456 | 100.00% | 99.88% | 15/16 | 16/16 |
| 10,000 | Python | 266.546 | 414.046 | 100.00% | 100.00% | 15/16 | 16/16 |
| 10,000 | NumPy | 1.310 | 1.391 | 100.00% | 100.00% | 15/16 | 16/16 |
| 10,000 | Qdrant exact | 1.582 | 2.267 | 100.00% | 100.00% | 15/16 | 16/16 |
| 10,000 | HNSW ef=64 | 1.176 | 1.864 | 44.88% | 67.68% | 4/16 | 4/16 |
| 10,000 | HNSW ef=256 | 1.360 | 2.105 | 79.02% | 88.90% | 10/16 | 11/16 |
| 100,000 | Python | 2989.766 | 3233.411 | 100.00% | 100.00% | 15/16 | 16/16 |
| 100,000 | NumPy | 12.191 | 12.643 | 100.00% | 100.00% | 15/16 | 16/16 |
| 100,000 | Qdrant exact | 7.151 | 7.616 | 100.00% | 100.00% | 15/16 | 16/16 |
| 100,000 | HNSW ef=64 | 1.525 | 1.955 | 22.93% | 40.00% | 0/16 | 1/16 |
| 100,000 | HNSW ef=256 | 1.764 | 2.264 | 34.15% | 56.59% | 2/16 | 2/16 |

Overlap is the mean fraction of IDs shared with exact Qdrant over all 41 questions.
Hits count questions with at least one relevant result in the first five.
Each split has 16 answerable questions. The nine remaining questions contribute
to latency and overlap only.

### Memory and graph construction

| Passages | CPU | Vector matrix MiB | Python vectors MiB (est.) | Qdrant before / after | Build wait |
|---:|---|---:|---:|---|---:|
| [1,000](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/49736646361/job/153215225456) | Intel(R) Xeon(R) 6975P-C | 1.46 | 11.77 | 71.31MiB / 91.95MiB | 2 s |
| [10,000](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/49736646361/job/153215225738) | AMD EPYC 9V74 80-Core Processor | 14.65 | 117.65 | 171.2MiB / 111.8MiB | 2.03 s |
| [100,000](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/49736646361/job/153215225748) | AMD EPYC 9V74 80-Core Processor | 146.48 | 1176.45 | 246.3MiB / 147.8MiB | 8.01 s |

Qdrant figures include the whole database container. A lower reading after
indexing can reflect transient upload buffers being released. Subtracting the
two readings would not measure the graph's size. The application currently
retains local vectors when using Qdrant. Its total memory use is higher than
the database figure alone. Graph build wait excludes upload and has a
two-second polling interval.

### Choosing a search method

- For a small, static corpus in one process, start with a NumPy scan.
  At 1k and 10k it had the lowest median among exact methods. The current
  Python implementation is useful as a reference but took almost three
  seconds at 100k. NumPy is a benchmark baseline only.
- At 100k, exact Qdrant took 7.151 ms compared with 12.191 ms for NumPy.
  Both returned all 16 held-out hits. Keep the existing exact Compose
  configuration for this workload. These three sizes do not establish a
  universal crossover point.
- HNSW explores a subset of the graph. Increasing the search budget
  from 64 to 256 helped, but at 100k only two of the 16 held-out questions
  had a relevant result even among the first 20 candidates at ef=256.
  Reranking cannot recover missing candidates. The 30 policies form a
  tiny minority among highly repetitive site rules, and this run used
  one graph build per size. Test more varied corpora, insertion orders
  and graph settings before applying these results to another workload.

[Download the summary CSV](scale-results.csv) for mean latency, overlap,
Hit@5, Recall@5, MRR@5 and candidate recall by split. Scores are fractions.
