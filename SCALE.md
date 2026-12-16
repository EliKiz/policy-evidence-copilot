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
