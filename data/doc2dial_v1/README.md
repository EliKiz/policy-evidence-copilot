# Doc2Dial retrieval benchmark

Real public service pages with questions written by crowd workers, used to test
retrieval beyond the synthetic Riverglass policies.

- **Pages:** 466 documents from four US public service domains (New York State
  DMV, Social Security, Veterans Affairs, Federal Student Aid), split into 5,113
  passages by this project's own `ingest.py`.
- **Questions:** 104 development and 95 held-out. The wording is unedited,
  including typos. 24 development and 16 held-out questions have no answer in
  the corpus.

The dataset itself is not stored here. This directory holds the selection, and
`build_public_benchmark.py` creates the passages and labels from the original
archive.

## Build

```sh
mkdir -p .rag-cache
curl -fL -o .rag-cache/doc2dial.zip https://doc2dial.github.io/file/doc2dial_v1.0.1.zip
python build_public_benchmark.py .rag-cache/doc2dial.zip
```

The script checks the archive's SHA-256 and writes to `.rag-cache/doc2dial_v1`.

## Source and license

[Doc2Dial v1.0.1](https://doc2dial.github.io) by Song Feng, Hui Wan, Chulaka
Gunasekara, Siva Patel, Sachindra Joshi and Luis Lastras
([paper](https://www.aclweb.org/anthology/2020.emnlp-main.652)). The authors'
[dataset card](https://huggingface.co/datasets/IBM/doc2dial) lists CC BY 3.0.

Changes made by the script: pages split into passages, 22 pages left out, 199
questions selected, line breaks removed from questions. Credit the authors if
you share the generated files.

## How questions were chosen

One standalone candidate was drawn at random from each page. With AI assistance,
questions that depend on the preceding dialogue or have no usable answer were
removed. Each answerable question comes from a different page, and development
and held-out questions never share a page.

For unanswerable questions, 22 whole pages were left out of the corpus and
questions about them kept. Text searches over the remaining passages were used
to drop candidates answered elsewhere. These questions come from a few pages, so
they are less independent than their number suggests.

## Labels

A passage is relevant when it holds at least half of an answer span annotated by
the dataset authors, or a copy of a span of 40 or more characters. Another page
can answer a question in different words without being labeled. Scores are
therefore conservative, and Hit@5 and MRR@5 are more meaningful than Recall@5.
The pages date from around 2020 and must not be used as current advice.
