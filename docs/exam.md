# Closed exam

The development questions are public, and coding agents tune the system against them.
The exam uses other questions, which stay outside the repository. It shows whether an
improvement also holds for questions nobody has worked on.

## Rules

- Keep the exam file outside every folder that a coding agent can read. Do not commit it,
  paste it into a coding session or put its path in `.env`.
- Run the exam before a release and after a large change, such as a new answer model.
  Do not run it for every pull request.
- Never fix a failed exam question directly. Write a similar development question and
  fix that one.
- Replace the questions once they have guided several decisions.

A folder outside the project is a convention, not a lock: an agent that may read the
whole disk can still open the file. An encrypted disk image, opened only for the exam,
closes that gap. The model server sees the questions, so turn off prompt logging there,
for example in LM Studio.

## Compare a new model

One command decides whether a new Claude or GPT model should replace the current one:

```sh
python3 -m evaluation.compare gpt-7-luna
```

1. Both models answer the public development questions three times. If the new model gives a
   false answer or clearly fewer complete answers, it stops here.
2. GPT-6.3 Astra and Claude Opus 5.6 write a new exam of 100 questions, half each. Each checks
   the labels of the other, and disputed questions are dropped. A new exam each time means that
   nobody can tune the system on it. If one of them is compared itself, another model of the
   same vendor writes in its place.
3. Both models take the exam three times. The totals are also shown for each vendor's half,
   because a model may find questions from its own vendor easier.

The rule is fixed before the results are known. The new model must give no false answer in any
run. It then replaces the current one in two cases:

- It gives at least five complete answers more on average. Smaller leads are often chance,
  and even this one is no proof.
- The current model gives the same false answer in two runs, and the new one is not behind on
  complete answers.

Then change `CURRENT` in `evaluation/compare.py`. Totals from two different exams cannot be
compared. "Unreadable" counts answers in a wrong format. The product refuses in that case.

It runs on the maintainer's computer with Python 3.11 or later, Docker, the Codex CLI signed in
with ChatGPT and a token from `claude setup-token`. It uses the limits of both subscriptions.
The exam and the totals are saved in `~/exam`, which only your user can open. After a failure or
Ctrl-C start the command again. It repeats step 1, but confirmed exam questions are kept if the
same two models write the exam. If the exam is already complete, add the `--exam` option that the
command prints to go straight to step 3. A model cannot take an exam that it helped to write.

Turn off model training with both vendors first, see below. Read some of the questions
afterwards: two models can share a mistake.

The rest of this page describes an exam written and run by hand.

## Write the questions

Use a new chat without access to this repository, preferably with a model from another
vendor than the one that wrote the code. Attach `data/retrieval_v2/corpus.json` and send:

```text
You are writing a closed exam for a system that answers questions from bank rules.
The attached JSON holds all rules of a fictional bank. The system may only quote
sentences from it, and it must refuse when the rules do not answer the question.

Write 100 questions in English: 50 that the rules answer and 50 that they do not.

All questions:
- Write as a customer or a branch employee would. Vary length, tone and wording, and do
  not copy phrases from the rules.
- Spread them over many documents and products.
- Do not include personal data.

Questions with an answer:
- Use only passages without "valid_to", "duplicate_of" and "allowed_roles".
- About 10 should need sentences from two different passages.
- If two passages state the same fact, choose another question.
- List every sentence that the answer needs and no other sentence. Copy each one whole
  and word for word, from its first word to its final punctuation mark.

Questions without an answer:
- Stay close to a real rule: ask for an amount, a deadline or a condition that the rule
  leaves out, or for something that only another product has.
- Read all passages first. If one could reasonably count as an answer, even "no" or
  "not decided yet", replace the question.

Return one JSON file and nothing else, in this form. An empty "required" object means
that the documents do not answer the question.

{"questions": [
  {"id": "x01", "question": "...", "required": {"passage id": ["Whole sentence."]}},
  {"id": "x02", "question": "...", "required": {}}
]}
```

Save the file, for example as `~/exam/exam.json`. Then read at least 20 questions, half of
them without an answer, and correct wrong labels. [exam-example.json](exam-example.json)
shows the format. It also serves as a public smoke test in Compose.

The public example keeps a difficult paraphrase (x01) alongside a question
without an answer (x02) and a positive control (x03). With the bundled
MiniLM model, the two copies of the required rule rank 28th and 29th for
x01, outside the 20 candidates sent to the reranker. For x03, the same
rule ranks first. CI lists the x01 miss and requires a correct refusal on
x02 and a complete answer with the right source on x03. These three
questions are separate from both evaluation splits and any private exam.

## Run it

Start the project first, so that its answer model is available. From the repository root:

```sh
POLICY_EXAM_FILE=~/exam/exam.json docker compose run --rm --build exam --check
POLICY_EXAM_FILE=~/exam/exam.json docker compose run --rm --build exam
```

`--check` needs no model. It reports format errors, inexact sentences, outdated or copied
passages and repeated public questions, by question ID only. It cannot tell whether
a label is right.

The exam prints totals, for example `False answers: 3 of 50`, and no question text. Add
`--failed` to list the IDs of failed questions for your own review. Nothing is
saved or sent to Langfuse. The exam uses the model from `POLICY_LLM_URL` and
`POLICY_LLM_MODEL`, like the project itself.

Compare Dense and Reranked scores on the same answerable questions, including
those the model declined to answer. Hit@5 is the share with at least one required
passage in the first five. Recall@5 averages the fraction of required passages
found per question. A copy occupies a slot but counts only once with its original.
“Search found every needed rule” counts questions with full recall after reranking.

### With Claude

Claude Haiku answers the same exam on a Claude subscription. Create a token with
`claude setup-token`, then run:

```sh
POLICY_EXAM_FILE=~/exam/exam.json bash evaluation/exam_claude.sh --runs 3
```

The script asks for the token without showing it, and does not save it. Paste it and press Enter twice. Search runs in a container
without the token. The container with the token has no Python packages, a read-only disk and
no session history. No question or answer is saved. Three runs show how much the answers vary.
Do not let a coding agent work on this computer during the exam: it could look into the containers.

The questions, search, prompts and grading are the same as for the local model. The settings are
not: Claude thinks before it answers and has no short output limit, Claude Code adds a few lines
to each request, and a code block around the output is removed.

The questions do go to Anthropic. Before the first run, turn off the use of your data for
model training in the [privacy settings](https://claude.ai/settings/data-privacy-controls).
Otherwise a later Claude model could learn the exam. Anthropic then
[keeps the data for 30 days](https://code.claude.com/docs/en/data-usage).

The first line contains a fingerprint of the file. Compare two results only when it is
the same.

### With GPT-6 Luna

Use the same exam file and project revision as for Haiku. Start Docker and sign
in to the Codex CLI with ChatGPT on the host. Check that `codex login status`
reports ChatGPT sign-in. The script uses Python 3.11 or later on the host and
the existing Compose search service. No local answer server is needed.

**Before sending any hidden questions**, turn off **Improve the model for
everyone** in ChatGPT on the web under **Settings → Data controls**. This
[training preference also applies to Codex](https://help.openai.com/en/articles/7730893-data-controls-in-chatgpt).
Keep it off throughout the exam to exclude these conversations from model
training. On a managed account, check the workspace policy first.

The questions and retrieved evidence go to OpenAI. The CLI's
[`--ephemeral` flag](https://learn.chatgpt.com/docs/non-interactive-mode)
prevents local session files. Server retention follows the
[applicable account and workspace policies](https://learn.chatgpt.com/docs/auth).
The script cannot set a server deletion date or guarantee zero retention.

```sh
POLICY_EXAM_FILE=~/exam/exam.json bash evaluation/exam_openai.sh --runs 3
```

If the variable is unset, the script prompts for a path in the terminal with
echo off. Paste the path without quotes. To try the public example, use
`POLICY_EXAM_FILE=docs/exam-example.json` from the repository root.

Search runs once. The host checks the exam fingerprint and reuses the ranked
passages for every run. Compare the fingerprint and retrieval scores with
Haiku's before comparing answers. Each selection or evidence check starts a
fresh `codex exec` with `gpt-6-luna` at low effort. The two CLIs add different
instructions around the same selection and verification prompts. The grader
and the handling of malformed replies are shared.

Use synthetic questions, keep the exam file outside the checkout and close
other coding agents during the exam. The CLI runs in an empty temporary
directory with ephemeral sessions,
history off, read-only permissions, and shell, apps and web search disabled.
The script prints totals and optionally failed IDs with `--failed`. It keeps
the ChatGPT login on the host and rejects API key sign-in.

Each question can use several calls against the subscription's usage limits.
A CLI failure interrupts the exam. Only completed runs count. If you finish
two runs before an interruption, use `--runs 1` with the same file and revision
to collect the last result.
