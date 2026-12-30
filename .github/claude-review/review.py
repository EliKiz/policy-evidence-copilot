#!/usr/bin/env python3
"""Independent Claude review for pull requests.

The workflow runs this script from the default branch, under
pull_request_target or workflow_dispatch, so a pull request cannot change its
own reviewer. Pull request content is fetched through the GitHub API and is
only ever handled as data: nothing from the pull request is checked out,
imported or executed. Never print pull request content to the job log either,
because the runner parses workflow commands from stdout.

Subcommands:
  prepare  Build the model input, record the attempt and set a pending status.
  publish  Apply the model's review to the review threads, update the summary
           comment and set the final commit status.
  publish-second
           Post the second model's findings as one advisory comment.

Environment: GH_TOKEN, GITHUB_REPOSITORY, GITHUB_REPOSITORY_OWNER,
GITHUB_EVENT_NAME, PR_NUMBER, and for prepare EVENT_HEAD_SHA,
TRIGGERING_ACTOR, CLAUDE_CONFIGURED, OPENAI_CONFIGURED, REVIEW_MODEL,
OUTSIDER_DAILY_LIMIT; for publish HEAD_SHA; for publish-second HEAD_SHA and
SECOND_MODEL.
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import datetime as dt
import difflib
import html
import json
import os
from pathlib import Path
import re
import secrets
import sys
import time
from typing import Callable, Iterable
import urllib.error
import urllib.parse
import urllib.request

STATUS_CONTEXT = "Claude review"
APPROVAL_CONTEXT = "Claude approval"
APPROVAL_MARKER = "<!-- claude-code-verdict -->"
SUMMARY_MARKER = "<!-- claude-diff-review -->"
SECOND_MARKER = "<!-- second-opinion-review -->"
INLINE_REVIEW_MARKER = "<!-- claude-inline-review -->"
# Reviews posted by earlier versions of this workflow, before findings carried a severity.
LEGACY_REVIEW_MARKERS = (INLINE_REVIEW_MARKER, APPROVAL_MARKER)
STATE_RE = re.compile(r"<!-- claude-review-state:([A-Za-z0-9+/=]*) -->")
FINDING_RE = re.compile(r"\A<!-- claude-finding severity=(blocking|important) -->\s*")
LABEL_RE = re.compile(r"\A\*\*(?:Blocking|Important):\*\*\s*")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
# Images shown in the documentation. The model cannot see them, so they are named in the summary for a person.
DOC_IMAGE_RE = re.compile(r"docs/images/[^/]+\.(?:png|jpe?g|gif|webp)", re.I)
EMPTY_BLOB = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
SUMMARY_AUTHOR = "github-actions[bot]"
BOT_LOGINS = frozenset({"github-actions", "github-actions[bot]"})
TRUSTED_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR"})
MAINTAINER_PERMISSIONS = frozenset({"admin", "maintain", "write"})
SEVERITIES = ("blocking", "important")
PRIOR_STATUSES = ("open", "fixed", "withdrawn")
ACTIVE_STATES = ("open", "reopen")
DEFAULT_MODEL = "claude-opus-5-6"
DEFAULT_OUTSIDER_DAILY_LIMIT = 5

MAX_FILES = 3000
MAX_DIFF_BYTES = 96_000
# Full text of the changed files. With the numbered diff this keeps the prompt
# near 110k tokens at most, inside the model's 200k-token context window.
MAX_CONTEXT_BYTES = 240_000
CONTEXT_LINE_OVERHEAD = 9  # the "L1234 | " prefix on each numbered line
# A file too large for the remaining budget is shown around its changes, with
# this many lines above and below each shown diff line, or the smaller margin.
EXCERPT_MARGINS = (80, 25)
# Files whose patch GitHub omits or truncates are diffed from their contents.
MAX_REBUILD_FILE_BYTES = 1_000_000
MAX_DESCRIPTION_CHARS = 3_000
MAX_PRIOR = 30
MAX_REPLIES = 5
MAX_REPLY_CHARS = 800
MAX_FINDINGS = 5
MAX_SUMMARY_CHARS = 1_500
MAX_BODY_CHARS = 1_500
MAX_NOTE_CHARS = 400
MAX_STATE_CALLS = 50

HERE = Path(__file__).resolve().parent


class GitHubError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"GitHub API error {status}: {message}")
        self.status = status


class Stop(Exception):
    """Ends a run before the model call with an error status and a note in the summary."""

    def __init__(self, description: str, note: str):
        super().__init__(description)
        self.description = description
        self.note = note


# --------------------------------------------------------------------------
# Text helpers


def clip(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def plain(text: str) -> str:
    """Render untrusted text inert in GitHub Markdown.

    The result is one line with no mentions, autolinks, HTML or Markdown
    structure, so model output cannot notify people or hide content.
    """
    text = " ".join(str(text).split())
    text = text.replace("@", "@​").replace("://", ":​//").replace("www.", "www.​")
    return re.sub(r"([\\`*_\[\]~|])", r"\\\1", html.escape(text, quote=False))


def unplain(text: str) -> str:
    """Reverse plain() for text the bot posted earlier, for prompts and quotes."""
    text = re.sub(r"\\([\\`*_\[\]~|])", r"\1", str(text))
    return html.unescape(text).replace("​", "")


def plural(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def encode_state(state: dict) -> str:
    data = json.dumps(state, sort_keys=True, separators=(",", ":"))
    return f"<!-- claude-review-state:{base64.b64encode(data.encode()).decode()} -->"


def decode_state(body: str | None) -> dict:
    match = STATE_RE.search(body or "")
    if not match:
        return {}
    try:
        value = json.loads(base64.b64decode(match.group(1), validate=True))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


# --------------------------------------------------------------------------
# Numbered diff


@dataclasses.dataclass
class Diff:
    text: str
    anchors: dict[str, list[int]]  # path -> new-side lines visible in the diff
    paths: list[str]  # files shown in the diff
    unreviewable: list[str]  # changed files without a complete text patch
    unchanged: list[str]  # renames and mode changes without text changes
    rebuilt: list[str] = dataclasses.field(default_factory=list)  # diffs computed from file contents
    images: list[str] = dataclasses.field(default_factory=list)  # documentation images, not inspected


def patch_is_complete(file: dict) -> bool:
    """GitHub omits the patch of large files and truncates long ones without saying so."""
    patch = file.get("patch")
    if not patch:
        return False
    rows = patch.split("\n")
    return (sum(row.startswith("+") for row in rows) == file.get("additions")
            and sum(row.startswith("-") for row in rows) == file.get("deletions"))


def is_doc_image(file: dict) -> bool:
    names = (file["filename"], file.get("previous_filename") or file["filename"])
    return not file.get("changes") and all(DOC_IMAGE_RE.fullmatch(name) for name in names)


def is_unchanged(file: dict) -> bool:
    """GitHub reports zero changes for binary files too, so identical or empty content must be shown."""
    if file.get("changes"):
        return False
    return bool(file.get("identical")) or (
        file.get("status") in ("added", "removed") and file.get("sha") == EMPTY_BLOB)


def number_diff(files: Iterable[dict]) -> Diff:
    lines: list[str] = []
    anchors: dict[str, list[int]] = {}
    paths: list[str] = []
    unreviewable: list[str] = []
    unchanged: list[str] = []
    rebuilt: list[str] = []
    images: list[str] = []
    for file in files:
        path = file["filename"]
        patch = file.get("patch")
        if not patch:
            if is_doc_image(file):
                images.append(path)
            elif is_unchanged(file):
                unchanged.append(path)
                if file.get("status") == "renamed" and file.get("previous_filename"):
                    old = json.dumps(file["previous_filename"], ensure_ascii=False)
                    lines.append(f"FILE {json.dumps(path, ensure_ascii=False)} (renamed from {old}, identical text)")
                    paths.append(path)
            else:
                unreviewable.append(path)
            continue
        if not patch_is_complete(file):
            unreviewable.append(path)
            continue
        rows = patch.split("\n")
        added, removed = file["additions"], file["deletions"]
        header = f"FILE {json.dumps(path, ensure_ascii=False)} ({file.get('status', 'modified')}, +{added} -{removed})"
        if file.get("previous_filename"):
            header += f", renamed from {json.dumps(file['previous_filename'], ensure_ascii=False)}"
        lines.append(header)
        visible: list[int] = []
        number = None
        for row in rows:
            hunk = HUNK_RE.match(row)
            if hunk:
                number = int(hunk.group(1))
                lines.append(row)
            elif number is not None and row[:1] in ("+", " "):
                lines.append(f"{row[0]} L{number} | {row[1:]}")
                visible.append(number)
                number += 1
            else:
                # Removed lines and "\ No newline at end of file" have no new-side number.
                lines.append(row)
        lines.append("")
        paths.append(path)
        if file.get("rebuilt"):
            rebuilt.append(path)
        if visible:
            anchors[path] = visible
    return Diff("\n".join(lines), anchors, paths, unreviewable, unchanged, rebuilt, images)


def text_lines(text: str) -> list[str]:
    """Lines as git counts them: split on newlines, without the empty piece after a final newline."""
    rows = text.split("\n")
    if rows and rows[-1] == "":
        rows.pop()
    return rows


def rebuild_patch(file: dict, old: str, new: str) -> dict | None:
    """A copy of a GitHub file entry with a unified diff computed from both versions of the file."""
    rows = list(difflib.unified_diff(text_lines(old), text_lines(new), n=3, lineterm=""))[2:]
    if not rows:
        return None
    return {**file, "patch": "\n".join(rows), "rebuilt": True,
            "additions": sum(row.startswith("+") for row in rows),
            "deletions": sum(row.startswith("-") for row in rows)}


def excerpt_ranges(lines: Iterable[int], total: int, margin: int) -> list[tuple[int, int]]:
    """Merged 1-based line ranges that cover each given line with margin lines on both sides."""
    ranges: list[tuple[int, int]] = []
    for line in sorted(set(lines)):
        start, end = max(1, line - margin), min(total, line + margin)
        if start > end:
            continue
        if ranges and start <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
        else:
            ranges.append((start, end))
    return ranges


# --------------------------------------------------------------------------
# Review threads


THREADS_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 50, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id isResolved isOutdated path line
          resolvedBy { login }
          comments(first: 20) {
            nodes { databaseId url body author { login } pullRequestReview { body } }
          }
        }
      }
    }
  }
}
"""
RESOLVE_MUTATION = "mutation($id: ID!) { resolveReviewThread(input: {threadId: $id}) { thread { id } } }"
UNRESOLVE_MUTATION = "mutation($id: ID!) { unresolveReviewThread(input: {threadId: $id}) { thread { id } } }"


@dataclasses.dataclass
class Thread:
    id: str
    path: str
    line: int | None
    outdated: bool
    resolved: bool
    resolved_by: str
    severity: str
    text: str  # the finding, as posted (Markdown-escaped)
    raw_body: str  # the first comment exactly as posted
    url: str
    comment_id: int
    replies: list[tuple[str, str]]


def parse_threads(nodes: Iterable[dict]) -> list[Thread]:
    """Keep the threads this reviewer opened, including ones from before severities."""
    threads = []
    for node in nodes:
        comments = (node.get("comments") or {}).get("nodes") or []
        if not comments:
            continue
        first = comments[0]
        if ((first.get("author") or {}).get("login") or "") not in BOT_LOGINS:
            continue
        body = first.get("body") or ""
        match = FINDING_RE.match(body)
        if match:
            severity, text = match.group(1), body[match.end():]
        elif ((first.get("pullRequestReview") or {}).get("body") or "").startswith(LEGACY_REVIEW_MARKERS):
            severity, text = "important", body  # posted before severities existed
        else:
            continue
        threads.append(Thread(
            id=node["id"],
            path=node.get("path") or "",
            line=node.get("line"),
            outdated=bool(node.get("isOutdated")),
            resolved=bool(node.get("isResolved")),
            resolved_by=((node.get("resolvedBy") or {}).get("login") or ""),
            severity=severity,
            text=LABEL_RE.sub("", text.strip()),
            raw_body=body,
            url=first.get("url") or "",
            comment_id=int(first.get("databaseId") or 0),
            replies=[
                (((c.get("author") or {}).get("login") or "ghost"), c.get("body") or "")
                for c in comments[1:]
            ],
        ))
    return threads


def thread_state(thread: Thread, is_maintainer: Callable[[str], bool]) -> str:
    """open, reopen (resolved by someone who cannot dismiss it), closed or dismissed."""
    if not thread.resolved:
        return "open"
    if thread.resolved_by in BOT_LOGINS:
        return "closed"
    if thread.resolved_by and is_maintainer(thread.resolved_by):
        return "dismissed"
    # Any open finding prevents approval, so only a maintainer can dismiss one, whatever its severity.
    return "reopen"


def select_priors(threads: list[Thread], is_maintainer) -> list[tuple[str, Thread, str]]:
    active, settled = [], []
    for thread in threads:
        state = thread_state(thread, is_maintainer)
        (active if state in ACTIVE_STATES else settled).append((thread, state))
    chosen = active[:MAX_PRIOR] + settled[: max(0, MAX_PRIOR - len(active))]
    return [(f"P{index}", thread, state) for index, (thread, state) in enumerate(chosen, 1)]


# --------------------------------------------------------------------------
# Prompt


STATE_TEXT = {
    "open": "open",
    "reopen": "open (the author resolved it, but only a maintainer can dismiss a finding)",
    "closed": "closed by an earlier review as fixed or withdrawn",
    "dismissed": "dismissed by a maintainer",
}


def render_priors(priors: list[tuple[str, Thread, str]]) -> str:
    blocks = []
    for pid, thread, state in priors:
        where = thread.path or "general"
        if thread.line:
            where += f" line {thread.line}"
        if thread.outdated:
            where += " (outdated: the code changed since)"
        lines = [f"{pid} · {thread.severity} · {STATE_TEXT[state]} · {where}", f"Finding: {unplain(thread.text)}"]
        replies = thread.replies[-MAX_REPLIES:]
        if replies:
            lines.append("Replies:")
            lines += [f"- {login}: {' '.join(clip(body, MAX_REPLY_CHARS).split())}" for login, body in replies]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_context(context: list[tuple]) -> str:
    """Each entry is (path, text) for a whole file or (path, text, ranges) for excerpts of it."""
    blocks = []
    for path, text, *rest in context:
        rows = text.split("\n")
        header = f"FILE {json.dumps(path, ensure_ascii=False)}"
        if not rest:
            numbered = [f"L{index} | {line}" for index, line in enumerate(rows, 1)]
        else:
            header += f" (excerpts around the changes, {plural(len(rows), 'line')} in the file)"
            numbered, shown_to = [], 0
            for start, end in rest[0]:
                if start > shown_to + 1:
                    numbered.append(f"... lines {shown_to + 1}-{start - 1} not shown ...")
                numbered += [f"L{index} | {rows[index - 1]}" for index in range(start, end + 1)]
                shown_to = end
            if shown_to < len(rows):
                numbered.append(f"... lines {shown_to + 1}-{len(rows)} not shown ...")
        blocks.append(header + "\n" + "\n".join(numbered))
    return "\n\n".join(blocks)


def render_limits(diff: Diff, skipped_context: list[str], excerpted: Iterable[str] = ()) -> str:
    notes = ["Nothing from this pull request was executed. You see text only."]
    if diff.unreviewable:
        notes.append("GitHub returned no complete text patch for these changed files, so they are not shown: "
                     + ", ".join(json.dumps(p, ensure_ascii=False) for p in diff.unreviewable))
    if diff.rebuilt:
        notes.append("GitHub returned no complete patch for these files, so their diff was computed from the "
                     "file contents at the merge base and the head commit: "
                     + ", ".join(json.dumps(p, ensure_ascii=False) for p in diff.rebuilt))
    if diff.images:
        notes.append("Changed documentation images, which you cannot see and a person checks: "
                     + ", ".join(json.dumps(p, ensure_ascii=False) for p in diff.images))
    if diff.unchanged:
        notes.append("Renamed or mode-only changes without text changes: "
                     + ", ".join(json.dumps(p, ensure_ascii=False) for p in diff.unchanged))
    excerpted = list(excerpted)
    if excerpted:
        notes.append("Too large to include whole, so only the code around each change is included for: "
                     + ", ".join(excerpted))
    if skipped_context:
        notes.append("Full text not included for: " + ", ".join(skipped_context))
    return "\n".join(notes)


def build_prompt(*, repo: str, pr: dict, diff: Diff, context, skipped_context, priors, rules: str,
                 boundary: str, excerpted: Iterable[str] = ()) -> str:
    def block(name: str, content: str, trust: str = "untrusted") -> str:
        return f"<<{name} {trust} {boundary}>>\n{content.rstrip()}\n<<end {name} {boundary}>>"

    description = f"Title: {pr.get('title') or ''}\n\n{pr.get('body') or ''}"
    return "\n\n".join([
        f"Review pull request #{pr['number']} in {repo}.",
        f"Author: {pr['user']['login']} ({pr.get('author_association') or 'NONE'}). "
        f"Base branch: {pr['base']['ref']}. Head commit: {pr['head']['sha']}.",
        block("project_rules", rules, "trusted"),
        block("review_limits", render_limits(diff, skipped_context, excerpted), "trusted"),
        block("pull_request_description", clip(description, MAX_DESCRIPTION_CHARS)),
        block("prior_findings", render_priors(priors) or "None."),
        block("changed_files_at_head", render_context(context) or "None available."),
        block("numbered_diff", diff.text),
    ]) + "\n"


# --------------------------------------------------------------------------
# Model output


@dataclasses.dataclass
class Finding:
    path: str
    line: int
    severity: str
    body: str
    placement: str = "general"  # line, file or general
    downgraded: bool = False

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def parse_review(raw, *, open_ids: set[str], diff_paths: set[str], anchors: dict[str, set[int]]):
    """Validate the model's JSON. Returns (summary, prior statuses, findings)."""
    if not isinstance(raw, dict):
        raise ValueError("Claude returned no structured review.")
    summary = raw.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Claude returned an empty summary.")
    if not isinstance(raw.get("findings"), list) or not isinstance(raw.get("prior"), list):
        raise ValueError("Claude returned an incomplete review.")
    statuses: dict[str, tuple[str, str]] = {}
    for item in raw.get("prior") if isinstance(raw.get("prior"), list) else []:
        if not isinstance(item, dict):
            continue
        pid, status, note = item.get("id"), item.get("status"), item.get("note")
        if pid in open_ids and status in PRIOR_STATUSES and pid not in statuses:
            statuses[pid] = (status, clip(note.strip(), MAX_NOTE_CHARS) if isinstance(note, str) else "")
    findings: list[Finding] = []
    seen = set()
    # Findings that cannot go on their own location are posted on this file. A file
    # with new-side lines still exists at the head commit, so GitHub accepts a
    # file-level comment on it; a deleted file is used only when nothing else changed.
    host = next((p for p in sorted(diff_paths) if anchors.get(p)), min(diff_paths, default=None))
    for item in raw.get("findings") if isinstance(raw.get("findings"), list) else []:
        if len(findings) >= MAX_FINDINGS:
            break
        if not isinstance(item, dict) or not isinstance(item.get("body"), str) or not item["body"].strip():
            continue
        path = item.get("path") if isinstance(item.get("path"), str) else ""
        line = item.get("line")
        line = line if isinstance(line, int) and not isinstance(line, bool) and 0 < line < 10**8 else 0
        severity = item.get("severity") if item.get("severity") in SEVERITIES else "important"
        key = (path, line, " ".join(item["body"].split()))
        if key in seen:
            continue
        seen.add(key)
        finding = Finding(path, line, severity, clip(item["body"].strip(), MAX_BODY_CHARS))
        if line and line in anchors.get(path, ()):
            finding.placement = "line"
        elif path in diff_paths and (anchors.get(path) or path == host):
            finding.placement = "file"
        elif host:
            # A finding about the whole pull request, an unchanged file or a deleted
            # file goes on a thread of the host file: it blocks like any other
            # finding, and a maintainer can dismiss it by resolving that thread.
            where = ("the pull request as a whole" if not path else f"the file {path}" if path in diff_paths
                     else f"the file {path}, which this pull request does not change")
            finding = Finding(host, 0, severity, clip(f"About {where}: {finding.body}", MAX_BODY_CHARS))
            finding.placement = "file"
        elif severity == "blocking":
            # Without a thread nobody could dismiss it, so it cannot gate the merge.
            finding.severity, finding.downgraded = "important", True
        findings.append(finding)
    findings.sort(key=lambda f: SEVERITIES.index(f.severity))
    return clip(summary.strip(), MAX_SUMMARY_CHARS), statuses, findings


def finding_comment(finding: Finding) -> str:
    return (f"<!-- claude-finding severity={finding.severity} -->\n"
            f"**{finding.severity.capitalize()}:** {plain(finding.body)}")


# --------------------------------------------------------------------------
# Verdict and summary


def decide(open_threads: list[Thread], report: dict) -> tuple[str, str]:
    blocking = sum(t.severity == "blocking" for t in open_threads)
    blocking += sum(f.get("severity") == "blocking" for f in report.get("unposted", []))
    unreviewable = report.get("unreviewable", [])
    problems = []
    if blocking:
        problems.append(f"{plural(blocking, 'blocking finding')} open")
    if unreviewable:
        problems.append(f"{plural(len(unreviewable), 'changed file')} not reviewed")
    if problems:
        return "failure", "; ".join(problems)
    other = sum(t.severity != "blocking" for t in open_threads)
    if other or report.get("general") or report.get("unposted") or report.get("has_findings"):
        return "failure", "Claude reported findings. A clean review is required"
    return "success", "No open findings"


def confirmed_approval(ctx, head, review_id):
    if not review_id:
        return False
    reviews = ctx.gh.paginate(f"{ctx.pr_path}/reviews")
    for item in reversed(reviews):
        if item["user"]["login"] != SUMMARY_AUTHOR or item["commit_id"] != head:
            continue
        if item["state"] in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            return (item["state"] == "APPROVED" and item["id"] == review_id
                    and (item.get("body") or "").startswith(APPROVAL_MARKER))
    return False


def finding_line(severity: str, where: str, text: str, url: str = "") -> str:
    line = f"- **{severity.capitalize()}** · {plain(where)} · {plain(clip(text, 220))}"
    return line + (f" ([thread]({url}))" if url.startswith("https://") else "")


def render_summary(*, head: str, model: str, title: str, lead: str, report: dict | None,
                   open_threads: list[Thread], state: dict) -> str:
    parts = [f"{SUMMARY_MARKER}\n### Claude review: {title}", lead]
    if report:
        parts.append(plain(report.get("summary", "")))
        if open_threads:
            items = []
            for thread in sorted(open_threads, key=lambda t: SEVERITIES.index(t.severity)):
                where = thread.path or "general"
                if thread.line:
                    where += f":{thread.line}"
                elif thread.outdated:
                    where += " (outdated)"
                items.append(finding_line(thread.severity, where, unplain(thread.text), thread.url))
            parts.append("**Open findings**\n" + "\n".join(items))
        changes = report.get("round", {})
        counts = [plural(changes[key], f"{key} finding") for key in ("fixed", "withdrawn", "reopened")
                  if changes.get(key)]
        if counts:
            parts.append("**This review:** " + ", ".join(counts) + ".")
        for item in changes.get("withdrawn_blocking", []):
            parts.append(finding_line("withdrawn blocking", item.get("path") or "general", item.get("note") or ""))
        if report.get("general"):
            items = [finding_line(f["severity"], "general", f["body"]) + (
                " (reported as blocking without a changed file to attach it to)" if f.get("downgraded") else "")
                for f in report["general"]]
            parts.append("**Not tied to a changed file**\n" + "\n".join(items))
        if report.get("unposted"):
            items = [finding_line(f["severity"], f"{f['path']}:{f['line']}" if f["line"] else f["path"], f["body"])
                     for f in report["unposted"]]
            parts.append("**GitHub rejected these locations**\n" + "\n".join(items))
        if report.get("unreviewable"):
            parts.append("**Not reviewed:** " + ", ".join(plain(p) for p in report["unreviewable"])
                         + ". GitHub returned no complete text patch, so a maintainer must review these files.")
        if report.get("images"):
            parts.append("**Images not inspected:** " + ", ".join(plain(p) for p in report["images"])
                         + ". The review is text-only, so a person should look at them before merging.")
    parts.append("<sub>Maintainers: to dismiss a finding, resolve its thread, then run this workflow manually with "
                 "the pull request number for a fresh review. A plain re-run only refreshes the verdict and cannot "
                 "approve a commit whose review had findings.</sub>")
    return "\n\n".join(p for p in parts if p) + "\n" + encode_state(state)


# --------------------------------------------------------------------------
# GitHub access


class GitHub:
    def __init__(self, token: str, api_url: str, graphql_url: str):
        self.token = token
        self.api_url = api_url.rstrip("/")
        self.graphql_url = graphql_url

    def _request(self, method: str, path: str, body=None, accept: str = "application/vnd.github+json") -> bytes:
        url = path if path.startswith("https://") else f"{self.api_url}/{path.lstrip('/')}"
        data = None if body is None else json.dumps(body).encode()
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "claude-review-workflow",
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        attempts = 3 if method == "GET" else 1
        for attempt in range(attempts):
            request = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                if error.code >= 500 and attempt + 1 < attempts:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise GitHubError(error.code, error.read(300).decode("utf-8", "replace")) from None
            except urllib.error.URLError as error:
                if attempt + 1 < attempts:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise GitHubError(0, str(error.reason)) from None
        raise AssertionError("unreachable")

    def get(self, path: str):
        return json.loads(self._request("GET", path))

    def raw(self, path: str) -> bytes:
        return self._request("GET", path, accept="application/vnd.github.raw+json")

    def paginate(self, path: str, max_pages: int = 50) -> list:
        items = []
        separator = "&" if "?" in path else "?"
        for page in range(1, max_pages + 1):
            batch = self.get(f"{path}{separator}per_page=100&page={page}")
            items.extend(batch)
            if len(batch) < 100:
                return items
        raise GitHubError(0, "too many result pages")

    def post(self, path: str, body: dict):
        return json.loads(self._request("POST", path, body) or b"null")

    def patch(self, path: str, body: dict):
        return json.loads(self._request("PATCH", path, body) or b"null")

    def graphql(self, query: str, variables: dict) -> dict:
        result = json.loads(self._request("POST", self.graphql_url, {"query": query, "variables": variables}))
        if result.get("errors"):
            raise GitHubError(200, "; ".join(f"{e.get('type') or 'ERROR'}: {e.get('message', '')}"
                                             for e in result["errors"])[:300])
        return result["data"]


@dataclasses.dataclass
class Context:
    gh: GitHub
    repo: str
    owner: str
    number: int
    run_url: str
    _maintainers: dict = dataclasses.field(default_factory=dict)

    @property
    def pr_path(self) -> str:
        return f"repos/{self.repo}/pulls/{self.number}"

    def is_maintainer(self, login: str) -> bool:
        if not login or login in BOT_LOGINS:
            return False
        if login.lower() == self.owner.lower():
            return True
        if login not in self._maintainers:
            try:
                answer = self.gh.get(f"repos/{self.repo}/collaborators/{urllib.parse.quote(login)}/permission")
                allowed = (answer.get("permission") in MAINTAINER_PERMISSIONS
                           or answer.get("role_name") in MAINTAINER_PERMISSIONS)
            except GitHubError:
                allowed = False
            self._maintainers[login] = allowed
        return self._maintainers[login]

    def fetch_threads(self) -> list[Thread]:
        owner, name = self.repo.split("/", 1)
        nodes, cursor = [], None
        for _ in range(20):
            data = self.gh.graphql(THREADS_QUERY, {"owner": owner, "name": name, "number": self.number,
                                                   "cursor": cursor})
            connection = data["repository"]["pullRequest"]["reviewThreads"]
            nodes.extend(connection["nodes"])
            if not connection["pageInfo"]["hasNextPage"]:
                break
            cursor = connection["pageInfo"]["endCursor"]
        return parse_threads(nodes)

    def find_summary(self, marker: str = SUMMARY_MARKER) -> dict | None:
        for comment in self.gh.paginate(f"repos/{self.repo}/issues/{self.number}/comments"):
            if ((comment.get("user") or {}).get("login") == SUMMARY_AUTHOR
                    and (comment.get("body") or "").startswith(marker + "\n")):
                return comment
        return None

    def write_summary(self, existing: dict | None, body: str) -> str:
        if existing:
            return self.gh.patch(f"repos/{self.repo}/issues/comments/{existing['id']}", {"body": body})["html_url"]
        return self.gh.post(f"repos/{self.repo}/issues/{self.number}/comments", {"body": body})["html_url"]

    def set_status(self, sha: str, state: str, description: str, target_url: str = "") -> None:
        body = {"state": state, "context": STATUS_CONTEXT, "description": clip(description, 140)}
        if target_url.startswith("https://"):
            body["target_url"] = target_url
        for context in (APPROVAL_CONTEXT, STATUS_CONTEXT):
            self.gh.post(f"repos/{self.repo}/statuses/{sha}", {**body, "context": context})

    def reply(self, thread: Thread, text: str) -> None:
        self.gh.post(f"{self.pr_path}/comments/{thread.comment_id}/replies", {"body": text})

    def resolve(self, thread: Thread) -> None:
        self.gh.graphql(RESOLVE_MUTATION, {"id": thread.id})

    def unresolve(self, thread: Thread) -> None:
        self.gh.graphql(UNRESOLVE_MUTATION, {"id": thread.id})


def github_from_env() -> GitHub:
    return GitHub(os.environ["GH_TOKEN"], os.environ.get("GITHUB_API_URL", "https://api.github.com"),
                  os.environ.get("GITHUB_GRAPHQL_URL", "https://api.github.com/graphql"))


def context_from_env(number=None) -> Context:
    try:
        number = int(os.environ.get("PR_NUMBER", "") if number is None else number)
    except ValueError:
        raise SystemExit("PR_NUMBER must be a pull request number.") from None
    if number <= 0:
        raise SystemExit("PR_NUMBER must be a pull request number.")
    repo = os.environ["GITHUB_REPOSITORY"]
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    gh = github_from_env()
    return Context(gh, repo, os.environ.get("GITHUB_REPOSITORY_OWNER") or repo.split("/")[0], number,
                   f"{server}/{repo}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}")


def revoke_dismissed(ctx: Context, head: str) -> None:
    """Only invalidate the exact recorded verdict on this head. Never grant an approval."""
    summary = ctx.find_summary()
    state = decode_state(summary and summary.get("body"))
    approval = (state.get("report") or {}).get("approval_id")
    if not approval or state.get("reviewed_sha") != head:
        return
    reviews = ctx.gh.paginate(f"{ctx.pr_path}/reviews")
    if not any(row["id"] == approval and row["commit_id"] == head
               and row["user"]["login"] == SUMMARY_AUTHOR and row["state"] == "DISMISSED"
               for row in reviews):
        return
    # A new review may have started or finished during the scan.
    current = ctx.gh.get(ctx.pr_path)
    if current["state"] != "open" or current["head"]["sha"] != head:
        return
    if (ctx.find_summary() or {}).get("body") != summary["body"]:
        return
    ctx.set_status(head, "failure", "Claude approval was dismissed. Run a fresh review", ctx.run_url)


def reconcile_dismissals() -> None:
    """Re-read the open PRs even when the unprivileged event came from a fork."""
    repo = os.environ["GITHUB_REPOSITORY"]
    gh = github_from_env()
    errors = []
    for pr in gh.paginate(f"repos/{repo}/pulls?state=open"):
        try:
            revoke_dismissed(context_from_env(pr["number"]), pr["head"]["sha"])
        except GitHubError:
            errors.append(pr["number"])
    if errors:
        raise SystemExit(f"Unable to verify approvals for pull requests: {errors}")


def set_outputs(**values: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def log(message: str) -> None:
    # Only fixed text and numbers reach the log; see the module docstring.
    print(message, flush=True)


# --------------------------------------------------------------------------
# prepare


def recent_calls(calls, now: dt.datetime) -> list[str]:
    recent = []
    for value in calls if isinstance(calls, list) else []:
        try:
            moment = dt.datetime.fromisoformat(value)
        except (TypeError, ValueError):
            continue
        if moment.tzinfo is not None and dt.timedelta(0) <= now - moment < dt.timedelta(hours=24):
            recent.append(value)
    return recent[-MAX_STATE_CALLS:]


def outsider_limit_reached(*, association: str, event: str, actor_is_maintainer: bool,
                           recent: list[str], limit: int) -> bool:
    if event == "workflow_dispatch" or association in TRUSTED_ASSOCIATIONS or actor_is_maintainer:
        return False
    return len(recent) >= limit


def review_model() -> str:
    model = (os.environ.get("REVIEW_MODEL") or "").strip() or DEFAULT_MODEL
    if not MODEL_RE.match(model):
        raise SystemExit("The CLAUDE_REVIEW_MODEL variable is not a valid model name.")
    return model


def outsider_daily_limit() -> int:
    value = (os.environ.get("OUTSIDER_DAILY_LIMIT") or "").strip()
    try:
        return max(0, int(value)) if value else DEFAULT_OUTSIDER_DAILY_LIMIT
    except ValueError:
        raise SystemExit("The CLAUDE_REVIEW_OUTSIDER_DAILY_LIMIT variable must be a whole number.") from None


def read_text(ctx: Context, path: str, ref: str, limit: int | None = None) -> str:
    """A file's text at ref. Raises GitHubError, or ValueError for large or non-UTF-8 files."""
    data = ctx.gh.raw(f"repos/{ctx.repo}/contents/{urllib.parse.quote(path)}?ref={ref}")
    if limit is not None and len(data) > limit:
        raise ValueError("file too large")
    return data.decode("utf-8")


def rebuild_missing_patches(ctx: Context, pr: dict, files: list[dict], diff: Diff) -> list[dict]:
    """Diff the files whose patch GitHub omitted or truncated, while the numbered diff stays in its limit."""
    missing = set(diff.unreviewable)
    if not missing:
        return files
    head = pr["head"]["sha"]
    try:
        # The pull request diff is against the merge base, not the current tip of the base branch.
        base = ctx.gh.get(f"repos/{ctx.repo}/compare/{pr['base']['sha']}...{head}")["merge_base_commit"]["sha"]
    except (GitHubError, KeyError, TypeError):
        return files
    result, size = list(files), len(diff.text.encode())
    for index, file in enumerate(files):
        if file["filename"] not in missing or file.get("status") not in ("added", "modified", "renamed",
                                                                          "changed", "removed"):
            continue
        try:
            if not file.get("changes") and file["status"] not in ("added", "removed"):
                # A rename or mode change, unless the contents differ: then the file is binary.
                before, after = (ctx.gh.raw(f"repos/{ctx.repo}/contents/{urllib.parse.quote(path)}?ref={ref}")
                                 for path, ref in ((file.get("previous_filename") or file["filename"], base),
                                                   (file["filename"], head)))
                if before == after:
                    if file["status"] == "renamed":
                        if not file.get("previous_filename") or len(after) > MAX_REBUILD_FILE_BYTES or b"\x00" in after:
                            continue
                        after.decode("utf-8")  # A binary rename stays unreviewable.
                    result[index] = {**file, "identical": True}
                continue
            old = "" if file["status"] == "added" else read_text(
                ctx, file.get("previous_filename") or file["filename"], base, MAX_REBUILD_FILE_BYTES)
            new = "" if file["status"] == "removed" else read_text(
                ctx, file["filename"], head, MAX_REBUILD_FILE_BYTES)
        except (GitHubError, ValueError):
            continue  # binary, too large or unavailable: stays unreviewed and fails the gate
        rebuilt = rebuild_patch(file, old, new)
        if rebuilt is None:
            continue
        extra = len(number_diff([rebuilt]).text.encode()) + 1
        if size + extra > MAX_DIFF_BYTES:
            continue
        result[index], size = rebuilt, size + extra
    return result


def fetch_context(ctx: Context, head: str, files: list[dict], diff: Diff):
    """Returns (context, skipped, excerpted).

    Whole files go in, smallest first, while they fit the budget. A file that
    no longer fits is shown around its changes instead, so a large file is
    still reviewed with its surroundings rather than through the diff alone.
    """
    shown = set(diff.paths)
    labels: dict[str, str] = {}
    rows: dict[str, list[str]] = {}
    texts: dict[str, str] = {}
    skipped: list[str] = []
    for file in files:
        path = file["filename"]
        if path not in shown or file.get("status") == "removed":
            continue
        label = labels[path] = json.dumps(path, ensure_ascii=False)
        try:
            texts[path] = read_text(ctx, path, head)
        except GitHubError:
            skipped.append(f"{label} (not available)")
            continue
        except ValueError:
            skipped.append(f"{label} (not UTF-8 text)")
            continue
        rows[path] = texts[path].split("\n")

    def cost(lines: list[str]) -> int:
        return sum(len(line.encode()) + CONTEXT_LINE_OVERHEAD for line in lines)

    order = list(texts)
    chosen: dict[str, list[tuple[int, int]] | None] = {}
    budget = MAX_CONTEXT_BYTES
    # Allocate edited files and their excerpts first. Identical moves
    # already have both names in the diff and must not displace any edits.
    unchanged = set(diff.unchanged)
    edited = [path for path in order if path not in unchanged]
    for path in sorted(edited, key=lambda p: cost(rows[p])):
        if cost(rows[path]) <= budget:
            chosen[path] = None
            budget -= cost(rows[path])
    excerpted: list[str] = []
    for path in edited:
        if path in chosen:
            continue
        for margin in EXCERPT_MARGINS:
            ranges = excerpt_ranges(diff.anchors.get(path, ()), len(rows[path]), margin)
            needed = sum(cost(rows[path][start - 1:end]) for start, end in ranges)
            if ranges and needed <= budget:
                chosen[path] = ranges
                budget -= needed
                excerpted.append(f"{labels[path]} ({margin} lines around each change)")
                break
        else:
            skipped.append(f"{labels[path]} (too large)")
    for path in sorted(unchanged.intersection(order), key=lambda p: (cost(rows[p]), p)):
        if cost(rows[path]) <= budget:
            chosen[path] = None
            budget -= cost(rows[path])
        else:
            skipped.append(f"{labels[path]} (rename, no remaining context budget)")
    context = [(path, texts[path]) if chosen[path] is None else (path, texts[path], chosen[path])
               for path in order if path in chosen]
    return context, skipped, excerpted


def prepare(ctx: Context, out_dir: Path, now: dt.datetime) -> str:
    """Returns the mode for the next jobs: review, verdict or stop."""
    event = os.environ.get("GITHUB_EVENT_NAME", "")
    pr = ctx.gh.get(ctx.pr_path)
    head = pr["head"]["sha"]
    set_outputs(head_sha=head)
    if event == "pull_request_target" and head != os.environ.get("EVENT_HEAD_SHA"):
        log("A newer commit exists. Its own run reviews it.")
        return "stop"
    if pr.get("state") != "open":
        log("The pull request is closed.")
        return "stop"
    if event == "workflow_dispatch":
        ctx.set_status(head, "pending", "Starting a fresh Claude review", ctx.run_url)
    model = review_model()
    set_outputs(model=model)
    summary = ctx.find_summary()
    state = decode_state(summary and summary.get("body"))
    fresh = event == "workflow_dispatch"
    cached = state.get("reviewed_sha") == head
    if not fresh and cached and (state.get("report") or {}).get("approval_id"):
        # A previous attempt may have stopped before it could edit the summary.
        # Only reuse a clean report when both published checks are still green.
        statuses = ctx.gh.paginate(f"repos/{ctx.repo}/commits/{head}/statuses")
        latest = {}
        for item in statuses:  # GitHub returns newest first.
            latest.setdefault(item["context"], item["state"])
        fresh = any(latest.get(name) != "success" for name in (APPROVAL_CONTEXT, STATUS_CONTEXT))
    if fresh and cached:
        # Retire the cached decision before preparing input. A cancellation or
        # preparation error must not leave a previous approval reusable.
        state.pop("reviewed_sha")
        state.pop("report", None)
        body = render_summary(head=head, model=model, title="in progress",
                              lead=f"Starting a fresh review of commit `{head}`.",
                              report=None, open_threads=[], state=state)
        ctx.write_summary(summary, body)
    if state.get("reviewed_sha") == head:
        ctx.set_status(head, "pending", "Refreshing the verdict from review threads", ctx.run_url)
        return "verdict"

    try:
        if os.environ.get("CLAUDE_CONFIGURED") != "true":
            raise Stop("Claude is not configured",
                       "Add the CLAUDE_CODE_OAUTH_TOKEN Actions secret, then re-run this workflow.")
        recent = recent_calls(state.get("model_calls"), now)
        actor = os.environ.get("TRIGGERING_ACTOR", "")
        if outsider_limit_reached(association=pr.get("author_association") or "NONE", event=event,
                                  actor_is_maintainer=ctx.is_maintainer(actor), recent=recent,
                                  limit=outsider_daily_limit()):
            raise Stop("Daily review limit reached for this pull request",
                       "Automatic reviews of contributor pull requests are limited per day. A maintainer "
                       "can re-run this workflow to review the latest commit.")
        if pr["changed_files"] > MAX_FILES:
            raise Stop("Too many changed files to review",
                       f"GitHub cannot list more than {MAX_FILES} changed files. Split the pull request.")
        files = ctx.gh.paginate(f"{ctx.pr_path}/files")
        if len(files) != pr["changed_files"]:
            raise Stop("GitHub returned an incomplete file list", "Re-run this workflow.")
        diff = number_diff(files)
        if len(diff.text.encode()) > MAX_DIFF_BYTES:
            raise Stop("Diff too large to review",
                       f"The numbered diff is larger than {MAX_DIFF_BYTES:,} bytes. Split the pull request.")
        if diff.unreviewable:
            files = rebuild_missing_patches(ctx, pr, files, diff)
            diff = number_diff(files)
            if len(diff.text.encode()) > MAX_DIFF_BYTES:
                raise Stop("Diff too large to review",
                           f"The numbered diff is larger than {MAX_DIFF_BYTES:,} bytes. Split the pull request.")
    except Stop as error:
        body = render_summary(head=head, model=model, title="not completed",
                              lead=f"{error.description}. {error.note} Commit `{head}`.",
                              report=None, open_threads=[], state=state)
        ctx.set_status(head, "error", error.description, ctx.write_summary(summary, body))
        return "stop"

    if not diff.paths and not diff.images:
        # Nothing for the model to read. The verdict still depends on open threads.
        state.update(reviewed_sha=head, model=model, report={
            "summary": "This commit has no text changes to review.", "unreviewable": diff.unreviewable})
        body = render_summary(head=head, model=model, title="in progress",
                              lead=f"Refreshing the verdict for commit `{head}`.", report=None,
                              open_threads=[], state=state)
        ctx.set_status(head, "pending", "Refreshing the verdict from review threads",
                       ctx.write_summary(summary, body))
        return "verdict"

    threads = ctx.fetch_threads()
    priors = select_priors(threads, ctx.is_maintainer)
    context, skipped, excerpted = fetch_context(ctx, head, files, diff)
    out_dir.mkdir(parents=True, exist_ok=True)
    # The second model does not see Claude's findings, so its opinion stays independent.
    for name, shown_priors in (("prompt.txt", priors), ("second-prompt.txt", [])):
        prompt = build_prompt(repo=ctx.repo, pr=pr, diff=diff, context=context, skipped_context=skipped,
                              priors=shown_priors, rules=(HERE / "rules.md").read_text(encoding="utf-8"),
                              boundary=secrets.token_hex(8), excerpted=excerpted)
        (out_dir / name).write_text(prompt, encoding="utf-8")
    (out_dir / "instructions.md").write_text((HERE / "instructions.md").read_text(encoding="utf-8"),
                                             encoding="utf-8")
    (out_dir / "schema.json").write_text((HERE / "schema.json").read_text(encoding="utf-8"), encoding="utf-8")
    plan = {
        "head_sha": head,
        "model": model,
        "anchors": diff.anchors,
        "paths": diff.paths,
        "unreviewable": diff.unreviewable,
        "images": diff.images,
        "prior_ids": {pid: thread.id for pid, thread, thread_status in priors if thread_status in ACTIVE_STATES},
    }
    (out_dir / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    # Count the attempt before calling the model, so cancelled runs count too.
    state["model_calls"] = recent + [now.isoformat(timespec="seconds")]
    body = render_summary(head=head, model=model, title="in progress", lead=(
        f"Reviewing commit `{head}` with model `{model}`. Earlier findings stay in their threads."),
        report=None, open_threads=[], state=state)
    url = ctx.write_summary(summary, body)
    ctx.set_status(head, "pending", "Claude is reviewing this commit", url)
    # OpenAI bills per call, so only a maintainer's push or run starts the second review.
    second = os.environ.get("OPENAI_CONFIGURED") == "true" and ctx.is_maintainer(actor)
    set_outputs(second_opinion=str(second).lower())
    log(f"Prepared a review of {plural(len(diff.paths), 'file')} with {plural(len(priors), 'prior finding')}.")
    return "review"


# --------------------------------------------------------------------------
# publish


def post_findings(ctx: Context, head: str, line_findings: list[Finding], file_findings: list[Finding]):
    """Post new findings as review threads. Returns the findings GitHub rejected."""
    rejected: list[Finding] = []
    file_findings = list(file_findings)
    if line_findings:
        payload = {
            "commit_id": head,
            "event": "COMMENT",
            "body": f"{INLINE_REVIEW_MARKER}\nClaude review of `{head[:12]}`: "
                    f"{plural(len(line_findings), 'new finding')}.",
            "comments": [{"path": f.path, "line": f.line, "side": "RIGHT", "body": finding_comment(f)}
                         for f in line_findings],
        }
        try:
            ctx.gh.post(f"{ctx.pr_path}/reviews", payload)
        except GitHubError:
            # One bad location rejects the whole review: post the findings one by one.
            for finding in line_findings:
                try:
                    ctx.gh.post(f"{ctx.pr_path}/comments", {
                        "commit_id": head, "path": finding.path, "line": finding.line, "side": "RIGHT",
                        "body": finding_comment(finding)})
                except GitHubError:
                    file_findings.append(finding)
    for finding in file_findings:
        try:
            ctx.gh.post(f"{ctx.pr_path}/comments", {
                "commit_id": head, "path": finding.path, "subject_type": "file", "body": finding_comment(finding)})
        except GitHubError:
            rejected.append(finding)
    return rejected


def status_reply_lead(status: str, head: str) -> str:
    return f"{status.capitalize()} as of `{head[:12]}`."


def has_bot_reply(thread: Thread, lead: str) -> bool:
    """True when this reviewer already posted a reply that starts with lead in the thread."""
    return any(login in BOT_LOGINS and body.startswith(lead) for login, body in thread.replies)


def reopen_threads(ctx: Context, threads: list[Thread], skip: set[str]) -> int:
    count = 0
    for thread in threads:
        if thread.id in skip or thread_state(thread, ctx.is_maintainer) != "reopen":
            continue
        ctx.unresolve(thread)
        ctx.reply(thread, "Reopened: only a maintainer can dismiss a finding. Fix the code, or ask a "
                          "maintainer to review this thread.")
        count += 1
    return count


def apply_review(ctx: Context, plan: dict, raw, threads: list[Thread], head: str) -> dict:
    summary, statuses, findings = parse_review(
        raw,
        open_ids=set(plan["prior_ids"]),
        diff_paths=set(plan["paths"]) or set(plan.get("images", [])),
        anchors={path: set(lines) for path, lines in plan["anchors"].items()},
    )
    by_id = {thread.id: thread for thread in threads}
    changes = {"fixed": 0, "withdrawn": 0, "reopened": 0, "withdrawn_blocking": []}
    handled: set[str] = set()
    for pid, thread_id in plan["prior_ids"].items():
        thread = by_id.get(thread_id)
        if thread is None or thread_state(thread, ctx.is_maintainer) not in ACTIVE_STATES:
            continue  # deleted, or settled by a maintainer while the model was running
        status, note = statuses.get(pid, ("open", ""))
        if status == "open":
            continue
        if thread.resolved:
            ctx.unresolve(thread)  # take the resolution over from the author
        # Resolve first: if GitHub refuses, no reply is left behind to be posted again by a re-run.
        ctx.resolve(thread)
        lead = status_reply_lead(status, head)
        if not has_bot_reply(thread, lead):
            # A run that replied and then failed, or a manual re-run of the same commit, already said this.
            ctx.reply(thread, lead + (f" {plain(note)}" if note else ""))
        handled.add(thread.id)
        changes[status] += 1
        if status == "withdrawn" and thread.severity == "blocking":
            changes["withdrawn_blocking"].append({"path": thread.path, "note": note})
    changes["reopened"] = reopen_threads(ctx, threads, handled)

    # A re-run of this job must not post the same findings twice.
    posted = {thread.raw_body for thread in threads}
    fresh = [f for f in findings if finding_comment(f) not in posted]
    rejected = post_findings(ctx, head, [f for f in fresh if f.placement == "line"],
                             [f for f in fresh if f.placement == "file"])
    return {
        "summary": summary,
        "has_findings": bool(raw["findings"]),
        "round": changes,
        "general": [f.as_dict() for f in findings if f.placement == "general"],
        "unposted": [f.as_dict() for f in rejected],
        "unreviewable": plan.get("unreviewable", []),
        "images": plan.get("images", []),
    }


def publish(ctx: Context, *, mode: str, head: str, plan: dict | None, raw, review_ok: bool) -> str:
    pr = ctx.gh.get(ctx.pr_path)
    if pr["head"]["sha"] != head or pr.get("state") != "open":
        log("The pull request changed during the review. The newer run reports.")
        return "stale"
    summary = ctx.find_summary()
    state = decode_state(summary and summary.get("body"))
    model = (plan or {}).get("model") or state.get("model") or DEFAULT_MODEL

    if mode == "review" and not review_ok:
        body = render_summary(head=head, model=model, title="not completed", lead=(
            f"Claude could not finish reviewing commit `{head}`. See the [workflow run]({ctx.run_url}). "
            "A maintainer can re-run it."), report=None, open_threads=[], state=state)
        url = ctx.write_summary(summary, body)
        ctx.set_status(head, "error", "Claude could not finish the review", url)
        return "error"

    threads = ctx.fetch_threads()
    if mode == "review":
        try:
            if not plan or plan.get("head_sha") != head:
                raise ValueError("The review input does not match the pull request head.")
            report = apply_review(ctx, plan, raw, threads, head)
        except ValueError as error:
            body = render_summary(head=head, model=model, title="not completed", lead=(
                f"{error} Commit `{head}`. A maintainer can re-run the workflow."), report=None,
                open_threads=[], state=state)
            url = ctx.write_summary(summary, body)
            ctx.set_status(head, "error", "Claude returned an invalid review", url)
            return "error"
        state.update(reviewed_sha=head, model=model, report=report)
        threads = ctx.fetch_threads()
    else:
        report = dict(state.get("report") or {})
        reopened = reopen_threads(ctx, threads, set())
        report["round"] = {**report.get("round", {}), "reopened": reopened}
        if reopened:
            threads = ctx.fetch_threads()

    open_threads = [t for t in threads if thread_state(t, ctx.is_maintainer) in ACTIVE_STATES]
    verdict, description = decide(open_threads, report)
    if verdict == "success":
        current = ctx.gh.get(ctx.pr_path)
        if current["head"]["sha"] != head or current["state"] != "open":
            return "stale"
        if mode == "review":
            approval = ctx.gh.post(f"{ctx.pr_path}/reviews", {
                "event": "APPROVE",
                "commit_id": head,
                "body": f"{APPROVAL_MARKER}\nClaude Code reviewed `{head}` and found no issues.",
            })
            report["approval_id"] = approval["id"]
        if state.get("reviewed_sha") != head or not confirmed_approval(ctx, head, report.get("approval_id")):
            verdict, description = "failure", "Missing current Claude approval. Run a fresh review"
        else:
            description = "Claude approved this commit"
    def summary_body():
        return render_summary(head=head, model=model, title="passed" if verdict == "success" else "changes required",
                              lead=f"{description}. Commit `{head}`, model `{model}`. The review covers the diff and "
                                   "the changed files; nothing was run.",
                              report=report, open_threads=open_threads, state=state)

    body = summary_body()
    url = ctx.write_summary(summary, body)
    ctx.set_status(head, verdict, description, url)
    # Dismissal can run between the earlier confirmation and either status
    # write. Reconcile after both writes so its failure cannot be overwritten.
    if verdict == "success" and not confirmed_approval(ctx, head, report.get("approval_id")):
        verdict, description = "failure", "Missing current Claude approval. Run a fresh review"
        ctx.set_status(head, verdict, description, url)
        current = ctx.find_summary()
        if current and current.get("body") == body:
            ctx.write_summary(current, summary_body())
    log(f"Verdict: {verdict}.")
    return verdict


def publish_second(ctx: Context, *, head: str, plan: dict, raw, model: str) -> str:
    """Post the second model's findings as one comment. It sets no status and opens no threads."""
    pr = ctx.gh.get(ctx.pr_path)
    if pr["head"]["sha"] != head or pr.get("state") != "open":
        log("The pull request changed during the second review. The newer run reports.")
        return "stale"
    try:
        summary, _, findings = parse_review(
            raw, open_ids=set(), diff_paths=set(plan["paths"]),
            anchors={path: set(lines) for path, lines in plan["anchors"].items()})
    except ValueError:
        result, title = "error", "not completed"
        parts = [f"The model returned no valid review of commit `{head}`. See the [workflow run]({ctx.run_url})."]
    else:
        result, title = "posted", plural(len(findings), "finding")
        parts = [f"Commit `{head}`, model `{model}`.", plain(summary)]
        parts += [f"- **{f.severity.capitalize()}** · {plain(f.path or 'general')}{f':{f.line}' if f.line else ''}"
                  f" · {plain(f.body)}" for f in findings]
    parts.append("<sub>Advisory: this comment does not block the merge. The required review is Claude's.</sub>")
    ctx.write_summary(ctx.find_summary(SECOND_MARKER),
                      f"{SECOND_MARKER}\n### Second opinion: {title}\n\n" + "\n\n".join(parts))
    return result


# --------------------------------------------------------------------------
# Entry point


def error_detail(error: Exception) -> str:
    """One log line naming the failure. GitHub's own message is kept, other exceptions give only their type."""
    if not isinstance(error, GitHubError):
        return type(error).__name__
    text = " ".join(str(error).split())[:400]
    # Keep it one line of plain text: no workflow command or escape can come out of it.
    return text.replace("%", "%25").replace("::", ": :")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--out", type=Path, required=True)
    publish_parser = commands.add_parser("publish")
    publish_parser.add_argument("--mode", choices=("review", "verdict"), required=True)
    publish_parser.add_argument("--input", type=Path)
    publish_parser.add_argument("--review", type=Path)
    publish_parser.add_argument("--review-result", default="")
    second_parser = commands.add_parser("publish-second")
    second_parser.add_argument("--input", type=Path, required=True)
    second_parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args(argv)

    ctx = context_from_env()
    head = os.environ.get("HEAD_SHA") or os.environ.get("EVENT_HEAD_SHA") or ""
    try:
        if args.command == "prepare":
            set_outputs(mode=prepare(ctx, args.out, dt.datetime.now(dt.timezone.utc)))
            return 0
        plan = json.loads((args.input / "plan.json").read_text(encoding="utf-8")) if args.input else None
        raw = None
        if args.command == "publish-second":
            try:
                raw = json.loads(args.review.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass  # the review job failed: the comment says so
            publish_second(ctx, head=head, plan=plan, raw=raw, model=os.environ["SECOND_MODEL"])
            return 0
        review_ok = args.review_result == "success" and args.review is not None and args.review.is_file()
        if review_ok:
            try:
                raw = json.loads(args.review.read_text(encoding="utf-8"))
            except ValueError:
                raw = None
        publish(ctx, mode=args.mode, head=head or (plan or {}).get("head_sha", ""), plan=plan, raw=raw,
                review_ok=review_ok and (plan is not None))
        return 0
    except Exception as error:  # noqa: BLE001 - any failure must end in a visible status
        # Never leave the gate pending or green after an unexpected failure.
        print(f"::error::Claude review {args.command} failed: {error_detail(error)}", flush=True)
        if head and args.command != "publish-second":  # the second opinion never touches the gate
            try:
                ctx.set_status(head, "error", f"Claude review {args.command} failed", ctx.run_url)
            except GitHubError:
                pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
