"""Refresh an existing draft from reviewed notes. The candidate precedes the notes-only PR."""

import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent


def github(path, payload=None):
    args = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"]
    if payload is not None:
        args.extend(["--method", "PATCH", "--input", "-"])
    reply = subprocess.run(args, check=True, text=True, capture_output=True,
                           input=json.dumps(payload) if payload is not None else None)
    return json.loads(reply.stdout)


def prepare(candidate, notes, previous, api=github):
    release_id = candidate["release_id"]
    if type(release_id) is not int or release_id < 1 or not notes.strip():
        raise ValueError("Expected a release ID and notes")
    if candidate["candidate"] != previous:
        raise ValueError("The reviewed candidate must be the preceding master commit")
    path = f"releases/{release_id}"
    draft = api(path)
    if (draft["draft"] is not True or draft["tag_name"] != candidate["version"]
            or draft["target_commitish"] != candidate["previous_target"]
            or draft["updated_at"] != candidate["updated_at"]):
        raise ValueError("The draft was published or edited. Review it again before updating")
    result = api(path, {"target_commitish": previous, "body": notes, "draft": True})
    if (result["draft"] is not True or result["target_commitish"] != previous
            or result["body"].splitlines() != notes.splitlines()):
        raise ValueError("Unable to verify the updated draft")


if __name__ == "__main__":
    prepare(json.loads((HERE / "candidate.json").read_text(encoding="utf-8")),
            (HERE / "notes.md").read_text(encoding="utf-8").strip(), os.environ["PREVIOUS_HEAD"])
