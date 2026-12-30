"""Refresh an existing draft from reviewed notes. Keep the existing target for a metadata correction."""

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
    target = candidate["candidate"]
    if candidate["expected_master"] != previous or target not in (previous, candidate["previous_target"]):
        raise ValueError("Unexpected master or candidate for this release plan")
    version = candidate["version"]
    old_version = candidate["previous_version"]
    if not version or (old_version != version and not old_version.startswith("untagged-")):
        raise ValueError("Only a temporary draft tag may be renamed")
    path = f"releases/{release_id}"
    draft = api(path)
    if (draft["draft"] is not True or draft["tag_name"] != old_version
            or draft["target_commitish"] != candidate["previous_target"]
            or draft["updated_at"] != candidate["updated_at"]):
        raise ValueError("The draft was published or edited. Review it again before updating")
    # Omitting tag_name can reset a draft to its internal untagged-* name.
    result = api(path, {"tag_name": version, "target_commitish": target, "body": notes, "draft": True})
    if (result["draft"] is not True or result["target_commitish"] != target or result["tag_name"] != version
            or result["body"].splitlines() != notes.splitlines()):
        raise ValueError("Unable to verify the updated draft")


if __name__ == "__main__":
    prepare(json.loads((HERE / "candidate.json").read_text(encoding="utf-8")),
            (HERE / "notes.md").read_text(encoding="utf-8").strip(), os.environ["PREVIOUS_HEAD"])
