"""Exercise the actual local workspace with synthetic data in Chromium."""

import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "browser-artifacts"
DESKTOP = {"width": 1440, "height": 900}
MOBILE = {"width": 390, "height": 844}
CARD_LOCK = {"riverglass/card/v1#2", "riverglass/call-center-faq/v1#5"}  # A rule and its verbatim copy.
LIBRARY_TEXT = "The library opens at noon on Sundays."


def check_width(page):
    widths = page.evaluate("""() => ({
        viewport: document.documentElement.clientWidth,
        document: document.documentElement.scrollWidth,
        body: document.body.scrollWidth
    })""")
    assert max(widths["document"], widths["body"]) <= widths["viewport"] + 1, widths


def screenshot(page, name):
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)


def ask(page, question):
    page.locator("#question").fill(question)
    expect(page.locator("#ask-button")).to_be_enabled()
    with page.expect_response(
        lambda response: response.url == f"{URL}/api/ask" and response.request.method == "POST",
        timeout=180_000,
    ) as pending:
        page.locator("#ask-button").click()
    response = pending.value
    assert response.ok, f"Ask failed: {response.status} {response.text()}"
    result = response.json()
    expect(page.get_by_test_id("answer-text")).to_be_visible(timeout=30_000)
    return result


def library():
    with urlopen(URL + "/api/library", timeout=10) as response:
        return json.load(response)


def upload(page, name, content):
    with page.expect_response(
        lambda response: response.url == f"{URL}/api/library" and response.request.method == "POST",
        timeout=180_000,
    ) as pending:
        page.locator("#file-input").set_input_files({
            "name": name, "mimeType": "text/plain", "buffer": content,
        })
    response = pending.value
    assert response.status == 202, f"Upload failed: {response.status} {response.text()}"
    job = response.json()
    assert job["status"] == "queued" and isinstance(job["job_id"], str), job
    return job["job_id"]


def wait_for_job(job_id, expected):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        with urlopen(URL + "/api/jobs/" + job_id, timeout=10) as response:
            job = json.load(response)
        if job["status"] in {"ready", "failed"}:
            assert job["status"] == expected, job
            return job
        assert job["status"] in {"queued", "indexing"}, job
        time.sleep(1)
    raise AssertionError(f"Indexing job {job_id} did not finish")


def compose(*args):
    subprocess.run(["docker", "compose", *args], cwd=ROOT, check=True)


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    queries = json.loads((ROOT / "data/retrieval_v2/queries.json").read_text())
    question = next(row["question"] for row in queries["queries"] if row["id"] == "q04")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport=DESKTOP)
        page.goto(URL, wait_until="networkidle")
        expect(page.locator("#welcome")).to_be_visible()
        check_width(page)
        screenshot(page, "desktop-welcome")

        page.set_viewport_size(MOBILE)
        check_width(page)
        screenshot(page, "mobile-welcome")
        page.set_viewport_size(DESKTOP)

        result = ask(page, question)
        assert result["status"] == "answered", result
        cited = {citation["source"] for citation in result["citations"]}
        assert cited and cited <= CARD_LOCK, result
        expect(page.get_by_test_id("citations")).to_contain_text(min(cited))
        check_width(page)
        screenshot(page, "desktop-answer")
        page.set_viewport_size(MOBILE)
        check_width(page)
        screenshot(page, "mobile-answer")
        page.set_viewport_size(DESKTOP)

        # An answer and the documents of one role must disappear when the role changes.
        keys = dict(entry.split("=", 1) for entry in os.environ["POLICY_ROLE_KEYS"].split(","))
        documents, role = page.locator("#document-list"), page.locator("#access-role")
        expect(documents).not_to_contain_text("Fee waivers")
        page.locator("#access summary").click()
        page.locator("#access-key").fill(keys["branch-manager"])
        page.get_by_role("button", name="Apply").click()
        expect(role).to_have_text("branch-manager")
        expect(documents).to_contain_text("Fee waivers")
        expect(page.get_by_test_id("answer-text")).to_be_hidden()
        check_width(page)
        screenshot(page, "desktop-role")
        page.locator("#access-key").fill("unknown-key-1234567")
        page.get_by_role("button", name="Apply").click()
        expect(page.locator("#access-error")).to_contain_text("Unknown access key")
        expect(role).to_have_text("everyone")
        expect(documents).not_to_contain_text("Fee waivers")

        # Hold the worker to make the queued state and old-library availability deterministic.
        previous = library()
        expect(page.locator("#dropzone")).to_be_hidden()
        page.locator("#editor summary").click()
        expect(page.locator("#dropzone")).to_be_disabled()
        page.locator("#editor-key").fill(os.environ["POLICY_EDITOR_KEY"])
        screenshot(page, "desktop-editor")
        compose("stop", "worker")
        try:
            job_id = upload(page, "invalid.txt", b"\xff\xfe\x00")
            expect(page.get_by_test_id("indexing-status")).to_contain_text("Queued for indexing")
            pending_library = library()
            assert pending_library["revision"] == previous["revision"], pending_library
            assert pending_library["job_id"] == job_id, pending_library
            result = ask(page, question)
            assert result["status"] == "answered", result
            assert any(c["source"] in CARD_LOCK for c in result["citations"]), result
        finally:
            compose("start", "worker")
        wait_for_job(job_id, "failed")
        expect(page.get_by_test_id("indexing-status")).to_contain_text("Indexing failed", timeout=600_000)
        expect(page.locator("#library-error")).to_be_visible()
        assert library()["revision"] == previous["revision"]

        job_id = upload(page, "library.txt", LIBRARY_TEXT.encode())
        job = wait_for_job(job_id, "ready")
        expect(page.get_by_test_id("indexing-status")).to_contain_text("Indexing complete", timeout=600_000)
        assert job["library"]["revision"] != previous["revision"], job
        expect(page.locator("#document-list")).to_contain_text("library.txt", timeout=30_000)
        expect(page.get_by_test_id("answer-text")).to_be_hidden()
        result = ask(page, "When does the library open on Sundays?")
        assert result["status"] == "answered", result
        assert any(
            citation["source"] == "library.txt#L1-C0" and citation["quote"] == LIBRARY_TEXT
            for citation in result["citations"]
        ), result
        expect(page.get_by_test_id("citations")).to_contain_text("library.txt#L1-C0")
        browser.close()
    print("Verified workspace, queued and failed jobs, previous library, and uploaded document citation.")


if __name__ == "__main__":
    main()
