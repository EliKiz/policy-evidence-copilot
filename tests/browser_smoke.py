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


def check_next_upload(browser):
    """A different tab starts the next upload before the first refresh."""
    page = browser.new_page(viewport=DESKTOP)
    library_data = {"demo": False, "uploads": True, "role_access": False, "documents": []}
    revisions = iter([{"revision": "initial", "job_id": "first"}, {"revision": "updated", "job_id": "next"}])
    page.route("**/api/library", lambda route: route.fulfill(json={**library_data, **next(revisions)}))
    page.route("**/api/jobs/first", lambda route: route.fulfill(json={"status": "ready"}))
    page.route("**/api/jobs/next", lambda route: route.fulfill(json={"status": "indexing"}))
    page.goto(URL)
    expect(page.get_by_test_id("indexing-status")).to_contain_text("Indexing documents")
    page.locator("#editor summary").click()
    page.locator("#editor-key").fill("test-only-editor-key")
    expect(page.locator("#dropzone")).to_be_disabled()
    page.close()


def check_synchronous_upload(browser):
    """The direct API returns the new library instead of a queued job."""
    page = browser.new_page(viewport=DESKTOP)
    page.goto(URL, wait_until="networkidle")
    page.locator("#editor summary").click()
    page.locator("#editor-key").fill("test-only-editor-key")
    page.locator("#question").fill("Draft before upload")

    def publish(route):
        assert route.request.method == "POST"
        route.fulfill(status=200, json={
            "revision": "synchronous", "documents": [
                {"name": "sync.txt", "chunks": 1},
                {"name": "mixed.pdf", "chunks": 2, "skipped_pages": [2, 4]},
            ],
            "demo": False, "uploads": True, "role_access": False,
        })

    page.route("**/api/library", publish)
    page.locator("#file-input").set_input_files([
        {"name": "sync.txt", "mimeType": "text/plain", "buffer": b"Open daily."},
        {"name": "mixed.pdf", "mimeType": "application/pdf", "buffer": b"Stubbed PDF"},
    ])
    expect(page.get_by_test_id("indexing-status")).to_contain_text("Indexing complete")
    documents = page.locator("#document-list li")
    expect(documents.filter(has_text="sync.txt")).to_have_count(1)
    expect(documents.filter(has_text="sync.txt")).not_to_contain_text("OCR")
    expect(documents.filter(has_text="mixed.pdf")).to_contain_text("No extractable text on pages 2, 4. Run OCR")
    expect(page.locator("#question")).to_have_value("Draft before upload")
    page.close()


def check_ratings(browser):
    """Rate stubbed answers, because Compose runs without Langfuse here."""
    page = browser.new_page(viewport=DESKTOP)
    page.goto(URL, wait_until="networkidle")
    sent, reply = [], {"status": 204}
    answer = {"answer": "Text.", "citations": [], "before": [], "after": []}

    def rate(route):
        sent.append(route.request.post_data_json)
        if reply.get("wait"):
            page.wait_for_timeout(300)
        route.fulfill(**{key: value for key, value in reply.items() if key != "wait"})

    page.route("**/api/ratings", rate)
    rating = page.get_by_test_id("rating")

    def show(**fields):
        page.unroute("**/api/ask")
        page.route("**/api/ask", lambda route: route.fulfill(json={**answer, **fields}))
        page.locator("#question").fill("Stubbed question")
        page.locator("#ask-button").click()
        expect(page.get_by_test_id("answer-status")).to_have_text(fields["status"])

    def button(name):
        return rating.get_by_role("button", name=name, exact=True)

    field = page.locator("#question")

    def delayed_answer(route):
        # Edit the next question while the previous request is still in flight.
        field.fill("Next draft")
        route.fulfill(json={**answer, "status": "answered"})

    page.route("**/api/ask", delayed_answer)
    field.fill("First question")
    page.locator("#ask-button").click()
    expect(page.get_by_test_id("answer-status")).to_have_text("answered")
    expect(field).to_have_value("Next draft")

    show(status="answered")
    expect(field).to_have_value("")
    expect(rating).to_have_count(0)

    show(status="answered", answer_id="a1")
    expect(button("It is incomplete")).to_be_hidden()
    button("No").click()
    expect(button("It is incomplete")).to_be_visible()
    expect(button("No")).to_have_attribute("aria-pressed", "true")
    button("It is about another product").click()
    expect(rating).to_contain_text("Thank you.")
    expect(button("No")).to_have_attribute("aria-pressed", "true")
    screenshot(page, "desktop-rating")
    button("Yes").click()
    expect(button("It is incomplete")).to_be_hidden()
    expect(button("No")).to_have_attribute("aria-pressed", "false")
    assert sent == [{"answer_id": "a1", "helpful": False},
                    {"answer_id": "a1", "helpful": False, "reason": "other product"},
                    {"answer_id": "a1", "helpful": True}], sent

    # A second click while saving must not overtake the first.
    sent.clear()
    reply["wait"] = True
    button("No").click()
    button("Yes").click()
    expect(rating).to_contain_text("What went wrong?")
    assert [body["helpful"] for body in sent] == [False], sent
    del reply["wait"]

    show(status="rejected", answer_id="a2")
    reply.update(status=503, json={"detail": "Unable to save the rating"})
    button("No").click()
    expect(rating).to_contain_text("Unable to save the rating")
    expect(button("No")).to_have_attribute("aria-pressed", "false")
    reply.clear()
    reply["status"] = 204
    button("No").click()
    expect(button("The documents have the answer")).to_be_visible()
    expect(button("It is incomplete")).to_have_count(0)
    page.close()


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

        check_ratings(browser)
        check_synchronous_upload(browser)
        check_next_upload(browser)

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
