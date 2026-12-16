"""Exercise the actual local workspace with synthetic data in Chromium."""

import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


URL = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "browser-artifacts"
DESKTOP = {"width": 1440, "height": 900}
MOBILE = {"width": 390, "height": 844}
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


def check_rankings(page, result):
    for field in ("before", "after"):
        entries = result[field]
        assert entries, f"Missing {field} results"
        items = page.get_by_test_id(f"{field}-list").locator("li")
        expect(items).to_have_count(len(entries))
        for index, entry in enumerate(entries):
            expect(items.nth(index)).to_be_visible()
            expect(items.nth(index)).to_contain_text(entry["source"])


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


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    queries = json.loads((ROOT / "data/retrieval_v1/queries.json").read_text())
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
        assert any(citation["source"] == "riverglass/card/v1#2" for citation in result["citations"]), result
        expect(page.get_by_test_id("citations")).to_contain_text("riverglass/card/v1#2")
        check_rankings(page, result)
        check_width(page)
        screenshot(page, "desktop-answer")
        page.set_viewport_size(MOBILE)
        check_width(page)
        screenshot(page, "mobile-answer")
        page.set_viewport_size(DESKTOP)

        with page.expect_response(
            lambda response: response.url == f"{URL}/api/library" and response.request.method == "POST",
            timeout=180_000,
        ) as pending:
            page.locator("#file-input").set_input_files({
                "name": "library.txt",
                "mimeType": "text/plain",
                "buffer": LIBRARY_TEXT.encode(),
            })
        response = pending.value
        assert response.ok, f"Upload failed: {response.status} {response.text()}"
        expect(page.locator("#document-list")).to_contain_text("library.txt", timeout=30_000)
        expect(page.get_by_test_id("answer-text")).to_be_hidden()
        result = ask(page, "When does the library open on Sundays?")
        assert result["status"] == "answered", result
        assert any(
            citation["source"] == "library.txt#L1-C0" and citation["quote"] == LIBRARY_TEXT
            for citation in result["citations"]
        ), result
        expect(page.get_by_test_id("citations")).to_contain_text("library.txt#L1-C0")
        check_rankings(page, result)
        browser.close()
    print("Verified workspace, rankings, mobile width and uploaded document citation.")


if __name__ == "__main__":
    main()
