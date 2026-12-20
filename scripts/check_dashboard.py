"""CI integration test against the locally built dashboard and FastAPI app."""
import re

from playwright.sync_api import expect, sync_playwright


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 950})
        page.set_default_timeout(60000)
        expect.set_options(timeout=60000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto("http://127.0.0.1:3000")

        def click(name):
            page.get_by_role("button", name=name, exact=True).click()

        click("Start with sample")
        click("Source-Grounded Consistency")
        check = page.get_by_role("button", name="Check this answer", exact=True)
        expect(check).to_be_enabled()
        click("Load high-risk sample")
        answer = page.get_by_label("LLM answer to evaluate")
        expect(answer).to_have_value(re.compile("24 inpatient beds"))
        check.click()
        verdict = page.get_by_text("AI safety scan complete", exact=False)
        expect(verdict).to_contain_text("High hallucination risk")
        click("Load low-risk sample")
        expect(verdict).to_have_count(0)
        expect(answer).to_have_value(re.compile("18 observation beds"))
        check.click()
        expect(verdict).to_contain_text("Low hallucination risk")
        answer.fill("The clinic cafeteria serves chocolate cake every Friday.")
        expect(verdict).to_have_count(0)
        check.click()
        expect(page.get_by_text("1 insufficient", exact=True)).to_be_visible()
        expect(page.get_by_text("0 supported", exact=True)).to_be_visible()
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
