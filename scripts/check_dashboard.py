"""Check the sample switch, claim counts and a matched city substitution."""
import argparse
import re

from playwright.sync_api import expect, sync_playwright


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosted", action="store_true", help="Check the public demo with synthetic inputs.")
    args = parser.parse_args()
    url = "https://hallucination-detection-in-ll-ms.vercel.app/" if args.hosted else "http://127.0.0.1:3000"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 950})
        page.set_default_timeout(60000)
        expect.set_options(timeout=60000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url)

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
        print("Sample switch cleared the previous verdict. The unrelated claim was counted as insufficient.", flush=True)

        click("Retrieval-Grounded Checker")
        page.get_by_label("Question or prompt").fill("What is the capital of Canada?")
        page.get_by_text("Optional source, evidence, and sampled answers", exact=True).click()
        page.get_by_label("Source text", exact=True).fill("")
        page.get_by_label("Evidence text", exact=True).fill("Ottawa is the capital city of Canada.")
        outcomes = []
        for city in ("Ottawa", "Toronto"):
            answer.fill(f"{city} is the capital of Canada.")
            expect(verdict).to_have_count(0)
            check.click()
            expect(verdict).to_be_visible()
            level = verdict.inner_text()
            print(f"{city} with Ottawa evidence: {level}", flush=True)
            outcomes.append(level)
        if "Low hallucination risk" not in outcomes[0] or "High hallucination risk" not in outcomes[1]:
            raise AssertionError("The API did not distinguish the two cities. Verify the deployed backend revision.")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
