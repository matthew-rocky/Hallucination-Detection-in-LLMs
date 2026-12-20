"""Exercise the dashboard HTTP contract without downloading model weights."""

import json
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from backend import main
from backend.services.detector_service import METHOD_RUNNERS
from retrieval.embeddings import TfidfEmbedder


RETRIEVAL = "Retrieval-Grounded Checker"
INTERNAL = "Internal-Signal Baseline"
FACT = "The archive is located in Ottawa."


class AnalysisAPITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)
        main.limiter.reset()
        embedder = patch("retrieval.indexing.make_embedder", return_value=TfidfEmbedder())
        embedder.start()
        self.addCleanup(embedder.stop)

    def upload(self, *files, **fields):
        return self.client.post(
            "/api/upload-analyze",
            data={"answer": FACT, "selected_methods": json.dumps([RETRIEVAL]), **fields},
            files=[("files", (name, data)) for name, data in files],
        )

    def test_upload_only_preserves_file_citation_and_indexes_exactly_once(self):
        response = self.upload(("archive.txt", FACT.encode()))
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["ok"], data)
        result = data["results"][0]
        self.assertEqual(result["metadata"]["document_count"], 1)
        self.assertEqual(result["citations"][0]["title"], "archive.txt")
        self.assertEqual(result["risk_label"], "Low")

    def test_structured_uploads_work_with_pasted_evidence(self):
        response = self.upload(
            ("archive.MD", FACT.encode()),
            ("one.json", b'{"place":"Ottawa"}'),
            ("two.jsonl", b'{"date":2021}\n{"date":2022}'),
            evidence_text="The collection opened last year.",
        )
        data = response.json()
        self.assertTrue(data["ok"], data)
        self.assertEqual(data["results"][0]["metadata"]["document_count"], 4)

    def test_bad_evidence_cannot_silently_drop_out_of_batch(self):
        for filename, content in [
            ("empty.txt", b" "),
            ("binary.md", b"\xff"),
            ("invalid.json", b"{"),
            ("partial.jsonl", b"{}\n{"),
            ("bad.pdf", b"not a PDF"),
        ]:
            with self.subTest(filename=filename):
                response = self.upload(("archive.txt", FACT.encode()), (filename, content))
                self.assertEqual(response.status_code, 422)
                self.assertIn("File 2", response.json()["detail"])
                self.assertNotIn(filename, response.text)

    def test_unsupported_document_rejected(self):
        self.assertEqual(self.upload(("file.docx", b"test")).status_code, 415)
        self.assertEqual(self.upload(("file.txt", b"test"), selected_methods=json.dumps([INTERNAL])).status_code, 422)

    def test_request_limits_apply_to_json_and_multipart(self):
        text = "a" * main.MAX_ANALYZE_TEXT_LENGTH
        payload = {"answer": FACT, "question": text, "selected_methods": [RETRIEVAL]}
        self.assertEqual(self.client.post("/api/analyze", json=payload).status_code, 413)
        self.assertEqual(self.upload(("a.txt", b"test"), question=text).status_code, 413)

    def test_request_size_is_checked_before_parsing_and_on_streaming_bodies(self):
        with patch.object(main, "MAX_REQUEST_OVERHEAD", 32):
            for content in (b"x" * 64, iter([b"x" * 20, b"x" * 20])):
                response = self.client.post("/api/analyze", headers={"content-type": "application/json"}, content=content)
                self.assertEqual(response.status_code, 413)

    def test_file_count_per_file_total_bytes_and_extracted_text(self):
        file = ("archive.txt", b"four")
        self.assertEqual(self.upload(*([file] * (main.MAX_UPLOAD_FILES + 1))).status_code, 413)
        with patch.object(main, "MAX_UPLOAD_FILE_BYTES", 3):
            self.assertEqual(self.upload(file).status_code, 413)
        with patch.object(main, "MAX_UPLOAD_TOTAL_BYTES", 7):
            self.assertEqual(self.upload(file, file).status_code, 413)
        with patch.object(main, "MAX_UPLOAD_CHARS", 7):
            self.assertEqual(self.upload(file, file).status_code, 413)

    def test_invalid_selection_never_runs_an_unrequested_detector(self):
        for selection in ([], ["typo"], [INTERNAL, "typo"], [INTERNAL, RETRIEVAL]):
            response = self.client.post("/api/analyze", json={"answer": FACT, "selected_methods": selection})
            self.assertEqual(response.status_code, 422)
        for invalid in ("broken", "{}", '["unknown"]', "[null]"):
            self.assertEqual(self.upload(("a.txt", b"x"), selected_methods=invalid).status_code, 422)
        self.assertEqual(self.upload(("a.txt", b"x"), mode="bogus").status_code, 422)

    def test_failed_detector_reports_no_score_and_no_private_error(self):
        failure = Mock(side_effect=RuntimeError("private diagnostic"))
        with patch.dict(METHOD_RUNNERS, {INTERNAL: failure}):
            response = self.client.post("/api/analyze", json={"answer": FACT, "selected_methods": [INTERNAL]})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("private diagnostic", response.text)
        data = response.json()
        self.assertFalse(data["ok"])
        self.assertTrue(data["warnings"])
        self.assertIsNone(data["summary"]["avg_risk"])
        self.assertEqual(data["summary"]["low"], 0)
        self.assertIsNone(data["results"][0]["risk_score"])

    def test_partial_completion_keeps_valid_results_and_deduplicates_methods(self):
        failure = Mock(side_effect=RuntimeError("private diagnostic"))
        with patch.dict(METHOD_RUNNERS, {INTERNAL: failure}):
            response = self.client.post("/api/analyze", json={
                "mode": "compare",
                "answer": FACT,
                "evidence_text": FACT,
                "selected_methods": [INTERNAL, RETRIEVAL, INTERNAL],
            })
        failure.assert_called_once()
        data = response.json()
        self.assertTrue(data["ok"], data)
        self.assertEqual(len(data["warnings"]), 1)
        self.assertEqual(data["summary"]["method_count"], 2)
        valid = next(r for r in data["results"] if r["available"])
        self.assertEqual(data["summary"]["avg_risk"], valid["risk_score"])
