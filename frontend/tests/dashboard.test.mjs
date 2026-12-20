import assert from "node:assert/strict";
import test from "node:test";
import { analyze, getHealth } from "../lib/api.ts";
import {
  classifyClaim, confidenceText, fractionToPoints, getRiskTheme,
  normalizeResult, riskLabelFromScore, riskStats, scoreText
} from "../lib/risk.ts";
import { displayRun, exportRun, inputManifest, invalidateRun, recordRun } from "../lib/runs.ts";

test("report identifies evidence and upload content without copying private inputs", async () => {
  const inputs = await inputManifest({ source_text: "abc", evidence_text: "", sampled_answers_text: "abc" },
    [new File(["abc"], "sensitive-title.txt")]);
  assert.deepEqual(inputs.map(i => i.field), ["source_text", "sampled_answers_text", "files[0]"]);
  assert.ok(inputs.every(i => i.bytes === 3 && i.sha256 ===
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
  assert.equal(JSON.stringify(inputs).includes("sensitive-title"), false);
  assert.notEqual((await inputManifest({ source_text: "xyz" }, []))[0].sha256, inputs[0].sha256);
});

function result(name, risk) {
  return normalizeResult({ method_name: name, risk_score: risk, available: risk != null, confidence: null });
}

test("claim status matches exact verdicts, never positive substrings", () => {
  for (const status of ["supported", "verified", "abstractly_supported"]) assert.equal(classifyClaim(status), "supported");
  for (const status of ["weakly supported", "weakly_supported", "Partially-supported", "unclear"]) assert.equal(classifyClaim(status), "mixed");
  for (const status of ["unsupported", "unverified", "unresolved", "not_checked", "unknown"]) assert.equal(classifyClaim(status), "insufficient");
  assert.equal(classifyClaim("contradicted"), "high");
  assert.equal(classifyClaim("low_risk"), "low");
});

test("unavailable scores never receive a low risk theme or fabricated confidence", () => {
  const raw = { ...result("missing", null), confidence: 1, risk_label: "Low", score: 0 };
  const missing = normalizeResult(raw);
  assert.equal(missing.score, null);
  assert.equal(missing.risk_score, null);
  assert.equal(getRiskTheme(missing.risk_score, missing.risk_label).level, "unavailable");
  assert.equal(getRiskTheme(null, "Not Available").level, "unavailable");
  assert.equal(getRiskTheme(0, "Low").level, "low");
  assert.equal(confidenceText(missing.confidence), "N/A");
  assert.equal(scoreText(missing.risk_score), "N/A");
});

test("points, confidence and canonical score use explicit units including 0 and 1", () => {
  assert.equal(scoreText(1), "1");
  assert.equal(scoreText(0), "0");
  assert.equal(scoreText(NaN), "N/A");
  assert.equal(fractionToPoints(1), 100);
  assert.equal(normalizeResult({ score: 0.01, available: true }).risk_score, 1);
  assert.equal(normalizeResult({ score: 1, available: true }).risk_score, 100);
  assert.equal(confidenceText(0), "0%");
  assert.equal(confidenceText(0.7), "70%");
  assert.equal(confidenceText(null), "N/A");
});

test("only a calibrated backend can supply a confidence percentage", () => {
  const raw = { available: true, risk_score: 42, confidence: 0.83 };
  assert.equal(normalizeResult(raw).confidence, null);
  assert.equal(normalizeResult({ ...raw, metadata: { calibration: "band-reliability-v1" } }).confidence, 0.83);
});

test("fallback thresholds match the backend, preserving the original label across rounding", () => {
  assert.deepEqual([0, 33, 33.1, 66, 66.1, 100, null].map(riskLabelFromScore),
    ["Low", "Low", "Medium", "Medium", "High", "High", "Not Available"]);
  assert.equal(normalizeResult({ score: 0.6601, risk_score: 66, risk_label: "High" }).risk_label, "High");
});

test("rankings ignore unavailable detectors and retain their explanations", () => {
  const unavailable = result("no match", null);
  const stats = riskStats([result("a", 10), unavailable, result("b", 80)]);
  assert.equal(stats.highest.method_name, "b");
  assert.equal(stats.lowest.method_name, "a");
  assert.equal(stats.spread, 70);
  assert.equal(stats.avgRisk, 45);
  assert.deepEqual(stats.riskLabels, ["High", "Low"]);
  assert.equal(stats.ordered.at(-1), unavailable);
  assert.equal(riskStats([unavailable, result("a", 0)]).spread, null);
});

test("all-unavailable runs have no average, extremes or recommendation input", () => {
  const stats = riskStats([result("a", null), result("b", null)]);
  assert.equal(stats.avgRisk, null);
  assert.equal(stats.spread, null);
  assert.equal(stats.highest, undefined);
  assert.equal(stats.lowest, undefined);
});

test("editing invalidates results, and opening history exports the original inputs", () => {
  const request = { question: "Initial question", answer: "Original", source_text: "Private source" };
  const response = {
    mode: "compare", selected_methods: ["A", "B"], summary: { avg_risk: 12 },
    results: [result("A", null), result("B", 12)], warnings: ["A unavailable"]
  };
  const first = recordRun(request, response);
  const reviewed = displayRun({ analysisHistory: [] }, first);
  assert.equal(reviewed.selectedResult.method_name, "B");
  const edited = { ...invalidateRun(reviewed), answer: "Different draft" };
  assert.equal(edited.selectedResult, undefined);
  assert.equal(edited.run, undefined);
  request.answer = "Changed";
  response.selected_methods.push("C");
  const reopened = displayRun(edited, edited.analysisHistory[0], true);
  const report = exportRun(reopened.run);
  assert.equal(reopened.answer, "Different draft");
  assert.equal(report.answer, "Original");
  assert.deepEqual(report.selected_methods, ["A", "B"]);
  assert.equal(report.source_text, undefined);
  assert.equal(reopened.analysisHistory.length, 1);
});

test("an unavailable response with warnings remains inspectable", () => {
  const run = recordRun({ question: "Q", answer: "A" }, {
    ok: false, selected_methods: ["A"], results: [result("A", null)], warnings: ["Unavailable"]
  });
  const state = displayRun({ analysisHistory: [] }, run);
  assert.equal(state.selectedResult.available, false);
  assert.equal(run.top, undefined);
  assert.equal(state.error, "Unavailable");
});

test("a cold backend can recover during startup", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => Response.json({ ok: true }));
  mock.mock.mockImplementationOnce(async () => new Response(null, { status: 503 }));
  assert.equal((await getHealth()).ok, true);
  assert.equal(mock.mock.callCount(), 2);
});

test("analysis POSTs surface validation details without retrying", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => Response.json({ detail: "Source required" }, { status: 422 }));
  await assert.rejects(analyze({}), /Source required/);
  assert.equal(mock.mock.callCount(), 1);
});

test("aborting an obsolete request also cancels its fetch", async (t) => {
  const controller = new AbortController();
  const mock = t.mock.method(globalThis, "fetch", (_, { signal }) =>
    new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true })));
  const pending = analyze({}, controller.signal);
  controller.abort();
  await assert.rejects(pending);
  assert.equal(mock.mock.calls[0].arguments[1].signal.aborted, true);
});
