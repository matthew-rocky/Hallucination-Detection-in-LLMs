"use client";

import type { LucideIcon } from "lucide-react";
import { BarChart3, Bot, Clipboard, Download, FileJson, FileText, Gauge, ListChecks, RefreshCcw, ShieldAlert, ShieldCheck, Table2, TrendingUp } from "lucide-react";
import { confidenceText, riskStats, riskTone, scoreText } from "@/lib/risk";
import { exportRun } from "@/lib/runs";
import type { AnalysisHistoryItem, DashboardState, DetectorResult, TabId } from "@/lib/types";
import { ComparisonTable } from "./ComparisonTable";
import { EmptyState } from "./EmptyState";
import { RiskBadge } from "./RiskBadge";
import { RiskChart } from "./RiskChart";

function compactText(value?: string | null, fallback = "No summary returned.") {
  const text = String(value || "").trim();
  return text || fallback;
}

function claimStatus(claim: Record<string, unknown>) {
  return String(claim.status ?? claim.verdict ?? claim.label ?? claim.assessment ?? "Unspecified");
}

function claimText(claim: Record<string, unknown>) {
  return String(claim.claim ?? claim.statement ?? claim.text ?? claim.question ?? "Claim finding returned");
}

function buildStats(run: AnalysisHistoryItem) {
  const { ordered, highest, lowest, avgRisk, spread, riskLabels } = riskStats(run.results);
  const claims = run.results.flatMap((result) => (result.claim_findings ?? []).map((claim) => ({ method: result.method_name, claim })));
  const claimCounts = claims.reduce<Record<string, number>>((counts, item) => {
    const status = claimStatus(item.claim);
    counts[status] = (counts[status] ?? 0) + 1;
    return counts;
  }, {});
  const evidenceCount = run.results.reduce((sum, result) => sum + (result.evidence?.length ?? 0), 0);
  const citationCount = run.results.reduce((sum, result) => sum + (result.citations?.length ?? 0), 0);
  return { ordered, highest, lowest, avgRisk: scoreText(avgRisk), claims, claimCounts, evidenceCount, citationCount, spread, riskLabels };
}

function finalRecommendation(highest?: DetectorResult) {
  if (!highest) return "No detector returned a risk estimate. Review the method explanations before relying on this answer.";
  if (highest.risk_label === "High") {
    return `Prioritize manual review of ${highest.method_name}. Treat the answer as high risk until the returned findings are resolved or independently verified.`;
  }
  if (highest.risk_label === "Medium") {
    return `Review the evidence and claim findings from ${highest.method_name} before relying on the answer.`;
  }
  return "Returned detector outputs indicate lower risk. Keep source-sensitive claims tied to evidence before export.";
}

function reportMarkdown(run: AnalysisHistoryItem) {
  const { ordered, highest, lowest, avgRisk, claimCounts, evidenceCount, citationCount, spread, riskLabels } = buildStats(run);
  const lines = [
    "# Hallucination Detection Report",
    "",
    `Mode: ${run.mode === "compare" ? "Compare Detectors" : "ASK Quick Mode"}`,
    `Detectors compared: ${run.results.length}`,
    `Selected methods: ${run.selected_methods.join(", ") || "N/A"}`,
    `Question: ${run.question || "N/A"}`,
    `Answer: ${run.answer || "N/A"}`,
    "",
    "## Executive Summary",
    `Highest-risk detector: ${highest ? `${highest.method_name} (${highest.risk_label}, ${scoreText(highest.risk_score)})` : "N/A"}`,
    `Lowest-risk detector: ${lowest ? `${lowest.method_name} (${lowest.risk_label}, ${scoreText(lowest.risk_score)})` : "N/A"}`,
    `Average risk score: ${avgRisk}`,
    `Risk distribution: Low ${run.summary?.low ?? 0}, Medium ${run.summary?.medium ?? 0}, High ${run.summary?.high ?? 0}`,
    "",
    "## Key Disagreements",
    spread != null
      ? `Risk labels returned: ${riskLabels.join(", ") || "N/A"}. Risk score spread: ${Math.round(spread)} points.`
      : "Fewer than two detectors returned scores, so there is no cross-detector disagreement to compare.",
    "",
    "## Claim Findings Summary",
    Object.keys(claimCounts).length
      ? Object.entries(claimCounts).map(([status, count]) => `- ${status}: ${count}`).join("\n")
      : "No claim findings were returned.",
    "",
    "## Evidence and Citations",
    `Evidence records returned: ${evidenceCount}`,
    `Citations returned: ${citationCount}`,
    "",
    "## Method Results",
    ...ordered.map((r) => `### ${r.method_name}
- Family: ${r.family}
- Risk: ${r.risk_label} (${scoreText(r.risk_score)})
- Confidence: ${confidenceText(r.confidence)}
- Summary: ${compactText(r.summary || r.explanation)}
- Evidence used: ${compactText(r.evidence_used, "N/A")}
- Limitations: ${compactText(r.limitations, "N/A")}${r.revised_answer ? `\n- Revised answer: ${r.revised_answer}` : ""}`),
    "",
    "## Final Review Recommendation",
    finalRecommendation(highest)
  ];
  return lines.join("\n");
}

function download(name: string, text: string, type: string) {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

function SummaryCard({ title, value, detail, icon: Icon, result }: { title: string; value: string | number; detail?: string; icon: LucideIcon; result?: DetectorResult }) {
  const tone = riskTone(result?.risk_label);
  return (
    <div className={`rounded-3xl bg-gradient-to-br ${tone.border} p-px ${tone.glow}`}>
      <div className="h-full rounded-3xl border border-white/10 bg-slate-950/75 p-5 backdrop-blur-xl">
        <p className="flex items-center gap-2 text-xs uppercase tracking-[0.18em] text-cyan-200"><Icon size={14} /> {title}</p>
        <p className="mt-4 text-3xl font-semibold text-white">{value}</p>
        {detail && <p className="mt-2 text-sm leading-6 text-slate-400">{detail}</p>}
      </div>
    </div>
  );
}

function MethodResultCard({ result }: { result: DetectorResult }) {
  const tone = riskTone(result.risk_label);
  const score = result.risk_score;
  return (
    <div className={`rounded-3xl bg-gradient-to-br ${tone.border} p-px`}>
      <div className="h-full rounded-3xl bg-slate-950/75 p-5 backdrop-blur-xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-white">{result.method_name}</h3>
            <p className="mt-1 text-xs text-slate-500">{result.family}</p>
          </div>
          <RiskBadge label={result.risk_label} />
        </div>
        <div className="mt-4 h-2 rounded-full bg-white/10">
          {score != null && <div className={`h-full rounded-full ${tone.fill}`} style={{ width: `${score}%` }} />}
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3 text-sm">
          <div className="rounded-2xl bg-white/5 p-3">
            <p className="text-xs uppercase tracking-[0.14em] text-slate-500">Risk</p>
            <p className="mt-1 font-semibold text-white">{scoreText(result.risk_score)}</p>
          </div>
          <div className="rounded-2xl bg-white/5 p-3">
            <p className="text-xs uppercase tracking-[0.14em] text-slate-500">Confidence</p>
            <p className="mt-1 font-semibold text-white">{confidenceText(result.confidence)}</p>
          </div>
        </div>
        <p className="mt-4 text-sm leading-6 text-slate-300">{compactText(result.summary || result.explanation)}</p>
        {result.evidence_used && <p className="mt-3 text-xs leading-5 text-slate-500">Evidence: {result.evidence_used}</p>}
      </div>
    </div>
  );
}

export function ReportPage({ state, setTab }: { state: DashboardState; setTab: (tab: TabId) => void }) {
  const run = state.run;
  if (!run?.results.length) {
    return (
      <EmptyState
        icon={Clipboard}
        title="No report available"
        message="Run ASK Quick Mode for a single-method review or Compare Detectors for a multi-method report."
        actions={
          <>
            <button onClick={() => setTab("askQuick")} className="rounded-2xl bg-cyan-300 px-4 py-3 text-sm font-semibold text-slate-950">Go to ASK Quick Mode</button>
            <button onClick={() => setTab("compareDetectors")} className="rounded-2xl bg-fuchsia-300/15 px-4 py-3 text-sm font-semibold text-fuchsia-100">Go to Compare Detectors</button>
          </>
        }
      />
    );
  }

  const md = reportMarkdown(run);
  const { ordered, highest, lowest, avgRisk, claims, claimCounts, evidenceCount, citationCount, spread, riskLabels } = buildStats(run);
  const multiple = run.results.length > 1;
  const exportJson = JSON.stringify(exportRun(run), null, 2);

  return (
    <div className="space-y-5">
      <div className="glass rounded-3xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-2xl font-semibold text-white">Report / Export</h1>
            <p className="mt-1 text-sm text-slate-400">{multiple ? "Full comparison report from the latest real detector outputs." : "Single-method report from the latest real detector output."}</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => navigator.clipboard.writeText(md)} className="inline-flex items-center gap-2 rounded-2xl bg-cyan-300 px-4 py-3 text-sm font-semibold text-slate-950"><Clipboard size={16} /> Copy Markdown</button>
            <button onClick={() => download("hallucination-report.json", exportJson, "application/json")} className="inline-flex items-center gap-2 rounded-2xl bg-white/10 px-4 py-3 text-sm font-semibold text-white"><FileJson size={16} /> Download JSON</button>
            <button onClick={() => download("hallucination-report.md", md, "text/markdown")} className="inline-flex items-center gap-2 rounded-2xl bg-fuchsia-300/15 px-4 py-3 text-sm font-semibold text-fuchsia-100"><Download size={16} /> Download Markdown</button>
          </div>
        </div>
      </div>

      <section className="glass glass-panel-ai rounded-3xl p-6">
        <p className="text-xs uppercase tracking-[0.22em] text-cyan-200">Executive summary</p>
        <h2 className="mt-3 text-2xl font-semibold text-white">{multiple ? `${run.results.length} detectors compared` : `${ordered[0]?.method_name} result`}</h2>
        <p className="mt-3 max-w-4xl text-sm leading-7 text-slate-300">
          {multiple && spread == null ? "Fewer than two methods returned a risk estimate." : multiple
            ? `The latest comparison returned ${run.results.length} detector outputs. ${highest?.method_name ?? "N/A"} has the highest returned risk, and ${lowest?.method_name ?? "N/A"} has the lowest returned risk.`
            : compactText(ordered[0]?.summary || ordered[0]?.explanation)}
        </p>
      </section>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-4">
        <SummaryCard title="Detectors" value={run.results.length} detail={multiple ? "Compared in latest run" : "Single selected detector"} icon={Gauge} />
        <SummaryCard title="Highest risk" value={highest ? scoreText(highest.risk_score) : "N/A"} detail={highest ? `${highest.method_name} - ${highest.risk_label}` : "N/A"} icon={ShieldAlert} result={highest} />
        <SummaryCard title="Lowest risk" value={lowest ? scoreText(lowest.risk_score) : "N/A"} detail={lowest ? `${lowest.method_name} - ${lowest.risk_label}` : "N/A"} icon={ShieldCheck} result={lowest} />
        <SummaryCard title="Average risk" value={avgRisk} detail={`Low ${run.summary?.low ?? 0} / Medium ${run.summary?.medium ?? 0} / High ${run.summary?.high ?? 0}`} icon={TrendingUp} />
      </div>

      <div className="glass rounded-3xl p-5">
        <h2 className="mb-4 flex items-center gap-2 text-xl font-semibold text-white"><BarChart3 className="text-cyan-100" size={20} /> Risk distribution</h2>
        <RiskChart results={run.results} />
      </div>

      <section className="space-y-4">
        <h2 className="flex items-center gap-2 text-xl font-semibold text-white"><FileText className="text-cyan-100" size={20} /> Method-by-method results</h2>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {ordered.map((result) => <MethodResultCard key={result.method_name} result={result} />)}
        </div>
      </section>

      <div className="glass rounded-3xl p-5">
        <h2 className="mb-4 flex items-center gap-2 text-xl font-semibold text-white"><Table2 className="text-cyan-100" size={20} /> Comparison table</h2>
        <ComparisonTable results={run.results} methods={state.methods} />
      </div>

      <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
        <section className="glass rounded-3xl p-5">
          <h2 className="text-xl font-semibold text-white">Key disagreements</h2>
          <div className="mt-4 space-y-3 text-sm leading-7 text-slate-300">
            {spread != null ? (
              <>
                <p><b className="text-white">Risk labels:</b> {riskLabels.join(", ") || "N/A"}</p>
                <p><b className="text-white">Risk spread:</b> {Math.round(spread)} points between {highest?.method_name ?? "N/A"} and {lowest?.method_name ?? "N/A"}.</p>
                {riskLabels.length > 1 ? <p>Detectors returned different risk labels, so review the method explanations before relying on one score.</p> : <p>Returned detectors share the same risk label; compare explanations and evidence for smaller differences.</p>}
              </>
            ) : (
              <p>Fewer than two detectors returned scores, so there is no cross-detector disagreement to compare.</p>
            )}
          </div>
        </section>

        <section className="glass rounded-3xl p-5">
          <h2 className="flex items-center gap-2 text-xl font-semibold text-white"><ListChecks className="text-cyan-100" size={20} /> Claim findings summary</h2>
          <div className="mt-4 space-y-3 text-sm leading-7 text-slate-300">
            <p><b className="text-white">Total claim findings:</b> {claims.length}</p>
            {Object.keys(claimCounts).length ? (
              <div className="flex flex-wrap gap-2">
                {Object.entries(claimCounts).map(([status, count]) => <span key={status} className="rounded-full bg-white/8 px-3 py-2 text-xs text-slate-200">{status}: {count}</span>)}
              </div>
            ) : <p>No claim findings were returned by the selected detector methods.</p>}
            {claims.slice(0, 3).map((item, index) => (
              <p key={`${item.method}-${index}`} className="rounded-2xl bg-white/5 p-3 text-xs leading-6 text-slate-400"><b className="text-slate-200">{item.method}:</b> {claimText(item.claim)}</p>
            ))}
          </div>
        </section>
      </div>

      <section className="glass rounded-3xl p-5">
        <h2 className="text-xl font-semibold text-white">Evidence and citation summary</h2>
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div className="rounded-2xl bg-white/5 p-4"><p className="text-xs uppercase tracking-[0.16em] text-slate-500">Evidence records</p><p className="mt-2 text-2xl font-semibold text-white">{evidenceCount}</p></div>
          <div className="rounded-2xl bg-white/5 p-4"><p className="text-xs uppercase tracking-[0.16em] text-slate-500">Citations</p><p className="mt-2 text-2xl font-semibold text-white">{citationCount}</p></div>
          <div className="rounded-2xl bg-white/5 p-4"><p className="text-xs uppercase tracking-[0.16em] text-slate-500">Claims checked</p><p className="mt-2 text-2xl font-semibold text-white">{run.summary?.claims_checked ?? claims.length}</p></div>
        </div>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
          {run.results.filter((result) => result.evidence_used).map((result) => (
            <p key={result.method_name} className="rounded-2xl bg-slate-950/35 p-3 text-xs leading-6 text-slate-400"><b className="text-slate-200">{result.method_name}:</b> {result.evidence_used}</p>
          ))}
        </div>
      </section>

      <section className="glass rounded-3xl p-5">
        <h2 className="text-xl font-semibold text-white">Final review recommendation</h2>
        <p className="mt-3 text-sm leading-7 text-slate-300">{finalRecommendation(highest)}</p>
      </section>

      <div className="glass rounded-3xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-semibold text-white">Next step</h2>
            <p className="mt-1 text-sm text-slate-400">Run another detector comparison without clearing the current form or results.</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button onClick={() => setTab("compareDetectors")} className="inline-flex items-center gap-2 rounded-2xl bg-cyan-300 px-5 py-3 text-sm font-semibold text-slate-950"><RefreshCcw size={16} /> Compare again</button>
            <button onClick={() => setTab("askQuick")} className="inline-flex items-center gap-2 rounded-2xl bg-white/10 px-4 py-3 text-sm font-semibold text-white"><Bot size={16} /> Back to ASK Quick Mode</button>
          </div>
        </div>
      </div>
    </div>
  );
}
