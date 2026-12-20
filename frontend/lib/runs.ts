import type { AnalysisHistoryItem, AnalyzePayload, AnalyzeResponse, DashboardState } from "./types";

// Bind exports to the supplied evidence without storing the raw files or text.
export async function inputManifest(request: AnalyzePayload, files: File[]) {
  const inputs: Array<[string, Blob]> = [];
  for (const field of ["source_text", "evidence_text", "sampled_answers_text"] as const) {
    if (request[field]) inputs.push([field, new Blob([request[field]])]);
  }
  files.forEach((file, index) => inputs.push([`files[${index}]`, file]));
  return Promise.all(inputs.map(async ([field, blob]) => {
    let sha256: string | null = null;
    try {
      if (globalThis.crypto?.subtle) {
        const hash = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
        sha256 = Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2, "0")).join("");
      }
    } catch {
      // A user may remove an uploaded file while the detector is running.
    }
    return { field, bytes: blob.size, sha256 };
  }));
}

// One immutable record per response. Do not retain uploaded files or the full
// source documents in session history, and never use draft fields for exports.
export function recordRun(request: AnalyzePayload, response: AnalyzeResponse): AnalysisHistoryItem {
  const compact = request.question.trim().replace(/\s+/g, " ");
  const top = response.results.reduce<AnalysisHistoryItem["top"]>((best, result) =>
    result.available && result.risk_score != null && result.risk_score > (best?.risk_score ?? -1) ? result : best,
    undefined
  );
  return {
    ...response,
    selected_methods: [...response.selected_methods],
    id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
    timestamp: new Date().toISOString(),
    question: request.question,
    answer: request.answer,
    question_preview: compact.length > 120 ? compact.slice(0, 119) + "..." : compact || "Untitled analysis",
    top
  };
}

export function exportRun(run: AnalysisHistoryItem) {
  const { mode, selected_methods, question, answer, summary, results, timestamp, warnings } = run;
  return { mode, selected_methods, question, answer, summary, results, timestamp, warnings,
    input_manifest: run.input_manifest };
}

export function invalidateRun(state: DashboardState): DashboardState {
  return { ...state, run: undefined, selectedResult: undefined, reviewingHistory: false, loading: false, error: "" };
}

export function displayRun(state: DashboardState, run: AnalysisHistoryItem, historical = false): DashboardState {
  return {
    ...state,
    run,
    reviewingHistory: historical,
    selectedResult: run.top ?? run.results[0],
    loading: false,
    error: run.warnings.join(" "),
    analysisHistory: historical ? state.analysisHistory : [run, ...state.analysisHistory].slice(0, 20),
    lastRunAt: historical ? state.lastRunAt : run.timestamp
  };
}
