import type { AnalysisHistoryItem, AnalyzePayload, AnalyzeResponse, DashboardState } from "./types";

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
  return { mode, selected_methods, question, answer, summary, results, timestamp, warnings };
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
