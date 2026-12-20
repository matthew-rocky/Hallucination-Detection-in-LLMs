import type { AnalyzePayload, AnalyzeResponse, FieldSpec, Health, MethodInfo, SampleCase } from "./types";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";
const BACKEND_COMMAND = "python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000";

const ANALYZE_TIMEOUT_MS = 90000;

async function responseBody<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : `Request failed with ${response.status}`);
  }
  return response.json() as Promise<T>;
}

function connectionError() {
  return new Error(/^https?:\/\/(localhost|127\.0\.0\.1)(:|\/|$)/.test(API_BASE)
    ? `Backend offline or unreachable at ${API_BASE}. Start it with: ${BACKEND_COMMAND}`
    : "The demo server is unreachable. Please try again in a moment.");
}

// Sleeping demo instances may take a minute to wake. Only retry read-only
// initialization requests. Never repeat an analysis or an upload implicitly.
async function request<T>(path: string, signal?: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(ANALYZE_TIMEOUT_MS);
  const active = signal ? AbortSignal.any([signal, timeout]) : timeout;
  for (let attempt = 0; ; attempt++) {
    let response: Response | undefined;
    try {
      response = await fetch(`${API_BASE}${path}`, { signal: active });
    } catch {
      if (active.aborted) throw connectionError();
    }
    if (response && ![502, 503, 504].includes(response.status)) return responseBody<T>(response);
    if (attempt >= 6) throw connectionError();
    await new Promise((resolve) => setTimeout(resolve, 1000 * Math.pow(2, attempt)));
    if (active.aborted) throw connectionError();
  }
}

async function requestAnalyze<T>(path: string, init: RequestInit, signal?: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(ANALYZE_TIMEOUT_MS);
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout
    });
  } catch {
    if (timeout.aborted) throw new Error("The request timed out while waiting for the demo server. Please try again in a moment.");
    throw connectionError();
  }
  return responseBody<T>(response);
}

export function getHealth(signal?: AbortSignal) {
  return request<Health>("/health", signal);
}

export function getMethods(signal?: AbortSignal) {
  return request<MethodInfo[]>("/api/methods", signal);
}

export function getFields(signal?: AbortSignal) {
  return request<Record<string, FieldSpec>>("/api/fields", signal);
}

export function getSamples(signal?: AbortSignal) {
  return request<SampleCase[]>("/api/samples", signal);
}

export function getSamplePairs(signal?: AbortSignal) {
  return request<Record<string, { low?: SampleCase | null; high?: SampleCase | null }>>("/api/sample-pairs", signal);
}

export function analyze(payload: AnalyzePayload, signal?: AbortSignal) {
  return requestAnalyze<AnalyzeResponse>("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  }, signal);
}

export async function uploadAnalyze(payload: AnalyzePayload, files: File[], signal?: AbortSignal) {
  const form = new FormData();
  form.append("mode", payload.mode);
  form.append("selected_methods", JSON.stringify(payload.selected_methods));
  form.append("question", payload.question);
  form.append("answer", payload.answer);
  form.append("source_text", payload.source_text);
  form.append("evidence_text", payload.evidence_text);
  form.append("sampled_answers_text", payload.sampled_answers_text);
  files.forEach((file) => form.append("files", file));

  return requestAnalyze<AnalyzeResponse>("/api/upload-analyze", { method: "POST", body: form }, signal);
}
