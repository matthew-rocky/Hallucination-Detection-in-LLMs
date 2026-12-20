import type { DetectorResult } from "./types";

export function normalizeRiskLabel(value?: string | null) {
  const compact = String(value ?? "").trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (compact === "low" || compact === "low_risk") return "Low";
  if (compact === "medium" || compact === "medium_risk") return "Medium";
  if (compact === "high" || compact === "high_risk") return "High";
  return value ? String(value) : "Not Available";
}

export function riskTone(label?: string | null) {
  const normalized = normalizeRiskLabel(label).toLowerCase();
  if (normalized === "low") {
    return {
      border: "from-emerald-300/70 via-teal-300/30 to-cyan-300/20",
      glow: "shadow-[0_0_46px_rgba(16,185,129,0.18)]",
      fill: "bg-gradient-to-r from-emerald-300 to-teal-300",
      text: "text-emerald-100",
      soft: "bg-emerald-300/10 text-emerald-100",
      score: 28
    };
  }
  if (normalized === "high") {
    return {
      border: "from-rose-300/80 via-pink-400/35 to-cyan-300/20",
      glow: "shadow-[0_0_50px_rgba(244,63,94,0.20)]",
      fill: "bg-gradient-to-r from-rose-300 to-pink-400",
      text: "text-rose-100",
      soft: "bg-rose-300/10 text-rose-100",
      score: 88
    };
  }
  return {
    border: "from-amber-300/70 via-orange-300/30 to-cyan-300/20",
    glow: "shadow-[0_0_46px_rgba(251,191,36,0.18)]",
    fill: "bg-gradient-to-r from-amber-300 to-orange-300",
    text: "text-amber-100",
    soft: "bg-amber-300/10 text-amber-100",
    score: 58
  };
}

// The API returns risk_score in points and score/confidence as fractions.
// Values of 0 and 1 are valid in both scales. Never infer units from magnitude.
export function normalizeRiskScore(value?: number | null): number | null {
  return value != null && Number.isFinite(value) && value >= 0 && value <= 100 ? value : null;
}

export function fractionToPoints(value?: number | null) {
  return value == null ? null : normalizeRiskScore(value * 100);
}

export function scoreText(score?: number | null) {
  const points = normalizeRiskScore(score);
  return points == null ? "N/A" : String(Math.round(points));
}

export function confidenceText(confidence?: number | null) {
  const points = fractionToPoints(confidence);
  return points == null ? "N/A" : Math.round(points) + "%";
}

export function riskLabelFromScore(score?: number | null) {
  if (score == null || normalizeRiskScore(score) == null) return "Not Available";
  if (score > 66) return "High";
  if (score > 33) return "Medium";
  return "Low";
}

export function classifyClaim(status: string) {
  const key = status.trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (["supported", "abstractly_supported", "verified", "pass"].includes(key)) return "supported";
  if (["contradicted", "contradiction", "high_risk", "high", "fail", "false", "mismatch"].includes(key)) return "high";
  if (["mixed", "weakly_supported", "weak", "unclear", "medium_risk", "medium", "partial", "partially_supported"].includes(key)) return "mixed";
  if (["low_risk", "low"].includes(key)) return "low";
  return "insufficient";
}

export function normalizeResult(result: DetectorResult): DetectorResult {
  const risk = result.available === false || result.runtime_status === "unavailable"
    ? null
    : normalizeRiskScore(result.risk_score) ?? fractionToPoints(result.score);
  const label = normalizeRiskLabel(result.risk_label || result.label);
  const riskLabel = risk != null && ["Low", "Medium", "High"].includes(label) ? label : riskLabelFromScore(risk);
  return {
    ...result,
    available: risk != null,
    risk_score: risk,
    score: risk == null ? null : result.score ?? risk / 100,
    risk_label: riskLabel,
    label: riskLabel,
    confidence: risk == null || result.metadata?.calibration !== "band-reliability-v1" ||
      fractionToPoints(result.confidence) == null ? null : result.confidence
  };
}

export function riskStats(results: DetectorResult[]) {
  const ranked = results
    .filter((r): r is DetectorResult & { risk_score: number } => r.available !== false && normalizeRiskScore(r.risk_score) != null)
    .sort((a, b) => b.risk_score - a.risk_score);
  const highest = ranked[0];
  const lowest = ranked[ranked.length - 1];
  const avgRisk = ranked.length ? ranked.reduce((sum, r) => sum + r.risk_score, 0) / ranked.length : null;
  const spread = ranked.length > 1 ? highest.risk_score - lowest.risk_score : null;
  const riskLabels = Array.from(new Set(ranked.map((r) => r.risk_label)));
  const ordered = [...ranked, ...results.filter((r) => r.available === false || normalizeRiskScore(r.risk_score) == null)];
  return { ordered, highest, lowest, avgRisk, spread, riskLabels };
}

export function getRiskTheme(score?: number | null, label?: string | null) {
  const normalizedScore = normalizeRiskScore(score);
  const cleanLabel = normalizeRiskLabel(label);
  const respectedLabel = cleanLabel === "Low" || cleanLabel === "Medium" || cleanLabel === "High" ? cleanLabel : riskLabelFromScore(normalizedScore);
  if (respectedLabel === "Not Available") {
    return {
      level: "unavailable" as const,
      label: "Not Available",
      text: "text-slate-200",
      strongText: "text-slate-300",
      bg: "bg-white/5",
      border: "border-white/10",
      glow: "",
      ring: "ring-white/10",
      gradient: "from-slate-500 via-slate-400 to-slate-500",
      badge: "border border-white/10 bg-white/5 text-slate-200",
      iconBg: "bg-white/5",
      aura: "bg-white/5",
      stroke: "#94a3b8",
      levelText: "Risk unavailable",
      score: null
    };
  }
  if (respectedLabel === "High") {
    return {
      level: "high" as const,
      label: "High",
      text: "text-rose-100",
      strongText: "text-rose-300",
      bg: "bg-rose-500/10",
      border: "border-rose-300/30",
      glow: "shadow-[0_0_70px_rgba(244,63,94,0.28)]",
      ring: "ring-rose-300/35",
      gradient: "from-rose-500 via-red-400 to-pink-400",
      badge: "border border-rose-300/30 bg-rose-500/15 text-rose-100 shadow-[0_0_24px_rgba(244,63,94,0.22)]",
      iconBg: "bg-rose-500/15",
      aura: "bg-rose-500/24",
      stroke: "#fb7185",
      levelText: "High hallucination risk",
      score: normalizedScore
    };
  }
  if (respectedLabel === "Medium") {
    return {
      level: "medium" as const,
      label: "Medium",
      text: "text-amber-100",
      strongText: "text-yellow-300",
      bg: "bg-amber-400/10",
      border: "border-amber-300/35",
      glow: "shadow-[0_0_70px_rgba(251,191,36,0.26)]",
      ring: "ring-amber-300/35",
      gradient: "from-yellow-300 via-amber-300 to-orange-400",
      badge: "border border-amber-300/35 bg-amber-400/15 text-yellow-100 shadow-[0_0_24px_rgba(251,191,36,0.22)]",
      iconBg: "bg-amber-400/15",
      aura: "bg-amber-400/22",
      stroke: "#facc15",
      levelText: "Needs review",
      score: normalizedScore
    };
  }
  return {
    level: "low" as const,
    label: "Low",
    text: "text-emerald-100",
    strongText: "text-emerald-300",
    bg: "bg-emerald-400/10",
    border: "border-emerald-300/30",
    glow: "shadow-[0_0_70px_rgba(16,185,129,0.24)]",
    ring: "ring-emerald-300/35",
    gradient: "from-emerald-300 via-teal-300 to-cyan-300",
    badge: "border border-emerald-300/30 bg-emerald-400/15 text-emerald-100 shadow-[0_0_24px_rgba(16,185,129,0.18)]",
    iconBg: "bg-emerald-400/15",
    aura: "bg-emerald-400/20",
    stroke: "#34d399",
    levelText: "Low hallucination risk",
    score: normalizedScore
  };
}
