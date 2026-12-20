"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import { analyze, getFields, getHealth, getMethods, getSamplePairs, getSamples, uploadAnalyze } from "@/lib/api";
import { fallbackFields, fallbackMethods } from "@/lib/methodFallback";
import { normalizeResult, normalizeRiskLabel } from "@/lib/risk";
import { displayRun, inputManifest, invalidateRun, recordRun } from "@/lib/runs";
import type { AnalysisHistoryItem, AnalyzePayload, DashboardState, SampleCase, StudioForm, TabId } from "@/lib/types";
import { AnalyzePage } from "./AnalyzePage";
import { AskStudioPage } from "./AskStudioPage";
import { ColdStartNotice } from "./ColdStartNotice";
import { ErrorBanner } from "./ErrorBanner";
import { LoadingState } from "./LoadingState";
import { MethodFlowPage } from "./MethodFlowPage";
import { MethodLibraryPage } from "./MethodLibraryPage";
import { MobileNav } from "./MobileNav";
import { OverviewPage } from "./OverviewPage";
import { ReportPage } from "./ReportPage";
import { ResultsPage } from "./ResultsPage";
import { SamplesPage } from "./SamplesPage";
import { Sidebar } from "./Sidebar";
import { TopStatusBar } from "./TopStatusBar";

const initialState: DashboardState = {
  activeTab: "overview",
  backendOnline: false,
  backendMessage: "Checking backend...",
  methods: fallbackMethods,
  samples: [],
  samplePairs: {},
  fields: fallbackFields,
  mode: "quick",
  selectedMethods: [fallbackMethods[0].name],
  uploadedFiles: [],
  loadedSample: undefined,
  question: "",
  answer: "",
  source_text: "",
  evidence_text: "",
  sampled_answers_text: "",
  analysisHistory: [],
  loading: false,
  error: "",
  lastRunAt: undefined
};

export function AppShell() {
  const [state, setState] = useState<DashboardState>(initialState);
  const [coldStart, setColdStart] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const activeRequest = useRef<AbortController | null>(null);

  useEffect(() => {
    const init = new AbortController();
    const timer = window.setTimeout(() => setColdStart(true), 8000);
    refreshBackend(init.signal).finally(() => {
      window.clearTimeout(timer);
      if (!init.signal.aborted) setColdStart(false);
    });
    return () => {
      init.abort();
      activeRequest.current?.abort();
      window.clearTimeout(timer);
    };
  }, []);

  const refreshBackend = async (signal: AbortSignal) => {
    const [healthRes, methodsRes, fieldsRes, samplesRes, pairsRes] = await Promise.allSettled([
      getHealth(signal), getMethods(signal), getFields(signal), getSamples(signal), getSamplePairs(signal)
    ]);
    if (signal.aborted) return;
    const health = healthRes.status === "fulfilled" ? healthRes.value : undefined;
    const methods = methodsRes.status === "fulfilled" && methodsRes.value.length ? methodsRes.value : fallbackMethods;
    const fields = fieldsRes.status === "fulfilled" ? { ...fallbackFields, ...fieldsRes.value } : fallbackFields;
    const samples = samplesRes.status === "fulfilled" ? samplesRes.value : [];
    const samplePairs = pairsRes.status === "fulfilled" ? pairsRes.value : {};
    const failures = [healthRes, methodsRes, fieldsRes, samplesRes, pairsRes]
      .filter((item): item is PromiseRejectedResult => item.status === "rejected")
      .map((item) => item.reason instanceof Error ? item.reason.message : "A backend request failed.");
    setState((current) => ({
      ...current,
      backendOnline: Boolean(health?.ok),
      backendMessage: health?.message ?? "Backend offline",
      methods,
      fields,
      samples,
      samplePairs,
      selectedMethods: currentSelection(current.selectedMethods, methods),
      error: failures.length && !health?.ok ? failures[0] : ""
    }));
  };

  const currentSelection = (selection: string[], methods: typeof fallbackMethods) => {
    const valid = Array.from(new Set(selection.filter((name) => methods.some((m) => m.name === name))));
    return valid.length ? valid : [methods[0]?.name ?? fallbackMethods[0].name];
  };

  const cancelRequest = () => {
    if (activeRequest.current) {
      activeRequest.current.abort();
      activeRequest.current = null;
      setColdStart(false);
    }
  };

  const edit = (changes: Partial<DashboardState>) => {
    cancelRequest();
    setState((s) => ({ ...invalidateRun(s), loadedSample: undefined, ...changes }));
  };

  const setTab = (activeTab: TabId) => {
    if (activeTab === "askQuick" || activeTab === "compareDetectors") {
      const mode = activeTab === "askQuick" ? "quick" : "compare";
      if (state.mode !== mode || state.reviewingHistory) {
        edit({
          activeTab, mode,
          selectedMethods: mode === "quick" ? state.selectedMethods.slice(0, 1) : state.selectedMethods,
          uploadedFiles: mode === "quick" ? [] : state.uploadedFiles
        });
        return;
      }
    }
    setState((s) => ({ ...s, activeTab }));
  };
  const setField = (key: keyof StudioForm, value: string) => edit({ [key]: value });

  const toggleMethod = (method: string) => {
    const selected = state.mode === "quick" ? [method] : state.selectedMethods.includes(method)
      ? state.selectedMethods.filter((item) => item !== method) : [...state.selectedMethods, method];
    const selectedMethods = selected.length ? selected : [method];
    if (selectedMethods.join() === state.selectedMethods.join()) return;
    const uploads = state.methods.some((item) => selectedMethods.includes(item.name) && item.supports_uploads);
    edit({ selectedMethods, uploadedFiles: uploads ? state.uploadedFiles : [] });
  };

  const clear = () => edit({ question: "", answer: "", source_text: "", evidence_text: "", sampled_answers_text: "", uploadedFiles: [] });

  const payload = useMemo(() => ({
    mode: state.mode,
    selected_methods: state.selectedMethods,
    question: state.question,
    answer: state.answer,
    source_text: state.source_text,
    evidence_text: state.evidence_text,
    sampled_answers_text: state.sampled_answers_text
  }), [state.mode, state.selectedMethods, state.question, state.answer, state.source_text, state.evidence_text, state.sampled_answers_text]);

  const submit = async (request: AnalyzePayload, files: File[]) => {
    if (!state.backendOnline) return;
    cancelRequest();
    const controller = new AbortController();
    activeRequest.current = controller;
    const timer = window.setTimeout(() => {
      if (!controller.signal.aborted) setColdStart(true);
    }, 8000);
    setState((s) => ({ ...invalidateRun(s), loading: true }));
    try {
      const response = files.length
        ? await uploadAnalyze(request, files, controller.signal)
        : await analyze(request, controller.signal);
      if (controller.signal.aborted) return;
      if (!response.results.length) {
        setState((s) => ({ ...s, loading: false, error: response.warnings.join(" ") || "No detector results were returned." }));
        return;
      }
      const run = recordRun(request, { ...response, results: response.results.map(normalizeResult) });
      run.input_manifest = await inputManifest(request, files);
      if (controller.signal.aborted) return;
      setState((s) => ({
        ...displayRun(s, run),
        activeTab: request.mode === "compare" && s.activeTab === "compareDetectors" ? "report" : s.activeTab
      }));
    } catch (exc) {
      if (!controller.signal.aborted) {
        setState((s) => ({ ...s, loading: false, error: exc instanceof Error ? exc.message : "Analysis failed." }));
      }
    } finally {
      window.clearTimeout(timer);
      if (activeRequest.current === controller) {
        activeRequest.current = null;
        setColdStart(false);
      }
    }
  };

  const runAnalysis = () => submit(payload, state.uploadedFiles);

  const loadSample = (sample: SampleCase, tab: "askQuick" | "compareDetectors" = "askQuick") => {
    const method = sample.recommended_methods?.[0] ?? sample.method_targets?.[0] ?? fallbackMethods[0].name;
    const request: AnalyzePayload = {
      mode: tab === "compareDetectors" ? "compare" : "quick",
      selected_methods: tab === "compareDetectors" ? currentSelection([...(sample.recommended_methods ?? []), ...(sample.method_targets ?? [])], state.methods) : [method],
      question: sample.question,
      answer: sample.answer,
      source_text: sample.source_text,
      evidence_text: sample.evidence_text,
      sampled_answers_text: sample.answer_samples || sample.sampled_answers_text || ""
    };
    const { selected_methods, ...fields } = request;
    edit({ ...fields, activeTab: tab, selectedMethods: selected_methods, uploadedFiles: [], loadedSample: sample });
    return request;
  };

  const runSample = (sample: SampleCase) => submit(loadSample(sample), []);

  const quickLoadSample = () => {
    const sample = state.samples[0];
    if (sample) loadSample(sample, "askQuick");
    else setTab("samples");
  };

  const compareLoadSample = () => {
    const sample = state.samples[0];
    if (sample) loadSample(sample, "compareDetectors");
    else setTab("samples");
  };

  const loadRiskSample = (risk: "Low" | "High", tab: "askQuick" | "compareDetectors" = "askQuick") => {
    const selected = state.selectedMethods[0];
    const sample =
      state.samples.find((item) => normalizeRiskLabel(item.risk_level) === risk && (item.method_targets?.includes(selected) || item.recommended_methods?.includes(selected))) ??
      state.samples.find((item) => normalizeRiskLabel(item.risk_level) === risk);
    if (sample) loadSample(sample, tab);
    else setTab("samples");
  };

  const setSelectedResult = (name: string) => {
    setState((s) => ({ ...s, selectedResult: s.run?.results.find((result) => result.method_name === name) }));
  };

  const openHistory = (item: AnalysisHistoryItem) => {
    cancelRequest();
    setState((s) => ({ ...displayRun(s, item, true), activeTab: "results" }));
  };

  const selectFlowMethod = (name: string) => edit({ selectedMethods: [name], uploadedFiles: [] });
  const runFirstSample = () => state.samples.length ? runSample(state.samples[0]) : setTab("samples");

  const page = {
    overview: <OverviewPage state={state} setTab={setTab} loadSample={quickLoadSample} openHistory={openHistory} />,
    askQuick: <AskStudioPage state={state} setField={setField} toggleMethod={toggleMethod} run={runAnalysis} loadRiskSample={loadRiskSample} loadSelectedSample={(sample) => loadSample(sample, "askQuick")} runSample={runSample} setTab={setTab} />,
    compareDetectors: <AnalyzePage state={state} fields={state.fields} files={state.uploadedFiles} toggleMethod={toggleMethod} setField={setField} setFiles={(uploadedFiles) => edit({ uploadedFiles })} clear={clear} run={runAnalysis} loadSample={compareLoadSample} />,
    samples: <SamplesPage state={state} loadSample={loadSample} runSample={runSample} />,
    results: <ResultsPage state={state} setSelectedResult={setSelectedResult} setTab={setTab} loadRiskSample={loadRiskSample} />,
    flow: <MethodFlowPage state={state} selectMethod={selectFlowMethod} />,
    library: <MethodLibraryPage state={state} />,
    report: <ReportPage state={state} setTab={setTab} />
  }[state.activeTab];

  return (
    <main className="relative z-10 flex min-h-screen w-full gap-5 p-3 md:p-5">
      <Sidebar activeTab={state.activeTab} onTabChange={setTab} state={state} onRunSample={runFirstSample} />
      <div className="min-w-0 flex-1 space-y-5">
        <TopStatusBar online={state.backendOnline} methodCount={state.methods.length} mode={state.mode} selectedCount={state.selectedMethods.length} onOpenMenu={() => setMobileNavOpen(true)} />
        <ErrorBanner message={state.error} offline={!state.backendOnline} />
        {state.loading && <LoadingState />}
        <AnimatePresence mode="wait">
          <motion.div key={state.activeTab} initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -10 }} transition={{ duration: 0.22 }}>
            {page}
          </motion.div>
        </AnimatePresence>
      </div>
      <MobileNav
        open={mobileNavOpen}
        onClose={() => setMobileNavOpen(false)}
        activeTab={state.activeTab}
        onTabChange={setTab}
        state={state}
        onRunSample={runFirstSample}
      />
      <ColdStartNotice show={coldStart} />
    </main>
  );
}
