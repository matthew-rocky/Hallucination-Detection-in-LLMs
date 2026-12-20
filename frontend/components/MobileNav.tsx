"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Network, Play, X } from "lucide-react";
import { normalizeRiskLabel } from "@/lib/risk";
import type { DashboardState, TabId } from "@/lib/types";
import { tabs } from "./Sidebar";
import { useDialogFocus } from "@/lib/useDialogFocus";

export function MobileNav({
  open,
  onClose,
  activeTab,
  onTabChange,
  state,
  onRunSample
}: {
  open: boolean;
  onClose: () => void;
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  state: DashboardState;
  onRunSample: () => void;
}) {
  const dialog = useDialogFocus(open, onClose);
  const lastRisk = state.selectedResult?.risk_label;
  const modeLabel = state.mode === "compare" ? "Compare Detectors" : "ASK Quick Mode";

  const selectTab = (tab: TabId) => {
    onTabChange(tab);
    onClose();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          {...dialog}
          aria-label="Navigation"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-slate-950/70 backdrop-blur-sm lg:hidden"
          onClick={onClose}
        >
          <motion.aside
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ duration: 0.28, ease: "easeOut" }}
            onClick={(event) => event.stopPropagation()}
            className="glass absolute right-0 top-0 flex h-full w-[82%] max-w-sm flex-col overflow-y-auto rounded-l-3xl p-5"
          >
            <div className="mb-6 flex items-center justify-between">
              <div className="flex items-center gap-3">
                <div className="grid h-11 w-11 place-items-center rounded-2xl bg-cyan-300/15 text-cyan-100 ring-1 ring-cyan-300/30">
                  <Network size={21} />
                </div>
                <div>
                  <p className="text-sm font-semibold text-white">Hallucination</p>
                  <p className="text-xs text-slate-400">Detection Studio</p>
                </div>
              </div>
              <button onClick={onClose} aria-label="Close navigation menu" className="grid h-9 w-9 place-items-center rounded-xl text-slate-300 transition hover:bg-white/10 hover:text-white">
                <X size={18} />
              </button>
            </div>
            <nav className="space-y-2">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    aria-current={active ? "page" : undefined}
                    onClick={() => selectTab(tab.id)}
                    className={`flex w-full items-center gap-3 rounded-2xl px-3 py-3 text-left text-sm transition ${
                      active ? "bg-cyan-300 text-slate-950 shadow-glow" : "text-slate-300 hover:bg-white/8 hover:text-white"
                    }`}
                  >
                    <Icon size={18} />
                    {tab.label}
                  </button>
                );
              })}
            </nav>
            <div className="mt-6 grid gap-2 text-xs">
              <div className="flex items-center justify-between gap-3 rounded-2xl bg-white/5 px-3 py-2">
                <span className="text-slate-400">Backend</span>
                <span className={state.backendOnline ? "font-semibold text-emerald-100" : "font-semibold text-rose-100"}>{state.backendOnline ? "Online" : "Offline"}</span>
              </div>
              <div className="flex items-center justify-between gap-3 rounded-2xl bg-white/5 px-3 py-2">
                <span className="text-slate-400">Mode</span>
                <span className="font-semibold text-slate-100">{modeLabel}</span>
              </div>
              {lastRisk && (
                <div className="flex items-center justify-between gap-3 rounded-2xl bg-white/5 px-3 py-2">
                  <span className="text-slate-400">Last scan</span>
                  <span className="font-semibold text-slate-100">{normalizeRiskLabel(lastRisk)} risk</span>
                </div>
              )}
            </div>
            <button
              onClick={() => {
                onRunSample();
                onClose();
              }}
              className="mt-6 inline-flex w-full items-center justify-center gap-2 rounded-2xl bg-cyan-300 px-3 py-2.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-200"
            >
              <Play size={14} /> Run sample
            </button>
          </motion.aside>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
