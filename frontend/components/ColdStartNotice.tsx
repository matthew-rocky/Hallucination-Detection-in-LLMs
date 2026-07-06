import { Clock } from "lucide-react";

export function ColdStartNotice({ show }: { show: boolean }) {
  if (!show) return null;
  return (
    <div className="pointer-events-none fixed bottom-5 right-5 z-50 flex max-w-sm items-start gap-3 rounded-2xl border border-cyan-300/25 bg-slate-950/90 p-4 text-sm text-cyan-100 shadow-lg backdrop-blur">
      <Clock className="mt-0.5 shrink-0 animate-pulse" size={18} />
      <p className="leading-6">The demo server is waking up — this first request can take up to a minute.</p>
    </div>
  );
}
