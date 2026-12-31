"use client";

import { useEffect, useState } from "react";
import { Coins, ChevronDown, ChevronUp, Sparkles, RefreshCw } from "lucide-react";
import { useLiveApiUsage } from "@/lib/useLiveApiUsage";

interface ApiCostBadgeProps {
  projectId?: string;
  refreshTrigger?: number;
}

const STAGE_LABELS: Record<string, string> = {
  transcribe: "Stage 2 · Transcription (Gemini 3.8 / Local GPU)",
  voiceover_bridge_tts: "Stage 2 · 3s Intro Voiceover (Gemini 3.8 Flash TTS)",
  clip_intelligence: "Stage 2 · Clip Scene Intelligence",
  clip_intelligence_query: "Stage 2/4 · Deep Visual Lookup",
  script_director: "Stage 2 · Script Director",
  shorts_planner: "Stage 2 · Multi-Short Planner",
  copilot_script: "Stage 2 · Script AI Co-Pilot",
  media_indexer: "Stage 1 · B-Roll Media Indexer",
  broll_extractor: "Stage 1 · AI Long-Video B-Roll Cutter (3.8 Flash Flex)",
  storyboard: "Stage 4A · Storyboard Agent",
  copilot_storyboard: "Stage 4A · Storyboard AI Co-Pilot",
  skill_synthesis: "Stage 4 · Learned Graphic Skill",
  creative_director: "Stage 4B · Creative Director",
  ai_broll_image: "Stage 4B · AI B-Roll Images",
  ai_broll_match: "Stage 4B · AI B-Roll Semantic Match",
  brand_references: "Stage 1 · Brand Reference Vision",
  vector_vault: "Vector Vault · AI SVG Icon",
  qa_critic: "Stage 5 · Multimodal QA Critic",
  full_autopilot: "Autopilot · AI Call",
  general: "General AI Call",
};

function fmtUsd(val: number): string {
  if (val === 0) return "$0.00";
  if (val < 0.01) return `$${val.toFixed(4)}`;
  return `$${val.toFixed(2)}`;
}

function fmtInr(val: number): string {
  if (val === 0) return "₹0.00";
  return `₹${val.toFixed(2)}`;
}

export function ApiCostBadge({ projectId, refreshTrigger = 0 }: ApiCostBadgeProps) {
  const { usage, latestEntry, lastUpdateAt, connected, refreshing, refresh } = useLiveApiUsage(
    projectId,
    refreshTrigger
  );
  const [open, setOpen] = useState(false);
  const [includeGst, setIncludeGst] = useState(true);
  const [flashActive, setFlashActive] = useState(false);

  // Brief live pulse + delta pill whenever a new AI reply cost arrives over SSE
  useEffect(() => {
    if (!lastUpdateAt || !latestEntry) return;
    setFlashActive(true);
    const t = setTimeout(() => setFlashActive(false), 3800);
    return () => clearTimeout(t);
  }, [lastUpdateAt, latestEntry]);

  if (!usage) {
    return null;
  }

  const hasGst = (usage.gst_rate_pct ?? 0) > 0;
  const projInrShown =
    includeGst && hasGst ? usage.project_total_inr_with_gst || usage.project_total_inr : usage.project_total_inr;
  const totalInrShown = includeGst && hasGst ? usage.total_inr_with_gst || usage.total_inr : usage.total_inr;
  const latestDeltaInr = latestEntry
    ? includeGst && hasGst
      ? (latestEntry.cost_inr_with_gst ?? latestEntry.cost_inr ?? 0)
      : (latestEntry.cost_inr ?? 0)
    : 0;
  const showDeltaPill =
    flashActive &&
    Boolean(latestEntry) &&
    (!projectId || !latestEntry?.project_id || latestEntry.project_id === projectId);

  return (
    <div className="relative">
      <button
        type="button"
        onClick={() => {
          const next = !open;
          setOpen(next);
          if (next) void refresh();
        }}
        className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-xs font-medium text-emerald-200 transition ${
          showDeltaPill
            ? "border-emerald-400 bg-emerald-900/50 ring-2 ring-emerald-400/40"
            : "border-emerald-500/35 bg-emerald-950/30 hover:border-emerald-400/60 hover:bg-emerald-950/50"
        }`}
        title={
          connected
            ? "Live SSE connected — updates immediately as each AI reply arrives. Click for breakdown."
            : "Click to inspect Google AI Studio Paid Tier token, thinking & GST cost breakdown"
        }
      >
        <span className="relative flex h-3.5 w-3.5 items-center justify-center">
          <Coins className="h-3.5 w-3.5 text-emerald-400" />
          {connected && (
            <span
              className="absolute -right-0.5 -top-0.5 h-1.5 w-1.5 rounded-full bg-emerald-400"
              title="Live cost stream active"
            />
          )}
        </span>
        {usage.active_service_tier === "flex" && (
          <span className="rounded-full bg-amber-500/20 border border-amber-400/50 px-1.5 py-0.5 text-[10px] font-bold text-amber-300">
            FLEX -50%
          </span>
        )}
        {projectId ? (
          <span>
            Project API: <strong className="font-mono text-white">{fmtInr(projInrShown)}</strong>{" "}
            <span className="text-emerald-300/80">
              ({fmtUsd(usage.project_total_usd)}
              {includeGst && hasGst ? ` +${usage.gst_rate_pct}% GST` : ""})
            </span>
            <span className="mx-1.5 text-slate-500">·</span>
            Total: <span className="font-mono">{fmtInr(totalInrShown)}</span>
          </span>
        ) : (
          <span>
            Google Billing: <strong className="font-mono text-white">{fmtInr(totalInrShown)}</strong>{" "}
            <span className="text-emerald-300/80">
              ({fmtUsd(usage.total_usd)}
              {includeGst && hasGst ? ` +${usage.gst_rate_pct}% GST` : ""})
            </span>
            <span className="mx-1.5 text-slate-500">·</span>
            <span>{usage.call_count} calls</span>
          </span>
        )}
        {showDeltaPill && latestEntry && (
          <span
            className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-bold ${
              latestEntry.cached
                ? "bg-indigo-500/25 text-indigo-200"
                : "bg-emerald-500/25 text-emerald-100"
            }`}
          >
            {latestEntry.cached ? "⚡ Cached ₹0" : `+${fmtInr(latestDeltaInr)}`}
          </span>
        )}
        {open ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
      </button>

      {open && (
        <div className="right-0 z-50 mt-2 w-full min-w-[340px] max-w-xl rounded-2xl border border-slate-700 bg-slate-950/95 p-4 text-xs text-slate-200 shadow-2xl backdrop-blur md:absolute md:w-[540px]">
          <div className="flex items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
            <div>
              <p className="text-sm font-semibold text-white">
                Google AI Studio Paid Tier Cost Ledger{" "}
                {usage.active_service_tier === "flex" && (
                  <span className="ml-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] font-bold text-amber-300">
                    FLEX 50% OFF
                  </span>
                )}
              </p>
              <p className="text-[11px] text-slate-400">
                Includes prompt, image/video/audio, &amp; billed thinking tokens (1 USD ≈ ₹{usage.usd_to_inr_rate})
                {(usage.project_spend_cap_inr ?? 0) > 0 || (usage.monthly_spend_cap_inr ?? 0) > 0
                  ? ` · Caps: ${
                      (usage.project_spend_cap_inr ?? 0) > 0 ? `Proj ₹${usage.project_spend_cap_inr}` : "Proj ∞"
                    } / ${
                      (usage.monthly_spend_cap_inr ?? 0) > 0 ? `Month ₹${usage.monthly_spend_cap_inr}` : "Month ∞"
                    }`
                  : ""}
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              {hasGst && (
                <button
                  type="button"
                  onClick={() => setIncludeGst((v) => !v)}
                  className={`rounded-lg border px-2 py-1 text-[10px] font-medium transition ${
                    includeGst
                      ? "border-emerald-500/50 bg-emerald-950/50 text-emerald-200"
                      : "border-slate-700 bg-slate-900 text-slate-400"
                  }`}
                  title="Toggle 18% Indian GST to compare pre-tax subtotal vs final Google Cloud credit deduction"
                >
                  {includeGst ? `Incl. ${usage.gst_rate_pct}% GST` : "Pre-Tax Only"}
                </button>
              )}
              <button
                type="button"
                onClick={() => void refresh()}
                className="rounded-lg border border-slate-800 bg-slate-900 p-1.5 text-slate-300 hover:text-white"
                title="Refresh API costs"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
              </button>
            </div>
          </div>

          {/* Summary KPI Cards */}
          <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-3">
            {projectId && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
                <p className="text-[10px] uppercase tracking-wider text-slate-400">This Project</p>
                <p className="mt-0.5 font-mono text-base font-bold text-white">{fmtInr(projInrShown)}</p>
                <p className="font-mono text-[10px] text-slate-400">
                  Pre-tax {fmtInr(usage.project_total_inr)} ({fmtUsd(usage.project_total_usd)})
                </p>
              </div>
            )}
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-2.5">
              <p className="text-[10px] uppercase tracking-wider text-slate-400">All-Time Billed</p>
              <p className="mt-0.5 font-mono text-base font-bold text-emerald-300">{fmtInr(totalInrShown)}</p>
              <p className="font-mono text-[10px] text-slate-400">
                Pre-tax {fmtInr(usage.total_inr)} ({fmtUsd(usage.total_usd)})
              </p>
            </div>
            <div className="rounded-xl border border-indigo-500/30 bg-indigo-950/25 p-2.5">
              <p className="flex items-center gap-1 text-[10px] uppercase tracking-wider text-indigo-300">
                <Sparkles className="h-3 w-3" /> Saved by Cache
              </p>
              <p className="mt-0.5 font-mono text-base font-bold text-indigo-200">
                {fmtInr(usage.estimated_saved_inr)}
              </p>
              <p className="font-mono text-[10px] text-indigo-300/80">
                {usage.cached_hits_count} cached hits · {(usage.total_thought_tokens / 1000).toFixed(0)}k thought tok
              </p>
            </div>
          </div>

          {/* Model Breakdown (Matches Google Cloud Billing SKU view!) */}
          {usage.by_model.length > 0 && (
            <div className="mt-3 space-y-1">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                By Gemini Model SKU ({projectId ? "Project" : "All-Time"})
              </p>
              <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
                {usage.by_model.map((m) => {
                  const mInr = includeGst && hasGst ? m.cost_inr_with_gst || m.cost_inr : m.cost_inr;
                  return (
                    <div
                      key={m.model}
                      className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-900/40 px-2.5 py-1.5"
                    >
                      <div className="min-w-0 pr-2">
                        <p className="truncate font-mono text-[11px] font-medium text-slate-100">{m.model}</p>
                        <p className="text-[10px] text-slate-400">
                          {m.calls} calls
                          {m.images_generated > 0
                            ? ` · ${m.images_generated} imgs`
                            : ` · ${((m.output_tokens + m.thought_tokens) / 1000).toFixed(0)}k out+think`}
                        </p>
                      </div>
                      <span className="shrink-0 font-mono font-semibold text-emerald-300">{fmtInr(mInr)}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Stage Breakdown */}
          {usage.by_stage.length > 0 && (
            <div className="mt-3 space-y-1.5">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                {projectId ? "Project Breakdown by Stage" : "All-Time Breakdown by Stage"}
              </p>
              <div className="max-h-40 space-y-1 overflow-y-auto pr-1">
                {usage.by_stage.map((st) => {
                  const stInr = includeGst && hasGst ? st.cost_inr_with_gst || st.cost_inr : st.cost_inr;
                  return (
                    <div
                      key={st.stage}
                      className="flex items-center justify-between rounded-lg border border-slate-800/80 bg-slate-900/50 px-2.5 py-1.5"
                    >
                      <div>
                        <p className="font-medium text-slate-100">{STAGE_LABELS[st.stage] || st.stage}</p>
                        <p className="text-[10px] text-slate-400">
                          {st.calls} call(s)
                          {st.cached_hits > 0 ? ` · ${st.cached_hits} cached ($0)` : ""}
                          {st.input_tokens > 0
                            ? ` · ${(st.input_tokens / 1000).toFixed(1)}k in / ${(st.output_tokens / 1000).toFixed(1)}k out`
                            : ""}
                          {st.thought_tokens > 0 ? ` / ${(st.thought_tokens / 1000).toFixed(1)}k think` : ""}
                          {st.images_generated > 0 ? ` · ${st.images_generated} image(s)` : ""}
                        </p>
                      </div>
                      <div className="text-right font-mono">
                        <p className="font-semibold text-emerald-300">{fmtInr(stInr)}</p>
                        <p className="text-[10px] text-slate-400">{fmtUsd(st.cost_usd)}</p>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Recent Calls */}
          {usage.recent_calls.length > 0 && (
            <div className="mt-3 space-y-1">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Recent Activity</p>
              <div className="max-h-28 space-y-1 overflow-y-auto pr-1 font-mono text-[10px]">
                {usage.recent_calls.slice(0, 8).map((c, idx) => {
                  const cInr = includeGst && hasGst ? c.cost_inr_with_gst || c.cost_inr : c.cost_inr;
                  return (
                    <div key={`${c.timestamp}_${idx}`} className="flex items-center justify-between text-slate-300">
                      <span className="truncate pr-2">
                        {c.cached ? "⚡ [CACHED]" : "•"} {c.stage} ({c.model})
                      </span>
                      <span className={c.cached ? "text-indigo-300" : "text-emerald-300"}>
                        {c.cached ? "₹0.00 saved" : `${fmtInr(cInr)} (${fmtUsd(c.cost_usd)})`}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
