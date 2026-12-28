"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCopy,
  Download,
  RefreshCw,
  Trash2,
  Wrench,
} from "lucide-react";
import { API_BASE, api } from "@/lib/api";

type SkillIssuesPayload = Awaited<ReturnType<typeof api.getSkillIssues>>;

export function SkillIssueLogPanel({ onCountChange }: { onCountChange?: (unresolved: number) => void }) {
  const [data, setData] = useState<SkillIssuesPayload | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [showResolved, setShowResolved] = useState<boolean>(true);
  const [copied, setCopied] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getSkillIssues(showResolved, 250);
      setData(res);
      setError(null);
      onCountChange?.(res.unresolved_total);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Skill Issue Log");
    } finally {
      setLoading(false);
    }
  }, [showResolved, onCountChange]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  async function handleResolveIssue(issueId: string) {
    await api.resolveSkillIssue(issueId, "Marked rectified in Studio UI");
    await refresh();
  }

  async function handleResolveSkill(effectId: string) {
    await api.resolveAllForSkill(effectId, "Skill rectified");
    await refresh();
  }

  async function handleClearResolved() {
    await api.clearResolvedSkillIssues();
    await refresh();
  }

  function handleCopyLogPath() {
    if (!data?.log_txt_path) return;
    navigator.clipboard?.writeText(data.log_txt_path);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="space-y-4">
      {/* Header Stats & Log File Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="rounded-full bg-rose-500/20 px-2.5 py-0.5 font-bold text-rose-300">
              {data?.unresolved_total ?? 0} Unresolved
            </span>
            <span className="rounded-full bg-amber-500/15 px-2.5 py-0.5 font-semibold text-amber-200">
              {data?.unique_skills_flagged ?? 0} Skill(s) Flagged
            </span>
            <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-slate-300">
              {data?.total_logged ?? 0} Total Events Logged
            </span>
          </div>
          {data?.log_txt_path && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
              <span className="font-mono truncate max-w-[480px]" title={data.log_txt_path}>
                Log file: {data.log_txt_path}
              </span>
              <button
                type="button"
                onClick={handleCopyLogPath}
                className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-300 hover:text-white"
              >
                <ClipboardCopy className="h-3 w-3" />
                {copied ? "Copied" : "Copy Path"}
              </button>
              <a
                href={`${API_BASE}/api/diagnostics/skill-issues/raw-text`}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded border border-indigo-500/40 bg-indigo-950/40 px-2 py-0.5 text-[10px] text-indigo-200 hover:bg-indigo-600 hover:text-white"
              >
                <Download className="h-3 w-3" />
                Open Raw .txt
              </a>
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={showResolved}
              onChange={(e) => setShowResolved(e.target.checked)}
              className="rounded border-slate-700 bg-slate-950"
            />
            Show Resolved
          </label>
          <button
            type="button"
            onClick={handleClearResolved}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-[11px] text-slate-300 hover:border-rose-500/50 hover:text-rose-200"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Resolved
          </button>
          <button
            type="button"
            onClick={refresh}
            disabled={loading}
            className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">{error}</div>
      )}

      {/* Per-Skill Health Summary */}
      {data && data.skill_health_summary.length > 0 && (
        <section className="space-y-2">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Wrench className="h-3.5 w-3.5 text-amber-400" />
            Skills Needing Attention (Never Silently Unused)
          </h3>
          <div className="grid gap-2 md:grid-cols-2 lg:grid-cols-3">
            {data.skill_health_summary.map((sk) => (
              <div
                key={sk.effect_id}
                className={`rounded-xl border p-3 text-xs space-y-1.5 ${
                  sk.unresolved_count > 0
                    ? "border-amber-500/40 bg-amber-950/15"
                    : "border-emerald-500/30 bg-emerald-950/10"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-bold text-white truncate" title={sk.effect_id}>
                    {sk.effect_id}
                  </span>
                  {sk.unresolved_count > 0 ? (
                    <button
                      type="button"
                      onClick={() => handleResolveSkill(sk.effect_id)}
                      className="rounded-md bg-emerald-600/80 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-emerald-500 shrink-0"
                    >
                      Mark Rectified
                    </button>
                  ) : (
                    <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-emerald-400">
                      <CheckCircle2 className="h-3 w-3" /> Rectified
                    </span>
                  )}
                </div>
                <div className="flex flex-wrap gap-1.5 text-[10px]">
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-200">
                    Fails: {sk.total_failures}
                  </span>
                  <span className="rounded bg-emerald-900/50 px-1.5 py-0.5 text-emerald-200">
                    Replaced OK: {sk.replaced_and_passed_count}
                  </span>
                  {sk.dropped_after_4_count > 0 && (
                    <span className="rounded bg-rose-900/60 px-1.5 py-0.5 text-rose-200">
                      Dropped (4/4): {sk.dropped_after_4_count}
                    </span>
                  )}
                </div>
                {sk.top_flags.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {sk.top_flags.map((fl) => (
                      <span
                        key={fl}
                        className="rounded border border-rose-500/30 bg-rose-950/40 px-1.5 py-0.5 font-mono text-[10px] text-rose-200"
                      >
                        {fl}
                      </span>
                    ))}
                  </div>
                )}
                <p className="text-[11px] text-slate-300 line-clamp-2">{sk.last_feedback || "Failed Visual QA"}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Chronological Issue Log Table */}
      <section className="space-y-2">
        <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
          Detailed QA Replacement &amp; Drop History (Up to 4 Attempts per Edit)
        </h3>
        {!loading && (!data || data.issues.length === 0) ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-8 text-center text-xs text-slate-400">
            <CheckCircle2 className="mx-auto mb-2 h-6 w-6 text-emerald-400" />
            No skill QA issues recorded yet — every rendered edit passed cleanly!
          </div>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-900/90 text-[10px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="px-3 py-2">When / Video</th>
                  <th className="px-3 py-2">Failed Skill</th>
                  <th className="px-3 py-2">Attempt &amp; Outcome</th>
                  <th className="px-3 py-2">Flags &amp; AI Critic Reason</th>
                  <th className="px-3 py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/80 bg-slate-950/60">
                {(data?.issues ?? []).map((it) => (
                  <tr key={it.issue_id} className={it.resolved ? "opacity-55" : ""}>
                    <td className="px-3 py-2.5 align-top whitespace-nowrap">
                      <div className="font-medium text-slate-200">{it.video_title || it.project_name || "Project"}</div>
                      <div className="text-[10px] text-slate-400">
                        {it.event_timestamp_sec.toFixed(1)}s · {it.resolution} · {it.timestamp_utc.replace("T", " ").slice(0, 16)}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 align-top">
                      <div className="font-mono font-bold text-rose-300">{it.failed_effect_id}</div>
                      {it.replaced_with_effect_id && (
                        <div className="mt-0.5 font-mono text-[10px] text-emerald-300">
                          → {it.replaced_with_effect_id}
                        </div>
                      )}
                    </td>
                    <td className="px-3 py-2.5 align-top whitespace-nowrap">
                      <div className="font-semibold text-slate-200">
                        Attempt {it.attempt_number}/{it.max_attempts}
                      </div>
                      <span
                        className={`mt-0.5 inline-block rounded-full px-2 py-0.5 text-[10px] font-bold ${
                          it.outcome === "dropped_after_4_attempts"
                            ? "bg-rose-500/20 text-rose-300"
                            : it.outcome === "replaced_and_passed"
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-amber-500/20 text-amber-200"
                        }`}
                      >
                        {it.outcome.replace(/_/g, " ")}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 align-top max-w-md">
                      {it.code_flags.length > 0 && (
                        <div className="mb-1 flex flex-wrap gap-1">
                          {it.code_flags.map((f) => (
                            <span
                              key={f}
                              className="rounded bg-rose-950/60 px-1.5 py-0.5 font-mono text-[10px] text-rose-200"
                            >
                              {f}
                            </span>
                          ))}
                        </div>
                      )}
                      <p className="text-[11px] text-slate-300">{it.ai_feedback}</p>
                    </td>
                    <td className="px-3 py-2.5 align-top text-right whitespace-nowrap">
                      {it.resolved ? (
                        <span className="inline-flex items-center gap-1 text-[10px] text-emerald-400">
                          <CheckCircle2 className="h-3 w-3" /> Resolved
                        </span>
                      ) : (
                        <button
                          type="button"
                          onClick={() => handleResolveIssue(it.issue_id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/40 bg-emerald-950/30 px-2.5 py-1 text-[10px] font-semibold text-emerald-200 hover:bg-emerald-600 hover:text-white"
                        >
                          <AlertTriangle className="h-3 w-3" />
                          Mark Rectified
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
