"use client";

import { useEffect, useRef, useState } from "react";
import { CheckCircle2, AlertCircle, Loader2, Clock, Timer, Layers, ShieldCheck, Coins } from "lucide-react";
import { api } from "@/lib/api";
import type { Job } from "@/lib/schemas";
import { useLiveApiUsage } from "@/lib/useLiveApiUsage";

interface JobProgressBarProps {
  jobId: string | null;
  projectId?: string;
  isStarting?: boolean;
  startingTitle?: string;
  startingMessage?: string;
  variant?: "default" | "autopilot";
  modeBadge?: string;
  onComplete?: (job: Job) => void;
  onTerminal?: (job: Job) => void;
}

const AUTOPILOT_STAGES = [
  { num: 1, short: "Scan & B-Roll", full: "Scan & AI B-Roll" },
  { num: 2, short: "Transcribe", full: "Transcribe" },
  { num: 3, short: "Story Plan", full: "Story Plan (1m/2m/3m)" },
  { num: 4, short: "Stitch", full: "Stitch A-Roll" },
  { num: 5, short: "Render", full: "Compose & Render" },
  { num: 6, short: "Export", full: "Export & Compress" },
] as const;

const HQ_STAGES = [
  { num: 1, short: "Stitch HQ", full: "Stitch High-Quality A-Roll" },
  { num: 2, short: "Render & Export", full: "Render & Export Masters" },
] as const;

// Track jobs that have already triggered callbacks so remounts or dual SSE+poll never double-fire.
const notifiedCompletedJobs = new Set<string>();
const notifiedTerminalJobs = new Set<string>();

function parseUtcMs(iso?: string): number | null {
  if (!iso) return null;
  const trimmed = iso.trim();
  if (!trimmed) return null;
  const hasTz = /[zZ]$|[+-]\d{2}:?\d{2}$/.test(trimmed);
  const parsed = Date.parse(hasTz ? trimmed : `${trimmed}Z`);
  return Number.isFinite(parsed) ? parsed : null;
}

function formatDuration(totalSec: number): string {
  const s = Math.max(0, Math.round(totalSec));
  const hrs = Math.floor(s / 3600);
  const mins = Math.floor((s % 3600) / 60);
  const secs = s % 60;
  if (hrs > 0) {
    return `${hrs}h ${String(mins).padStart(2, "0")}m`;
  }
  if (mins > 0) {
    return `${mins}m ${String(secs).padStart(2, "0")}s`;
  }
  return `${secs}s`;
}

function formatClockTime(targetMs: number): string {
  try {
    return new Date(targetMs).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  } catch {
    return "";
  }
}

function detectAutopilotStage(message: string, progress: number, isDone: boolean): number {
  if (isDone) return 6;
  const m = message.match(/\[(\d+)\s*\/\s*6\]/);
  if (m) {
    const n = Number(m[1]);
    if (n >= 1 && n <= 6) return n;
  }
  if (progress >= 0.96) return 6;
  if (progress >= 0.58) return 5;
  if (progress >= 0.42) return 4;
  if (progress >= 0.30) return 3;
  if (progress >= 0.16) return 2;
  return 1;
}

function detectHqStage(message: string, isDone: boolean): number {
  if (isDone) return 2;
  if (/render|export|complete/i.test(message)) return 2;
  return 1;
}

function detectVideoCounter(message: string): string | null {
  const m = message.match(/\((\d+)\s*\/\s*(\d+)\)/);
  if (m) return `Video ${m[1]} of ${m[2]}`;
  const m2 = message.match(/A-Roll\s+(\d+)\s*\/\s*(\d+)/i);
  if (m2) return `Video ${m2[1]} of ${m2[2]}`;
  return null;
}

export function JobProgressBar({
  jobId,
  projectId,
  isStarting = false,
  startingTitle,
  startingMessage,
  variant = "default",
  modeBadge,
  onComplete,
  onTerminal,
}: JobProgressBarProps) {
  const [job, setJob] = useState<Job | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [localStartMs, setLocalStartMs] = useState<number>(() => Date.now());
  const onCompleteRef = useRef(onComplete);
  const onTerminalRef = useRef(onTerminal);
  onCompleteRef.current = onComplete;
  onTerminalRef.current = onTerminal;

  // Live API cost telemetry (reuses the single shared SSE EventSource for this project)
  const effectiveProjectId = projectId || job?.project_id;
  const { usage: liveUsage, latestEntry: liveLatestEntry } = useLiveApiUsage(effectiveProjectId);
  const baselineCostRef = useRef<{ key: string; inr: number } | null>(null);

  useEffect(() => {
    const runKey = jobId || (isStarting ? "starting" : "");
    if (!runKey) {
      baselineCostRef.current = null;
      return;
    }
    if (liveUsage && (!baselineCostRef.current || baselineCostRef.current.key !== runKey)) {
      const hasGst = (liveUsage.gst_rate_pct ?? 0) > 0;
      const curInr = effectiveProjectId
        ? hasGst
          ? liveUsage.project_total_inr_with_gst || liveUsage.project_total_inr
          : liveUsage.project_total_inr
        : hasGst
          ? liveUsage.total_inr_with_gst || liveUsage.total_inr
          : liveUsage.total_inr;
      baselineCostRef.current = { key: runKey, inr: curInr };
    }
  }, [jobId, isStarting, liveUsage, effectiveProjectId]);

  // Smoothed ETA anchor updated whenever real progress advances
  const etaAnchorRef = useRef<{
    jobId: string;
    progress: number;
    atMs: number;
    estRemainingSec: number;
  } | null>(null);

  // Capture start timestamp immediately when starting a new run or switching jobId
  useEffect(() => {
    if (isStarting || jobId) {
      setLocalStartMs(Date.now());
      setNowMs(Date.now());
    }
    if (!jobId) {
      setJob(null);
      etaAnchorRef.current = null;
    } else if (etaAnchorRef.current && etaAnchorRef.current.jobId !== jobId) {
      etaAnchorRef.current = null;
    }
  }, [jobId, isStarting]);

  // Dual SSE stream + immediate GET + 3s polling safety net so loading screen never stays blank or freezes
  useEffect(() => {
    if (!jobId) return;

    let closed = false;
    let pollTimer: ReturnType<typeof setInterval> | null = null;
    let source: EventSource | null = null;

    const applyJobUpdate = (data: Job) => {
      if (closed) return;
      setJob(data);
      const isTerminal =
        data.status === "completed" ||
        data.status === "failed" ||
        data.status === "cancelled" ||
        data.status === "interrupted";

      if (isTerminal) {
        if (source) {
          source.close();
          source = null;
        }
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
        if (data.status === "completed") {
          if (!notifiedCompletedJobs.has(jobId)) {
            notifiedCompletedJobs.add(jobId);
            onCompleteRef.current?.(data);
          }
        } else if (!notifiedTerminalJobs.has(jobId)) {
          notifiedTerminalJobs.add(jobId);
          onTerminalRef.current?.(data);
        }
      }
    };

    // 1. Immediate HTTP fetch for instant first paint (never waits on SSE flush)
    api
      .getJob(jobId)
      .then((initial) => applyJobUpdate(initial))
      .catch(() => {
        // SSE or next poll will catch up
      });

    // 2. Live SSE stream
    source = new EventSource(api.jobEventsUrl(jobId));
    source.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.type === "heartbeat") return;
        applyJobUpdate(data as Job);
      } catch {
        // ignore malformed chunk
      }
    };
    source.onerror = () => {
      // Allow auto-reconnect while polling safety net keeps UI fresh
    };

    // 3. Lightweight polling safety net in case SSE stalls on Windows localhost
    pollTimer = setInterval(() => {
      api
        .getJob(jobId)
        .then((latest) => applyJobUpdate(latest))
        .catch(() => {
          // transient error, keep trying
        });
    }, 3000);

    return () => {
      closed = true;
      if (source) source.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, [jobId]);

  const isDone = job?.status === "completed";
  const isFailed = job?.status === "failed";
  const isStopped = job?.status === "cancelled" || job?.status === "interrupted";
  const isTerminal = Boolean(isDone || isFailed || isStopped);
  const isActive = Boolean((isStarting || jobId) && !isTerminal);

  // 1-second live clock ticker for Elapsed & ETA countdown
  useEffect(() => {
    if (!isActive) return;
    setNowMs(Date.now());
    const id = setInterval(() => setNowMs(Date.now()), 1000);
    return () => clearInterval(id);
  }, [isActive]);

  // Update smoothed ETA anchor whenever real progress increases
  const rawProgress = job ? Math.max(0, Math.min(1, Number(job.progress || 0))) : 0;
  const createdMs = parseUtcMs(job?.created_at) ?? localStartMs;
  const terminalEndMs = isTerminal ? (parseUtcMs(job?.updated_at) ?? nowMs) : nowMs;
  const elapsedSec = Math.max(0, (terminalEndMs - createdMs) / 1000);

  useEffect(() => {
    if (!job || !jobId || isTerminal) return;
    const p = Math.max(0, Math.min(1, Number(job.progress || 0)));
    const now = Date.now();

    // Primary: use backend's persistent, hardware-aware, stage-calibrated ETA whenever available
    const serverRem = job.eta?.estimated_remaining_sec;
    if (typeof serverRem === "number" && Number.isFinite(serverRem) && serverRem > 0) {
      etaAnchorRef.current = {
        jobId,
        progress: p,
        atMs: now,
        estRemainingSec: Math.max(1, serverRem),
      };
      return;
    }

    // Fallback when running against an older payload without `job.eta`
    const start = parseUtcMs(job.created_at) ?? localStartMs;
    const elapsed = Math.max(0, (now - start) / 1000);
    if (p < 0.03 || elapsed < 3) return;

    const prev = etaAnchorRef.current && etaAnchorRef.current.jobId === jobId ? etaAnchorRef.current : null;
    if (prev && Math.abs(p - prev.progress) < 0.002) {
      return;
    }

    const cumulativeRemaining = Math.max(1, (elapsed / p) * (1 - p));
    let targetRemaining = cumulativeRemaining;

    if (prev && p > prev.progress + 0.01) {
      const dt = Math.max(1, (now - prev.atMs) / 1000);
      const dp = p - prev.progress;
      const segmentRemaining = (dt / dp) * (1 - p);
      const clampedSeg = Math.min(cumulativeRemaining * 2.2, Math.max(cumulativeRemaining * 0.4, segmentRemaining));
      const segWeight = Math.min(0.45, p * 0.6);
      const blended = cumulativeRemaining * (1 - segWeight) + clampedSeg * segWeight;
      const prevProjected = Math.max(1, prev.estRemainingSec - dt);
      targetRemaining = prevProjected * 0.55 + blended * 0.45;
    }

    etaAnchorRef.current = {
      jobId,
      progress: p,
      atMs: now,
      estRemainingSec: Math.max(1, targetRemaining),
    };
  }, [job, jobId, isTerminal, localStartMs]);

  if (!isStarting && !jobId && !job) return null;

  // Compute live ticking ETA text
  let etaLabel = "Calculating...";
  let finishClock = "";
  const etaSampleCount = job?.eta?.sample_count ?? 0;
  const etaHint =
    etaSampleCount > 0
      ? `Calibrated from ${etaSampleCount} past run${etaSampleCount === 1 ? "" : "s"} on this PC + live speed`
      : job?.eta
        ? `Adapted to this PC's hardware (${job.eta.hardware_tier}) + live speed`
        : undefined;

  if (isDone) {
    etaLabel = "Complete";
  } else if (isFailed) {
    etaLabel = "Failed";
  } else if (isStopped) {
    etaLabel = "Stopped";
  } else if (rawProgress >= 0.98) {
    etaLabel = "< 15s (finalizing)";
  } else {
    const anchor = etaAnchorRef.current && jobId && etaAnchorRef.current.jobId === jobId ? etaAnchorRef.current : null;
    if (anchor) {
      const sinceAnchorSec = Math.max(0, (nowMs - anchor.atMs) / 1000);
      const liveRem = anchor.estRemainingSec - sinceAnchorSec;
      if (liveRem >= 5) {
        etaLabel = `~${formatDuration(liveRem)}`;
        finishClock = formatClockTime(nowMs + liveRem * 1000);
      } else {
        // Current step took slightly longer than expected — keep showing a clean live status
        const serverRem = job?.eta?.estimated_remaining_sec;
        if (typeof serverRem === "number" && serverRem >= 5 && sinceAnchorSec < 12) {
          etaLabel = `~${formatDuration(Math.max(5, serverRem - sinceAnchorSec))}`;
          finishClock = formatClockTime(nowMs + Math.max(5, serverRem - sinceAnchorSec) * 1000);
        } else {
          etaLabel = "Finishing step...";
        }
      }
    } else if (rawProgress >= 0.04 && elapsedSec >= 4) {
      const est = Math.max(5, (elapsedSec / rawProgress) * (1 - rawProgress));
      etaLabel = `~${formatDuration(est)}`;
      finishClock = formatClockTime(nowMs + est * 1000);
    }
  }

  const pct = isDone ? 100 : Math.round(rawProgress * 100);
  const barWidthPct = isActive ? Math.max(3, pct) : pct;
  const effectiveType = job?.job_type || (variant === "autopilot" ? "full_autopilot" : "job");
  const isAutopilotDashboard =
    variant === "autopilot" || effectiveType === "full_autopilot" || effectiveType === "autopilot_hq_render";
  const isHqJob =
    effectiveType === "autopilot_hq_render" || (!job && /high-quality/i.test(startingTitle || ""));

  const displayMessage =
    job?.message ||
    startingMessage ||
    (isStarting ? "Saving folder settings & initializing pipeline..." : "Connecting to live progress stream...");

  const displayTitle = job
    ? isHqJob
      ? "High-Quality Master Render"
      : effectiveType === "full_autopilot"
        ? "1-Click Full Autopilot"
        : effectiveType.replaceAll("_", " ")
    : startingTitle || "Starting Full Autopilot";

  // Rich Autopilot / HQ Master Render Loading Dashboard
  if (isAutopilotDashboard) {
    const stages = isHqJob ? HQ_STAGES : AUTOPILOT_STAGES;
    const activeStageNum = isHqJob
      ? detectHqStage(displayMessage, Boolean(isDone))
      : detectAutopilotStage(displayMessage, rawProgress, Boolean(isDone));
    const activeStageObj = stages.find((s) => s.num === activeStageNum) || stages[0];
    const videoCounter = detectVideoCounter(displayMessage);

    return (
      <div
        className={`rounded-2xl border p-4 shadow-xl space-y-3.5 transition-colors ${
          isFailed
            ? "border-rose-500/50 bg-rose-950/25"
            : isStopped
              ? "border-amber-500/50 bg-amber-950/25"
              : isDone
                ? "border-emerald-500/45 bg-emerald-950/20"
                : "border-emerald-500/40 bg-slate-950/90"
        }`}
      >
        {/* Top Row: Status Title + Mode Badge + Big % */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2 min-w-0">
            {isDone ? (
              <CheckCircle2 className="h-5 w-5 shrink-0 text-emerald-400" />
            ) : isFailed ? (
              <AlertCircle className="h-5 w-5 shrink-0 text-rose-400" />
            ) : isStopped ? (
              <AlertCircle className="h-5 w-5 shrink-0 text-amber-400" />
            ) : (
              <span className="relative flex h-5 w-5 shrink-0 items-center justify-center">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400/35" />
                <Loader2 className="relative h-4 w-4 animate-spin text-emerald-400" />
              </span>
            )}
            <span className="text-sm font-bold text-white">{displayTitle}</span>
            {modeBadge && (
              <span className="rounded-full border border-indigo-500/40 bg-indigo-950/60 px-2.5 py-0.5 text-[10px] font-semibold text-indigo-200">
                {modeBadge}
              </span>
            )}
            {videoCounter && isActive && (
              <span className="rounded-full border border-sky-500/40 bg-sky-950/60 px-2.5 py-0.5 text-[10px] font-semibold text-sky-200">
                {videoCounter}
              </span>
            )}
          </div>

          <div className="flex items-baseline gap-1.5 shrink-0">
            <span
              className={`font-mono text-lg font-extrabold tabular-nums ${
                isFailed
                  ? "text-rose-300"
                  : isStopped
                    ? "text-amber-300"
                    : isDone
                      ? "text-emerald-300"
                      : "text-white"
              }`}
            >
              {pct}%
            </span>
          </div>
        </div>

        {/* Smooth Progress Track */}
        <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-800/95 ring-1 ring-slate-700/60">
          <div
            className={`h-full rounded-full transition-all duration-500 ease-out ${
              isFailed
                ? "bg-rose-500"
                : isStopped
                  ? "bg-amber-500"
                  : isDone
                    ? "bg-emerald-500"
                    : "bg-gradient-to-r from-emerald-500 via-teal-400 to-indigo-500"
            } ${isActive ? "animate-pulse" : ""}`}
            style={{ width: `${barWidthPct}%` }}
          />
        </div>

        {/* Live Telemetry Grid: Elapsed | Est. Time Remaining | Active Stage | Live API Cost */}
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
          <div className="flex items-center gap-2.5 rounded-xl border border-slate-800/90 bg-slate-900/75 px-3 py-2">
            <Clock className="h-4 w-4 shrink-0 text-slate-400" />
            <div className="min-w-0">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Elapsed Time</div>
              <div className="font-mono text-xs font-bold tabular-nums text-slate-100">
                {formatDuration(elapsedSec)}
              </div>
            </div>
          </div>

          <div
            className="flex items-center gap-2.5 rounded-xl border border-emerald-500/25 bg-slate-900/75 px-3 py-2"
            title={etaHint}
          >
            <Timer className={`h-4 w-4 shrink-0 ${isActive ? "text-emerald-400" : "text-slate-400"}`} />
            <div className="min-w-0">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Est. Time to Complete
              </div>
              <div className="flex flex-wrap items-baseline gap-1.5">
                <span className="font-mono text-xs font-bold tabular-nums text-emerald-300">{etaLabel}</span>
                {finishClock && isActive && (
                  <span className="text-[10px] text-slate-400">(~{finishClock})</span>
                )}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5 rounded-xl border border-slate-800/90 bg-slate-900/75 px-3 py-2">
            <Layers className="h-4 w-4 shrink-0 text-indigo-400" />
            <div className="min-w-0">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Current Stage</div>
              <div className="truncate text-xs font-bold text-indigo-200">
                {isDone
                  ? "All Stages Complete"
                  : `Step ${activeStageNum}/${stages.length} · ${activeStageObj.full}`}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2.5 rounded-xl border border-emerald-500/25 bg-slate-900/75 px-3 py-2">
            <Coins className="h-4 w-4 shrink-0 text-emerald-400" />
            <div className="min-w-0">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Live API Cost
              </div>
              {(() => {
                if (!liveUsage) {
                  return <div className="font-mono text-xs font-bold text-slate-400">₹0.00</div>;
                }
                const hasGst = (liveUsage.gst_rate_pct ?? 0) > 0;
                const projInr = effectiveProjectId
                  ? hasGst
                    ? liveUsage.project_total_inr_with_gst || liveUsage.project_total_inr
                    : liveUsage.project_total_inr
                  : hasGst
                    ? liveUsage.total_inr_with_gst || liveUsage.total_inr
                    : liveUsage.total_inr;
                const runDelta = Math.max(0, projInr - (baselineCostRef.current?.inr ?? projInr));
                return (
                  <div className="flex flex-wrap items-baseline gap-1.5">
                    <span className="font-mono text-xs font-bold tabular-nums text-white">
                      ₹{projInr.toFixed(2)}
                    </span>
                    {runDelta > 0.005 ? (
                      <span className="font-mono text-[10px] font-semibold text-emerald-300">
                        (+₹{runDelta.toFixed(2)} run)
                      </span>
                    ) : liveLatestEntry?.cached ? (
                      <span className="text-[10px] text-indigo-300">⚡ cached</span>
                    ) : null}
                  </div>
                );
              })()}
            </div>
          </div>
        </div>

        {/* Visual Pipeline Stage Stepper */}
        <div className={`grid gap-1.5 ${isHqJob ? "grid-cols-2" : "grid-cols-2 sm:grid-cols-3 lg:grid-cols-6"}`}>
          {stages.map((st) => {
            const completed = isDone || st.num < activeStageNum;
            const current = !isDone && !isFailed && !isStopped && st.num === activeStageNum;
            return (
              <div
                key={st.num}
                className={`flex items-center gap-1.5 rounded-lg border px-2 py-1.5 text-[11px] font-medium transition ${
                  completed
                    ? "border-emerald-500/40 bg-emerald-950/35 text-emerald-200"
                    : current
                      ? "border-indigo-400/70 bg-indigo-950/60 text-white shadow-sm shadow-indigo-950/60"
                      : "border-slate-800/80 bg-slate-900/40 text-slate-500"
                }`}
              >
                {completed ? (
                  <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                ) : current ? (
                  <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-indigo-300" />
                ) : (
                  <span className="flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full border border-slate-700 text-[9px] font-bold">
                    {st.num}
                  </span>
                )}
                <span className="truncate">{st.short}</span>
              </div>
            );
          })}
        </div>

        {/* Live Status Message Detail Box */}
        <div className="rounded-xl border border-slate-800/80 bg-slate-900/60 px-3 py-2 text-xs text-slate-200 break-words">
          <span className="font-semibold text-slate-400">Status: </span>
          <span>{displayMessage}</span>
        </div>

        {isActive && (
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-emerald-400/80" />
            <span>
              Running safely in the background with auto-save — you can switch tabs or close and reopen this page without losing progress.
            </span>
          </div>
        )}

        {job?.error && !isStopped && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-2 text-xs text-rose-200 break-words">
            {job.error}
          </div>
        )}
      </div>
    );
  }

  // Standard Compact Progress Bar (used across Stages 1-5 & utility jobs — now with instant loading + live ETA!)
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 shadow-lg space-y-2.5">
      <div className="flex flex-wrap items-start justify-between gap-2 text-sm">
        <div className="flex items-start gap-2 min-w-0 flex-1 font-medium text-slate-100">
          {isDone ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
          ) : isFailed ? (
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          ) : isStopped ? (
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          ) : (
            <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-indigo-400" />
          )}
          <div className="min-w-0 break-words">
            <span className="capitalize font-semibold">{displayTitle}</span>
            <span className="text-slate-400"> — {displayMessage}</span>
          </div>
        </div>
        <div className="flex items-center gap-2.5 shrink-0 font-mono text-xs tabular-nums">
          {liveUsage &&
            (() => {
              const hasGst = (liveUsage.gst_rate_pct ?? 0) > 0;
              const projInr = effectiveProjectId
                ? hasGst
                  ? liveUsage.project_total_inr_with_gst || liveUsage.project_total_inr
                  : liveUsage.project_total_inr
                : hasGst
                  ? liveUsage.total_inr_with_gst || liveUsage.total_inr
                  : liveUsage.total_inr;
              const runDelta = Math.max(0, projInr - (baselineCostRef.current?.inr ?? projInr));
              if (runDelta <= 0.005) return null;
              return (
                <span className="rounded-md border border-emerald-500/40 bg-emerald-950/60 px-2 py-0.5 text-[11px] text-emerald-200">
                  +₹{runDelta.toFixed(2)}
                </span>
              );
            })()}
          {isActive && (
            <span
              title={etaHint}
              className="rounded-md border border-slate-700/80 bg-slate-950/80 px-2 py-0.5 text-[11px] text-emerald-300"
            >
              ETA: {etaLabel}
            </span>
          )}
          <span className="text-[11px] text-slate-400">{formatDuration(elapsedSec)}</span>
          <span className="font-bold text-slate-200">{pct}%</span>
        </div>
      </div>
      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full transition-all duration-300 ${
            isFailed ? "bg-rose-500" : isStopped ? "bg-amber-500" : isDone ? "bg-emerald-500" : "bg-indigo-500"
          }`}
          style={{ width: `${barWidthPct}%` }}
        />
      </div>
      {job?.error && !isStopped && <p className="text-xs text-rose-400 break-words">{job.error}</p>}
    </div>
  );
}
