"use client";

import { useCallback, useEffect, useState } from "react";
import { Cpu, Flame, RefreshCw, Sparkles, Trash2, Zap } from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type {
  HardwareAutoSetupResponse,
  HealthStatus,
  LocalLlmInstallStatus,
  TrendForgeOverview,
} from "@/lib/schemas";

interface Props {
  health: HealthStatus | null;
  onHardwareUpdated?: () => void;
}

export function HardwareCreativeEnginePanel({ health, onHardwareUpdated }: Props) {
  const [expanded, setExpanded] = useState(false);
  const [overview, setOverview] = useState<TrendForgeOverview | null>(null);
  const [setupReport, setSetupReport] = useState<HardwareAutoSetupResponse | null>(null);
  const [installStatus, setInstallStatus] = useState<LocalLlmInstallStatus | null>(null);
  const [optimizing, setOptimizing] = useState(false);
  const [forging, setForging] = useState(false);
  const [niche, setNiche] = useState("auto");
  const [customTrend, setCustomTrend] = useState("");
  const [notice, setNotice] = useState<string | null>(null);

  const activeInstall = installStatus || health?.local_llm_install || null;
  const isInstallingLlm = Boolean(
    activeInstall &&
      ["checking", "installing_ollama", "starting_daemon", "pulling_model", "verifying"].includes(activeInstall.state)
  );

  useEffect(() => {
    if (!isInstallingLlm) return;
    const timer = window.setInterval(async () => {
      try {
        const st = await api.getLocalLlmInstallStatus();
        setInstallStatus(st);
        if (st.state === "ready" || st.state === "failed" || st.state === "skipped") {
          setNotice(st.message);
          onHardwareUpdated?.();
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [isInstallingLlm, onHardwareUpdated]);

  const loadOverview = useCallback(async () => {
    try {
      const data = await api.getTrendSkillsCatalog();
      setOverview(data);
    } catch {
      // Backend might not be reachable yet
    }
  }, []);

  useEffect(() => {
    if (expanded) {
      loadOverview();
    }
  }, [expanded, loadOverview]);

  async function handleAutoSetup() {
    setOptimizing(true);
    setNotice(null);
    try {
      const res = await api.runHardwareAutoSetup(true, true);
      setSetupReport(res);
      if (res.local_llm_install) setInstallStatus(res.local_llm_install);
      setNotice(res.actions_taken[0] || res.local_llm_install?.message || "Hardware auto-setup completed.");
      onHardwareUpdated?.();
      await loadOverview();
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Auto-setup failed");
    } finally {
      setOptimizing(false);
    }
  }

  async function handleForgeTrendSkill() {
    setForging(true);
    setNotice(null);
    try {
      const res = await api.autoForgeTrendSkills({
        niche,
        count: 1,
        custom_trend_prompt: customTrend.trim(),
        use_local_llm: true,
      });
      if (res.forged.length > 0) {
        const names = res.forged.map((f) => f.name).join(", ");
        setNotice(
          `Forged & verified new Instagram trend skill: ${names} (via ${res.ai_source}) · Total effects: ${res.total_registered_effects}`
        );
        setCustomTrend("");
      } else {
        setNotice("All curated trend seeds for this niche are already installed — enter a custom trend prompt to forge more!");
      }
      await loadOverview();
    } catch (err) {
      setNotice(err instanceof Error ? err.message : "Trend skill forge failed");
    } finally {
      setForging(false);
    }
  }

  async function handleDeleteTrendSkill(effectId: string) {
    try {
      await api.deleteLearnedSkill(effectId);
      await loadOverview();
    } catch {
      // ignore
    }
  }

  const hw = health?.hardware;
  const gpuLabel = hw?.gpu_name
    ? `${hw.gpu_name.replace(/^NVIDIA\s+(GeForce\s+)?/i, "")} (${hw.gpu_vram_gb ?? "?"} GB)`
    : `CPU (${hw?.cpu_count ?? "?"} threads)`;

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/60 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2.5 text-xs">
          <span className="inline-flex items-center gap-1.5 font-semibold text-indigo-300">
            <Cpu className="h-4 w-4" />
            Adaptive GPU Creative Engine
          </span>
          <span className="rounded-full bg-slate-800 px-2.5 py-0.5 text-slate-200">{gpuLabel}</span>
          {hw?.gpu_tier && (
            <span className="rounded-full bg-indigo-950/70 px-2.5 py-0.5 text-indigo-200 ring-1 ring-indigo-500/30">
              Tier: {hw.gpu_tier} · VRAM: {hw.vram_mode}
            </span>
          )}
          {hw?.active_local_llm && (
            <span className="rounded-full bg-emerald-950/60 px-2.5 py-0.5 text-emerald-200 ring-1 ring-emerald-500/30">
              Local LLM: {hw.active_local_llm} ($0)
            </span>
          )}
          {hw?.supports_3d_shaders && (
            <span className="rounded-full bg-fuchsia-950/60 px-2.5 py-0.5 text-fuchsia-200 ring-1 ring-fuchsia-500/30">
              3D WebGL Shaders Ready
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={optimizing}
            onClick={handleAutoSetup}
            className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-800/40 disabled:opacity-50"
          >
            <Zap className="h-3.5 w-3.5" />
            {optimizing ? "Optimizing..." : "Auto-Setup for This PC"}
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-fuchsia-500/40 bg-fuchsia-950/35 px-3 py-1.5 text-xs font-medium text-fuchsia-200 hover:bg-fuchsia-800/40"
          >
            <Flame className="h-3.5 w-3.5" />
            {expanded ? "Hide Trend Forge" : "Instagram Trend Skill Forge"}
          </button>
        </div>
      </div>

      {notice && (
        <div className="mx-5 mb-3 rounded-xl border border-indigo-500/30 bg-indigo-950/30 px-3.5 py-2 text-xs text-indigo-200">
          {notice}
        </div>
      )}

      {isInstallingLlm && activeInstall && (
        <div className="mx-5 mb-3 rounded-xl border border-emerald-500/35 bg-emerald-950/25 px-3.5 py-2.5 text-xs text-emerald-100 space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium">{activeInstall.message}</span>
            <span className="font-mono text-emerald-300">{Math.round(activeInstall.progress_pct)}%</span>
          </div>
          <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
            <div
              className="h-full bg-emerald-400 transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(4, activeInstall.progress_pct))}%` }}
            />
          </div>
        </div>
      )}

      {expanded && (
        <div className="border-t border-slate-800/80 px-5 py-4 space-y-4">
          {/* Hardware Capabilities Summary & Recommendations */}
          <div className="grid gap-3 md:grid-cols-3 text-xs">
            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-1">
              <div className="font-semibold text-slate-200">Hybrid Cloud + Local AI</div>
              <div className="text-slate-400">
                Mode: <span className="text-indigo-300">{hw?.creative_engine_mode || "cloud_only"}</span>
              </div>
              <div className="text-slate-400">
                Local Text: <span className="text-slate-200">{hw?.active_local_llm || "Not detected"}</span>
              </div>
              <div className="text-slate-400">
                Local Vision: <span className="text-slate-200">{hw?.active_local_vision_llm || "None"}</span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-1">
              <div className="font-semibold text-slate-200">GPU Render & Matting</div>
              <div className="text-slate-400">
                Encoder: <span className="text-emerald-300">{hw?.video_encoder || "libx264"}</span> · Remotion{" "}
                <span className="text-slate-200">{hw?.remotion_concurrency ?? 1}x ({hw?.remotion_gl || "cpu"})</span>
              </div>
              <div className="text-slate-400">
                Matting: <span className="text-slate-200">{hw?.matting_backend || "grabcut"}</span> · Whisper{" "}
                <span className="text-slate-200">{hw?.whisper_device || "cpu"}</span>
              </div>
              <div className="text-slate-400">
                Total Active Skills: <span className="text-fuchsia-300 font-semibold">{overview?.total_effects ?? "165+"}</span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3 space-y-1">
              <div className="font-semibold text-slate-200">Recent Aesthetic DNA Rotation</div>
              {overview && overview.aesthetic_dna_history.length > 0 ? (
                <div className="flex flex-wrap gap-1 pt-0.5">
                  {overview.aesthetic_dna_history.slice(-4).map((item, idx) => (
                    <span
                      key={`${item.dna_id}-${idx}`}
                      className="inline-flex items-center gap-1 rounded-md bg-slate-900 px-2 py-0.5 text-[11px] text-slate-300 border border-slate-700"
                    >
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: item.accent_hex || "#38bdf8" }}
                      />
                      {item.dna_id}
                    </span>
                  ))}
                </div>
              ) : (
                <p className="text-slate-500">
                  Every new video automatically rotates across 8 distinct Visual DNA worlds (Liquid Glass, Cutout Collage, 3D Prism, Swiss Poster, etc.).
                </p>
              )}
            </div>
          </div>

          {setupReport && setupReport.recommendations.length > 0 && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/20 px-3.5 py-2 text-xs text-amber-200 space-y-1">
              <div className="font-semibold">Optional Upgrades for Even Higher Quality:</div>
              {setupReport.recommendations.map((rec, i) => (
                <div key={i}>• {rec}</div>
              ))}
            </div>
          )}

          {/* Auto-Forge Instagram Trend Skill Bar */}
          <div className="rounded-xl border border-fuchsia-500/30 bg-slate-950/75 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
                  <Sparkles className="h-4 w-4 text-fuchsia-400" />
                  Auto-Forge New Instagram Trend Skills (Zero-Touch Verified)
                </h3>
                <p className="text-xs text-slate-400">
                  Generates a brand-new Remotion 2D/3D + Python fallback effect plugin, verifies its schema & live test render, and adds it straight into the AI Director’s registry.
                </p>
              </div>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-12">
              <select
                value={niche}
                onChange={(e) => setNiche(e.target.value)}
                className="sm:col-span-3 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-200"
              >
                <option value="auto">Current IG Trends (Auto)</option>
                <option value="tech">Tech & AI Reels</option>
                <option value="storytelling">Storytelling & Vlogs</option>
                <option value="business">Business & Finance</option>
                <option value="luxury">Luxury & Editorial</option>
                <option value="automotive">Automotive & Product</option>
                <option value="fitness">Fitness & Hype</option>
              </select>
              <input
                type="text"
                value={customTrend}
                onChange={(e) => setCustomTrend(e.target.value)}
                placeholder="Optional trend style (e.g., 'Apple liquid glass pill', '90s ripped zine stamp')"
                className="sm:col-span-6 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-white placeholder:text-slate-500"
              />
              <button
                type="button"
                disabled={forging}
                onClick={handleForgeTrendSkill}
                className="sm:col-span-3 inline-flex items-center justify-center gap-1.5 rounded-lg bg-fuchsia-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-fuchsia-500 disabled:opacity-50"
              >
                {forging ? <RefreshCw className="h-3.5 w-3.5 animate-spin" /> : <Flame className="h-3.5 w-3.5" />}
                {forging ? "Forging & Verifying..." : "Auto-Add Trend Skill"}
              </button>
            </div>

            {overview && overview.trend_skills.length > 0 && (
              <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3 pt-1">
                {overview.trend_skills.map((sk) => (
                  <div
                    key={sk.effect_id}
                    className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-900/80 p-2.5"
                  >
                    {sk.preview_gif_url && (
                      <img
                        src={mediaUrl(sk.preview_gif_url) || ""}
                        alt={sk.name}
                        className="h-14 w-10 rounded-lg object-cover border border-slate-700 bg-slate-950 shrink-0"
                      />
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="truncate text-xs font-semibold text-white">{sk.name}</div>
                      <div className="truncate text-[11px] text-slate-400">
                        {sk.layout_archetype} · {sk.engine}
                      </div>
                      <div className="truncate text-[10px] text-emerald-400">
                        Verified: {sk.verification_checks.join(" · ") || "ok"}
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDeleteTrendSkill(sk.effect_id)}
                      className="rounded-lg p-1.5 text-slate-500 hover:bg-rose-950/50 hover:text-rose-300"
                      title="Remove forged trend skill"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
