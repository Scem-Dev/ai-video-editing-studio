"use client";

import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Loader2, Mic, Sparkles, Square, UserCheck } from "lucide-react";
import { api } from "@/lib/api";
import type { PlannedShort, VoiceProfilesResponse } from "@/lib/schemas";

export type StrategyFilter = "all" | "needs_bridge" | "bridged" | "native_clear";

interface ClonedVoiceSetupBarProps {
  projectId: string;
  shorts: PlannedShort[];
  voiceInfo: VoiceProfilesResponse | null;
  strategyFilter: StrategyFilter;
  onStrategyFilterChange: (f: StrategyFilter) => void;
  onVoiceProfilesUpdated: () => Promise<void>;
}

export function ClonedVoiceSetupBar({
  projectId,
  shorts,
  voiceInfo,
  strategyFilter,
  onStrategyFilterChange,
  onVoiceProfilesUpdated,
}: ClonedVoiceSetupBarProps) {
  const [openClone, setOpenClone] = useState(false);
  const [cloneName, setCloneName] = useState("My Creator Voice");
  const [cloneLang, setCloneLang] = useState(voiceInfo?.detected_language_code || "ta-IN");
  const [recording, setRecording] = useState(false);
  const [consentBlob, setConsentBlob] = useState<Blob | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const recRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    if (voiceInfo?.detected_language_code) {
      setCloneLang(voiceInfo.detected_language_code);
    }
  }, [voiceInfo?.detected_language_code]);

  const nativeCount = shorts.filter((s) => (s.context_strategy || "native_clear") === "native_clear").length;
  const anchorCount = shorts.filter(
    (s) => s.context_strategy === "anchor_clip_prepend" || s.context_strategy === "anchor_plus_banner"
  ).length;
  const bannerOnlyCount = shorts.filter((s) => s.context_strategy === "context_banner_only").length;
  const voBridgeCount = shorts.filter((s) => s.context_strategy === "voiceover_bridge_plus_banner").length;
  const bridgedCount = shorts.length - nativeCount;

  const activeProfile = voiceInfo?.profiles?.[voiceInfo.profiles.length - 1] || null;
  const consentText =
    voiceInfo?.consent_phrases?.[cloneLang] ||
    voiceInfo?.consent_phrases?.["en-US"] ||
    "I am the owner of this voice and I consent to Google using this voice to create a synthetic voice model.";

  async function startConsentRec() {
    setErr(null);
    setMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        setConsentBlob(new Blob(chunksRef.current, { type: mr.mimeType || "audio/webm" }));
      };
      recRef.current = mr;
      setRecording(true);
      mr.start();
    } catch {
      setErr("Microphone permission denied or no mic connected.");
    }
  }

  function stopConsentRec() {
    setRecording(false);
    if (recRef.current && recRef.current.state !== "inactive") {
      recRef.current.stop();
    }
  }

  async function handleRegister() {
    if (!consentBlob) {
      setErr("Record the 1-time consent phrase first.");
      return;
    }
    setBusy(true);
    setErr(null);
    setMsg(null);
    try {
      const res = await api.registerClonedVoice(
        projectId,
        consentBlob,
        cloneName.trim() || "My Creator Voice",
        cloneLang
      );
      setConsentBlob(null);
      setOpenClone(false);
      setMsg(
        `Cloned voice "${res.profile.display_name}" (${res.profile.language_code}) saved permanently! All 3s voiceover intros will now speak in your voice.`
      );
      await onVoiceProfilesUpdated();
    } catch (e) {
      setErr(e instanceof Error ? e.message : "Failed to register cloned voice");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="rounded-xl border border-fuchsia-500/30 bg-fuchsia-950/15 px-4 py-3 space-y-2.5 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1.5 font-semibold text-white">
              <Sparkles className="h-3.5 w-3.5 text-fuchsia-400" />
              Cold-Viewer Clarity &amp; Speaker-Voice AI Bridge
            </span>
            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              {nativeCount} Native Clear
            </span>
            {anchorCount > 0 && (
              <span className="rounded-full bg-sky-500/15 px-2 py-0.5 font-mono text-[10px] text-sky-300">
                {anchorCount} Anchor Spliced
              </span>
            )}
            {bannerOnlyCount > 0 && (
              <span className="rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                {bannerOnlyCount} Context Banner (0s added)
              </span>
            )}
            {voBridgeCount > 0 && (
              <span className="rounded-full bg-fuchsia-500/20 px-2 py-0.5 font-mono text-[10px] text-fuchsia-200">
                {voBridgeCount} 3s Voiceover Bridge (~₹0.07/ea)
              </span>
            )}
          </div>
          <p className="text-[11px] text-slate-300">
            AI audited every Short as a first-time viewer and auto-selected the highest-reach clarity strategy (3s Anchor
            Splice, 0–5s Story Header, or 3s Tamil/Multilingual Voiceover Intro via{" "}
            <code className="font-mono text-fuchsia-200">{voiceInfo?.tts_model || "gemini-3.8-flash-tts"}</code>).
          </p>
        </div>

        {/* Global Cloned Creator Voice Status + 1-Click Setup */}
        <div className="flex flex-wrap items-center gap-2">
          {activeProfile ? (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-950/40 px-2.5 py-1 text-[11px] font-semibold text-emerald-200">
              <UserCheck className="h-3.5 w-3.5 text-emerald-400" />
              Cloned Voice: {activeProfile.display_name} ({activeProfile.language_code})
            </span>
          ) : (
            <span className="rounded-full border border-slate-700 bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-300">
              Voice: Gemini Expressive TTS ({voiceInfo?.detected_language_code || "ta-IN"})
            </span>
          )}
          <button
            type="button"
            onClick={() => setOpenClone((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/50 bg-indigo-950/50 px-3 py-1.5 text-[11px] font-semibold text-indigo-100 hover:bg-indigo-600 hover:text-white"
          >
            <Mic className="h-3.5 w-3.5" />
            {activeProfile ? "Add Another Voice" : "Clone My Own Voice (1-Time)"}
          </button>
        </div>
      </div>

      {/* Strategy Quick Filter */}
      {bridgedCount > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="text-slate-400 mr-1">Filter clarity:</span>
          {(
            [
              { id: "all", label: `All (${shorts.length})` },
              { id: "needs_bridge", label: `3s Voiceover Bridge (${voBridgeCount})` },
              { id: "bridged", label: `Auto-Bridged (${bridgedCount})` },
              { id: "native_clear", label: `Native Clear (${nativeCount})` },
            ] as const
          )
            .filter((x) => x.id === "all" || (x.id === "needs_bridge" ? voBridgeCount > 0 : true))
            .map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onStrategyFilterChange(opt.id)}
                className={`rounded-full px-2.5 py-0.5 font-medium transition ${
                  strategyFilter === opt.id
                    ? "bg-fuchsia-600 text-white"
                    : "border border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600"
                }`}
              >
                {opt.label}
              </button>
            ))}
        </div>
      )}

      {/* Expandable 1-Time Voice Cloning Setup Panel */}
      {openClone && (
        <div className="rounded-xl border border-indigo-500/40 bg-slate-950/90 p-3 space-y-2">
          <p className="font-semibold text-indigo-200">
            1-Time Voice Cloning Setup (Gemini 3.8 Flash TTS · Saved Across All Future Projects)
          </p>
          <p className="text-[11px] text-slate-300">
            We automatically extract a clean 18s sample of your voice from this shoot. Read Google&apos;s required
            1-time consent sentence clearly into your mic, then click Register:
          </p>
          <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 px-3 py-2 text-xs font-medium text-amber-200">
            &ldquo;{consentText}&rdquo;
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={cloneName}
              onChange={(e) => setCloneName(e.target.value)}
              placeholder="Voice label (e.g. Amar Tamil)"
              className="w-44 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
            />
            <select
              value={cloneLang}
              onChange={(e) => setCloneLang(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="ta-IN">Tamil (ta-IN)</option>
              <option value="en-US">English (en-US)</option>
              <option value="hi-IN">Hindi (hi-IN)</option>
            </select>
            {!recording ? (
              <button
                type="button"
                onClick={startConsentRec}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-bold text-slate-950 hover:bg-amber-400"
              >
                <Mic className="h-3.5 w-3.5" />
                {consentBlob ? "Re-record Consent" : "Record Consent"}
              </button>
            ) : (
              <button
                type="button"
                onClick={stopConsentRec}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-bold text-white animate-pulse"
              >
                <Square className="h-3.5 w-3.5" />
                Stop Recording
              </button>
            )}
            <button
              type="button"
              disabled={!consentBlob || busy}
              onClick={handleRegister}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
              Register My Voice
            </button>
          </div>
        </div>
      )}

      {msg && <p className="text-[11px] text-emerald-300">✓ {msg}</p>}
      {err && <p className="text-[11px] text-rose-300">{err}</p>}
    </div>
  );
}
