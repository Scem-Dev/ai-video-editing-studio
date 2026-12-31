"use client";

import { useEffect, useRef, useState } from "react";
import {
  CheckCircle2,
  Loader2,
  MapPin,
  Mic,
  Sparkles,
  Square,
  Trash2,
  UserCheck,
  Volume2,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type { PlannedShort, VoiceProfilesResponse } from "@/lib/schemas";

interface ColdViewerContextCardProps {
  projectId: string;
  short: PlannedShort;
  voiceInfo: VoiceProfilesResponse | null;
  onUpdated: () => Promise<void>;
  onVoiceProfilesUpdated: () => Promise<void>;
}

const STRATEGY_META: Record<
  PlannedShort["context_strategy"],
  { label: string; cls: string }
> = {
  native_clear: {
    label: "Native Clear",
    cls: "border-emerald-500/40 bg-emerald-950/40 text-emerald-300",
  },
  anchor_clip_prepend: {
    label: "3s Anchor Spliced",
    cls: "border-sky-500/40 bg-sky-950/40 text-sky-200",
  },
  context_banner_only: {
    label: "0-5s Context Banner (0s added)",
    cls: "border-amber-500/40 bg-amber-950/40 text-amber-200",
  },
  anchor_plus_banner: {
    label: "Anchor + Context Banner",
    cls: "border-indigo-500/40 bg-indigo-950/40 text-indigo-200",
  },
  voiceover_bridge_plus_banner: {
    label: "3s Voiceover Bridge + Banner",
    cls: "border-fuchsia-500/45 bg-fuchsia-950/40 text-fuchsia-200",
  },
};

export function ColdViewerContextCard({
  projectId,
  short,
  voiceInfo,
  onUpdated,
  onVoiceProfilesUpdated,
}: ColdViewerContextCardProps) {
  const strategy = short.context_strategy || "native_clear";
  const meta = STRATEGY_META[strategy] || STRATEGY_META.native_clear;
  const clarity = short.cold_viewer_clarity_score ?? 8.5;
  const hasAudioBridge = Boolean(short.voiceover_bridge_audio_path) && short.voiceover_bridge_source !== "none";

  const [showBridgeControls, setShowBridgeControls] = useState(
    strategy === "voiceover_bridge_plus_banner" || hasAudioBridge
  );
  const [scriptSpoken, setScriptSpoken] = useState(
    short.voiceover_bridge_script_spoken || short.opening_context_headline || ""
  );
  const [scriptEn, setScriptEn] = useState(
    short.voiceover_bridge_script_en || short.opening_context_headline || ""
  );
  const [selectedProfileId, setSelectedProfileId] = useState<string>(
    voiceInfo?.profiles?.[voiceInfo.profiles.length - 1]?.profile_id || ""
  );
  const [busyTts, setBusyTts] = useState(false);
  const [previewAudioUrl, setPreviewAudioUrl] = useState<string | null>(null);
  const [bridgeMsg, setBridgeMsg] = useState<string | null>(null);
  const [bridgeErr, setBridgeErr] = useState<string | null>(null);

  // In-browser 3s Mic Recorder state
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const recRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);

  // One-time Gemini Cloned Voice registration drawer
  const [showCloneSetup, setShowCloneSetup] = useState(false);
  const [cloneName, setCloneName] = useState("My Voice");
  const [cloneLang, setCloneLang] = useState(voiceInfo?.detected_language_code || "ta-IN");
  const [recordingConsent, setRecordingConsent] = useState(false);
  const [consentBlob, setConsentBlob] = useState<Blob | null>(null);
  const [registeringClone, setRegisteringClone] = useState(false);
  const consentRecRef = useRef<MediaRecorder | null>(null);
  const consentChunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    if (!selectedProfileId && voiceInfo?.profiles?.length) {
      setSelectedProfileId(voiceInfo.profiles[voiceInfo.profiles.length - 1].profile_id);
    }
    if (voiceInfo?.detected_language_code) {
      setCloneLang(voiceInfo.detected_language_code);
    }
  }, [voiceInfo, selectedProfileId]);

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  async function handleGenerateTts() {
    if (!scriptSpoken.trim()) {
      setBridgeErr("Enter a short 1-sentence intro script (8-14 words) first.");
      return;
    }
    setBusyTts(true);
    setBridgeErr(null);
    setBridgeMsg(null);
    try {
      const res = await api.generateShortVoiceoverBridge(projectId, short.short_id, {
        script_spoken: scriptSpoken.trim(),
        script_en: scriptEn.trim() || scriptSpoken.trim(),
        language_code: voiceInfo?.detected_language_code || "ta-IN",
        voice_profile_id: selectedProfileId || null,
      });
      setPreviewAudioUrl(mediaUrl(res.audio_url));
      setBridgeMsg(
        `Generated ${res.duration_sec.toFixed(1)}s intro (${res.voice_label || res.source} · ${res.model || "gemini-3.8-flash-tts"}). Will stitch automatically on Stitch All!`
      );
      await onUpdated();
    } catch (err) {
      setBridgeErr(err instanceof Error ? err.message : "Failed to generate Gemini TTS voiceover");
    } finally {
      setBusyTts(false);
    }
  }

  async function startMicRecording() {
    setBridgeErr(null);
    setBridgeMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (timerRef.current) {
          window.clearInterval(timerRef.current);
          timerRef.current = null;
        }
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || "audio/webm" });
        setBusyTts(true);
        try {
          const res = await api.uploadShortVoiceoverBridge(
            projectId,
            short.short_id,
            blob,
            scriptSpoken.trim(),
            scriptEn.trim()
          );
          setPreviewAudioUrl(mediaUrl(res.audio_url));
          setBridgeMsg(`Saved ${res.duration_sec.toFixed(1)}s mic intro! Will prepend seamlessly when stitched.`);
          await onUpdated();
        } catch (err) {
          setBridgeErr(err instanceof Error ? err.message : "Failed to upload recorded mic audio");
        } finally {
          setBusyTts(false);
        }
      };
      recRef.current = mr;
      setRecSec(0);
      setRecording(true);
      mr.start();
      timerRef.current = window.setInterval(() => {
        setRecSec((s) => s + 1);
      }, 1000);
    } catch {
      setBridgeErr("Microphone permission was denied or no mic is connected.");
    }
  }

  function stopMicRecording() {
    setRecording(false);
    if (recRef.current && recRef.current.state !== "inactive") {
      recRef.current.stop();
    }
  }

  async function startConsentRecording() {
    setBridgeErr(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      consentChunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) consentChunksRef.current.push(ev.data);
      };
      mr.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        setConsentBlob(new Blob(consentChunksRef.current, { type: mr.mimeType || "audio/webm" }));
      };
      consentRecRef.current = mr;
      setRecordingConsent(true);
      mr.start();
    } catch {
      setBridgeErr("Microphone access needed to record the 1-time voice consent phrase.");
    }
  }

  function stopConsentRecording() {
    setRecordingConsent(false);
    if (consentRecRef.current && consentRecRef.current.state !== "inactive") {
      consentRecRef.current.stop();
    }
  }

  async function handleRegisterClonedVoice() {
    if (!consentBlob) {
      setBridgeErr("Record the consent phrase first.");
      return;
    }
    setRegisteringClone(true);
    setBridgeErr(null);
    try {
      const res = await api.registerClonedVoice(projectId, consentBlob, cloneName.trim() || "My Voice", cloneLang);
      setSelectedProfileId(res.profile.profile_id);
      setShowCloneSetup(false);
      setConsentBlob(null);
      setBridgeMsg(
        `Cloned voice "${res.profile.display_name}" registered permanently! Future TTS intros will use your own voice.`
      );
      await onVoiceProfilesUpdated();
    } catch (err) {
      setBridgeErr(err instanceof Error ? err.message : "Voice cloning registration failed");
    } finally {
      setRegisteringClone(false);
    }
  }

  async function handleRemoveBridge() {
    setBusyTts(true);
    try {
      await api.deleteShortVoiceoverBridge(projectId, short.short_id);
      setPreviewAudioUrl(null);
      setBridgeMsg("Removed 3s voiceover bridge.");
      await onUpdated();
    } catch (err) {
      setBridgeErr(err instanceof Error ? err.message : "Could not remove bridge");
    } finally {
      setBusyTts(false);
    }
  }

  const consentText =
    voiceInfo?.consent_phrases?.[cloneLang] ||
    voiceInfo?.consent_phrases?.["en-US"] ||
    "I am the owner of this voice and I consent to Google using this voice to create a synthetic voice model.";

  const hasClonedProfiles = (voiceInfo?.profiles?.length || 0) > 0;

  return (
    <div className="rounded-xl border border-slate-800/90 bg-slate-900/60 p-2.5 text-[11px] space-y-2">
      {/* Row 1: Cold-Viewer Clarity Score + AI Strategy Pill + Series Label */}
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={`rounded-full px-2 py-0.5 font-mono font-semibold ${
              clarity >= 8.0
                ? "bg-emerald-500/15 text-emerald-300"
                : clarity >= 6.0
                  ? "bg-amber-500/15 text-amber-300"
                  : "bg-rose-500/15 text-rose-300"
            }`}
            title="Blind first-time viewer clarity score before visual/audio context bridging"
          >
            Cold-Viewer {clarity.toFixed(1)}/10
          </span>
          <span className={`rounded-full border px-2 py-0.5 font-semibold ${meta.cls}`}>
            AI: {meta.label}
          </span>
          {short.series_label && (
            <span className="rounded-full border border-slate-700 bg-slate-950 px-2 py-0.5 font-medium text-slate-300">
              {short.series_label}
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => setShowBridgeControls((v) => !v)}
          className="inline-flex items-center gap-1 text-[10px] font-semibold text-fuchsia-300 hover:text-fuchsia-200"
        >
          <Volume2 className="h-3 w-3" />
          {hasAudioBridge ? "3s Intro Ready ✓" : showBridgeControls ? "Hide 3s Intro" : "+ 3s Voiceover Intro"}
        </button>
      </div>

      {/* Opening Context Preview (0-5s Documentary Banner) */}
      {(short.opening_context_location || short.opening_context_headline || short.opening_context_question) && (
        <div className="rounded-lg border border-amber-500/25 bg-amber-950/20 px-2.5 py-1.5 space-y-0.5">
          {short.opening_context_location && (
            <div className="inline-flex items-center gap-1 font-mono text-[10px] font-bold uppercase tracking-wide text-amber-300">
              <MapPin className="h-3 w-3" />
              {short.opening_context_location}
            </div>
          )}
          {(short.opening_context_question || short.opening_context_headline) && (
            <p className="text-[11px] font-semibold text-white">
              {short.opening_context_question || short.opening_context_headline}
            </p>
          )}
        </div>
      )}

      {short.context_strategy_rationale && (
        <p className="text-[10px] text-slate-400">{short.context_strategy_rationale}</p>
      )}

      {/* 3-Second Intro Voiceover Bridge (Gemini 3.8 Flash TTS Cloned Voice OR 3s Browser Mic) */}
      {showBridgeControls && (
        <div className="space-y-2 rounded-lg border border-fuchsia-500/30 bg-slate-950/90 p-2.5">
          <div className="flex flex-wrap items-center justify-between gap-1.5">
            <span className="font-semibold text-fuchsia-200">
              3-Sec Intro Voiceover Bridge ({voiceInfo?.detected_language_code || "ta-IN"} · ~₹
              {(voiceInfo?.estimated_cost_per_3s_inr ?? 0.07).toFixed(2)})
            </span>
            <button
              type="button"
              onClick={() => setShowCloneSetup((v) => !v)}
              className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-950/50 px-2 py-0.5 text-[10px] font-semibold text-indigo-200 hover:bg-indigo-700/50"
            >
              <UserCheck className="h-3 w-3" />
              {hasClonedProfiles ? "Cloned Voice Active ✓" : "Clone My Voice (1-Time)"}
            </button>
          </div>

          <input
            type="text"
            value={scriptSpoken}
            onChange={(e) => setScriptSpoken(e.target.value)}
            placeholder="Spoken 3s intro in Tamil/Tanglish/English (e.g. டெல்லி சைனீஸ் எம்பஸில அதிகாலை 2 மணிக்கு என்ன நடக்குது பாருங்க...)"
            className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-white placeholder:text-slate-500 focus:border-fuchsia-500 focus:outline-none"
          />
          <input
            type="text"
            value={scriptEn}
            onChange={(e) => setScriptEn(e.target.value)}
            placeholder="English subtitle for the 3s intro (optional)"
            className="w-full rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1 text-[10px] text-slate-200 placeholder:text-slate-500 focus:border-fuchsia-500 focus:outline-none"
          />

          <div className="flex flex-wrap items-center gap-1.5">
            {hasClonedProfiles && (
              <select
                value={selectedProfileId}
                onChange={(e) => setSelectedProfileId(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-slate-200"
              >
                {voiceInfo?.profiles.map((vp) => (
                  <option key={vp.profile_id} value={vp.profile_id}>
                    Voice: {vp.display_name} ({vp.language_code})
                  </option>
                ))}
                <option value="">Prebuilt Gemini TTS (Charon)</option>
              </select>
            )}

            <button
              type="button"
              disabled={busyTts || recording}
              onClick={handleGenerateTts}
              className="inline-flex items-center gap-1 rounded-lg bg-fuchsia-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-fuchsia-500 disabled:opacity-50"
            >
              {busyTts ? <Loader2 className="h-3 w-3 animate-spin" /> : <Sparkles className="h-3 w-3" />}
              {hasClonedProfiles && selectedProfileId ? "Generate My AI Voice" : "Generate Gemini TTS (~₹0.07)"}
            </button>

            {!recording ? (
              <button
                type="button"
                disabled={busyTts}
                onClick={startMicRecording}
                className="inline-flex items-center gap-1 rounded-lg border border-sky-500/50 bg-sky-950/40 px-2.5 py-1 text-[11px] font-semibold text-sky-200 hover:bg-sky-700/50 disabled:opacity-50"
              >
                <Mic className="h-3 w-3" />
                Record 3s Mic
              </button>
            ) : (
              <button
                type="button"
                onClick={stopMicRecording}
                className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white animate-pulse"
              >
                <Square className="h-3 w-3" />
                Stop ({recSec}s)
              </button>
            )}

            {hasAudioBridge && (
              <button
                type="button"
                disabled={busyTts}
                onClick={handleRemoveBridge}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 px-2 py-1 text-[10px] text-slate-400 hover:border-rose-500/50 hover:text-rose-300"
                title="Remove 3s intro voiceover"
              >
                <Trash2 className="h-3 w-3" />
              </button>
            )}
          </div>

          {previewAudioUrl && (
            <audio src={previewAudioUrl} controls className="h-8 w-full" />
          )}

          {/* 1-Time Voice Cloning Consent Panel */}
          {showCloneSetup && (
            <div className="space-y-2 rounded-lg border border-indigo-500/40 bg-indigo-950/25 p-2.5">
              <p className="text-[11px] font-semibold text-indigo-200">
                1-Time Setup: Clone Your Own Voice via Gemini 3.8 Flash TTS
              </p>
              <p className="text-[10px] text-slate-300">
                We auto-extract an 18s clean voice sample from your video. Google requires a 1-time spoken consent
                recording — read this exact sentence clearly, then click Register:
              </p>
              <div className="rounded-md border border-indigo-500/30 bg-slate-950/80 p-2 text-[11px] font-medium text-amber-200">
                &ldquo;{consentText}&rdquo;
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                <input
                  type="text"
                  value={cloneName}
                  onChange={(e) => setCloneName(e.target.value)}
                  placeholder="Voice name (e.g. Amar Tamil)"
                  className="w-36 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-white"
                />
                <select
                  value={cloneLang}
                  onChange={(e) => setCloneLang(e.target.value)}
                  className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[10px] text-slate-200"
                >
                  <option value="ta-IN">Tamil (ta-IN)</option>
                  <option value="en-US">English (en-US)</option>
                  <option value="hi-IN">Hindi (hi-IN)</option>
                </select>
                {!recordingConsent ? (
                  <button
                    type="button"
                    onClick={startConsentRecording}
                    className="inline-flex items-center gap-1 rounded-md bg-amber-500 px-2.5 py-1 text-[10px] font-bold text-slate-950 hover:bg-amber-400"
                  >
                    <Mic className="h-3 w-3" />
                    {consentBlob ? "Re-record Consent" : "Record Consent"}
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={stopConsentRecording}
                    className="inline-flex items-center gap-1 rounded-md bg-rose-600 px-2.5 py-1 text-[10px] font-bold text-white animate-pulse"
                  >
                    <Square className="h-3 w-3" />
                    Stop Consent
                  </button>
                )}
                <button
                  type="button"
                  disabled={!consentBlob || registeringClone}
                  onClick={handleRegisterClonedVoice}
                  className="inline-flex items-center gap-1 rounded-md bg-emerald-600 px-2.5 py-1 text-[10px] font-bold text-white hover:bg-emerald-500 disabled:opacity-40"
                >
                  {registeringClone ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <CheckCircle2 className="h-3 w-3" />
                  )}
                  Register My Voice
                </button>
              </div>
            </div>
          )}

          {bridgeMsg && <p className="text-[10px] text-emerald-300">{bridgeMsg}</p>}
          {bridgeErr && <p className="text-[10px] text-rose-300">{bridgeErr}</p>}
        </div>
      )}
    </div>
  );
}
