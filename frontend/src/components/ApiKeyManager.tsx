"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  RefreshCw,
  ShieldCheck,
  X,
  XCircle,
} from "lucide-react";
import { api } from "@/lib/api";
import type { ApiKeyStatus } from "@/lib/schemas";

const OPEN_MODAL_EVENT = "agy:open-api-keys";
const KEYS_CHANGED_EVENT = "agy:api-keys-changed";

export function openApiKeyModal() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent(OPEN_MODAL_EVENT));
  }
}

export function notifyApiKeysChanged(status?: ApiKeyStatus) {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent(KEYS_CHANGED_EVENT, { detail: status }));
  }
}

/**
 * Compact header button that displays live API key health and opens the in-app `.env` API Key Manager.
 */
export function ApiKeyHeaderButton() {
  const [status, setStatus] = useState<ApiKeyStatus | null>(null);

  const refresh = useCallback(async () => {
    try {
      const s = await api.getApiKeyStatus();
      setStatus(s);
    } catch {
      // Backend might still be starting
    }
  }, []);

  useEffect(() => {
    refresh();
    const onChanged = (e: Event) => {
      const detail = (e as CustomEvent<ApiKeyStatus | undefined>).detail;
      if (detail) setStatus(detail);
      else refresh();
    };
    window.addEventListener(KEYS_CHANGED_EVENT, onChanged);
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") refresh();
    }, 20000);
    return () => {
      window.removeEventListener(KEYS_CHANGED_EVENT, onChanged);
      window.clearInterval(id);
    };
  }, [refresh]);

  const st = status?.status;
  const isError = st === "error";
  const isWarning = st === "missing" || st === "quota_warning";
  const isOk = st === "ok" || st === "configured";

  const styleClass = isError
    ? "border-rose-500/60 bg-rose-950/50 text-rose-100 hover:bg-rose-800/60"
    : isWarning
      ? "border-amber-500/60 bg-amber-950/45 text-amber-100 hover:bg-amber-800/50"
      : "border-emerald-500/40 bg-emerald-950/30 text-emerald-200 hover:bg-emerald-800/40";

  const label = isError
    ? "API Key Error"
    : st === "missing"
      ? "Set API Key"
      : st === "quota_warning"
        ? "API Quota Alert"
        : status?.gemini_key_mode === "free_plus_paid"
          ? "API Keys (Free+Paid)"
          : isOk
            ? "API Keys"
            : "API Keys";

  return (
    <button
      type="button"
      onClick={openApiKeyModal}
      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold transition ${styleClass}`}
      title={
        status?.active_alert?.message ||
        (status?.gemini_configured
          ? `Gemini API saved in .env (${status.keys.gemini_api_key.masked || "configured"}) — click to edit or test`
          : "Enter your Gemini API key directly in the app (auto-saved to .env)")
      }
    >
      <KeyRound className="h-3.5 w-3.5" />
      <span>{label}</span>
      {(isError || st === "missing") && (
        <span
          className={`h-2 w-2 rounded-full ${isError ? "bg-rose-400 animate-pulse" : "bg-amber-400 animate-pulse"}`}
        />
      )}
    </button>
  );
}

/**
 * Global API Key Guardian mounted once in RootLayout:
 * 1. Displays a top notification banner automatically when no API key is configured (fresh GitHub install)
 *    or whenever an API call / live test fails (invalid key, revoked key, permission denied, quota exhausted).
 * 2. Renders the in-app API Key setup modal that verifies & saves keys directly to `.env`.
 */
export function ApiKeyGuardian() {
  const [status, setStatus] = useState<ApiKeyStatus | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [testingBanner, setTestingBanner] = useState(false);
  const [toast, setToast] = useState<{ kind: "success" | "error" | "warning"; title: string; message: string } | null>(
    null
  );

  // Modal form fields (blank means "keep existing saved value in .env")
  const [geminiKey, setGeminiKey] = useState("");
  const [paidKey, setPaidKey] = useState("");
  const [pexelsKey, setPexelsKey] = useState("");
  const [pixabayKey, setPixabayKey] = useState("");
  const [clearPaid, setClearPaid] = useState(false);
  const [clearPexels, setClearPexels] = useState(false);
  const [clearPixabay, setClearPixabay] = useState(false);
  const [showPrimary, setShowPrimary] = useState(false);
  const [showPaid, setShowPaid] = useState(false);
  const [showOptionalStock, setShowOptionalStock] = useState(false);
  const [saving, setSaving] = useState(false);
  const [testingModal, setTestingModal] = useState(false);
  const [modalFeedback, setModalFeedback] = useState<{
    kind: "success" | "error" | "warning";
    message: string;
    allowSaveAnyway?: boolean;
  } | null>(null);

  const showToast = useCallback((kind: "success" | "error" | "warning", title: string, message: string) => {
    setToast({ kind, title, message });
  }, []);

  useEffect(() => {
    if (!toast) return;
    const t = window.setTimeout(() => setToast(null), 7000);
    return () => window.clearTimeout(t);
  }, [toast]);

  const fetchStatus = useCallback(async () => {
    try {
      const s = await api.getApiKeyStatus();
      setStatus(s);
      notifyApiKeysChanged(s);
    } catch {
      // Backend might be offline/restarting
    }
  }, []);

  useEffect(() => {
    fetchStatus();
    const onOpen = () => {
      setModalFeedback(null);
      setModalOpen(true);
      fetchStatus();
    };
    window.addEventListener(OPEN_MODAL_EVENT, onOpen);
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") fetchStatus();
    }, 15000);
    return () => {
      window.removeEventListener(OPEN_MODAL_EVENT, onOpen);
      window.clearInterval(id);
    };
  }, [fetchStatus]);

  function resetModalInputs() {
    setGeminiKey("");
    setPaidKey("");
    setPexelsKey("");
    setPixabayKey("");
    setClearPaid(false);
    setClearPexels(false);
    setClearPixabay(false);
    setShowPrimary(false);
    setShowPaid(false);
    setModalFeedback(null);
  }

  async function handleSave(verify: boolean, saveIfUnverified = false) {
    setSaving(true);
    setModalFeedback(null);
    try {
      const res = await api.saveApiKeys({
        gemini_api_key: geminiKey.trim() ? geminiKey.trim() : null,
        gemini_paid_api_key: clearPaid ? null : paidKey.trim() ? paidKey.trim() : null,
        pexels_api_key: clearPexels ? null : pexelsKey.trim() ? pexelsKey.trim() : null,
        pixabay_api_key: clearPixabay ? null : pixabayKey.trim() ? pixabayKey.trim() : null,
        clear_gemini_paid_api_key: clearPaid,
        clear_pexels_api_key: clearPexels,
        clear_pixabay_api_key: clearPixabay,
        verify,
        save_if_unverified: saveIfUnverified,
      });
      setStatus(res.status);
      notifyApiKeysChanged(res.status);

      if (!res.saved && res.verified === false) {
        setModalFeedback({
          kind: "error",
          message: res.message,
          allowSaveAnyway: true,
        });
        showToast("error", "API Key Verification Failed", res.message);
        return;
      }

      if (res.verified === false) {
        setModalFeedback({ kind: "warning", message: res.message });
        showToast("warning", "API Key Saved With Warning", res.message);
      } else {
        setModalFeedback({ kind: "success", message: res.message });
        showToast("success", "API Key Saved to .env", res.message);
        setGeminiKey("");
        setPaidKey("");
        setPexelsKey("");
        setPixabayKey("");
        setClearPaid(false);
        setClearPexels(false);
        setClearPixabay(false);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to save API keys";
      setModalFeedback({ kind: "error", message: msg });
      showToast("error", "API Key Error", msg);
    } finally {
      setSaving(false);
    }
  }

  async function handleTestSaved(fromBanner = false) {
    if (fromBanner) setTestingBanner(true);
    else setTestingModal(true);
    setModalFeedback(null);
    try {
      const res = await api.testApiKeys();
      setStatus(res.status);
      notifyApiKeysChanged(res.status);
      if (res.ok) {
        if (!fromBanner) setModalFeedback({ kind: "success", message: res.message });
        showToast("success", "API Connection Verified", res.message);
      } else {
        if (!fromBanner) setModalFeedback({ kind: "error", message: res.message });
        showToast("error", "API Check Failed", res.message);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to test API key";
      if (!fromBanner) setModalFeedback({ kind: "error", message: msg });
      showToast("error", "API Test Error", msg);
    } finally {
      setTestingBanner(false);
      setTestingModal(false);
    }
  }

  async function handleDismissAlert() {
    try {
      const next = await api.dismissApiKeyAlert();
      setStatus(next);
      notifyApiKeysChanged(next);
    } catch {
      // ignore
    }
  }

  const alert = status?.active_alert && !status.active_alert.dismissed ? status.active_alert : null;
  const isErrAlert = alert?.severity === "error";
  const hasPendingInput = Boolean(
    geminiKey.trim() || paidKey.trim() || pexelsKey.trim() || pixabayKey.trim() || clearPaid || clearPexels || clearPixabay
  );

  return (
    <>
      {/* Persistent Top Notification Banner whenever API key is missing or failing */}
      {alert && (
        <div
          role="alert"
          className={`sticky top-0 z-40 border-b backdrop-blur-md ${
            isErrAlert
              ? "border-rose-500/50 bg-rose-950/90 text-rose-100"
              : "border-amber-500/50 bg-amber-950/90 text-amber-100"
          }`}
        >
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-5 py-2.5 text-xs">
            <div className="flex items-start gap-2.5 min-w-0 flex-1">
              {isErrAlert ? (
                <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
              ) : (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              )}
              <div className="min-w-0">
                <span className="font-bold">{alert.title}: </span>
                <span className="text-slate-100/90">{alert.message}</span>
                {alert.model && (
                  <span className="ml-1.5 rounded bg-black/30 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
                    {alert.model}
                  </span>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => {
                  setModalFeedback(null);
                  setModalOpen(true);
                }}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  isErrAlert
                    ? "bg-rose-500 text-white hover:bg-rose-400"
                    : "bg-amber-400 text-slate-950 hover:bg-amber-300"
                }`}
              >
                <KeyRound className="h-3.5 w-3.5" />
                {alert.code === "missing_key" ? "Enter API Key" : "Fix API Key"}
              </button>
              {alert.code !== "missing_key" && (
                <button
                  type="button"
                  disabled={testingBanner}
                  onClick={() => handleTestSaved(true)}
                  className="inline-flex items-center gap-1 rounded-lg border border-white/20 bg-white/10 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-white/20 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${testingBanner ? "animate-spin" : ""}`} />
                  Re-test
                </button>
              )}
              {alert.code !== "missing_key" && (
                <button
                  type="button"
                  onClick={handleDismissAlert}
                  aria-label="Dismiss API alert"
                  className="rounded-lg p-1 text-white/70 hover:bg-white/10 hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Floating Toast Notification for immediate API test/save feedback */}
      {toast && (
        <div
          role="status"
          className={`fixed bottom-5 right-5 z-50 flex max-w-md items-start gap-3 rounded-2xl border px-4 py-3 text-xs shadow-2xl backdrop-blur-md ${
            toast.kind === "success"
              ? "border-emerald-500/50 bg-emerald-950/95 text-emerald-100"
              : toast.kind === "warning"
                ? "border-amber-500/50 bg-amber-950/95 text-amber-100"
                : "border-rose-500/50 bg-rose-950/95 text-rose-100"
          }`}
        >
          {toast.kind === "success" ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
          ) : toast.kind === "warning" ? (
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          ) : (
            <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          )}
          <div className="min-w-0 flex-1">
            <div className="font-bold">{toast.title}</div>
            <div className="mt-0.5 text-[11px] opacity-90">{toast.message}</div>
          </div>
          <button
            type="button"
            onClick={() => setToast(null)}
            className="rounded p-0.5 opacity-70 hover:opacity-100"
            aria-label="Close notification"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* In-App API Key Setup & `.env` Persistence Modal */}
      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => {
            if (!saving) {
              setModalOpen(false);
              resetModalInputs();
            }
          }}
        >
          <div
            className="w-full max-w-xl overflow-hidden rounded-2xl border border-slate-700 bg-slate-950 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="flex items-center justify-between border-b border-slate-800 px-5 py-4">
              <div className="flex items-center gap-2.5">
                <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600/20 text-indigo-400 ring-1 ring-indigo-500/40">
                  <KeyRound className="h-5 w-5" />
                </div>
                <div>
                  <h2 className="text-base font-bold text-white">API Keys Setup</h2>
                  <p className="text-[11px] text-slate-400">
                    Saved automatically to your local <code className="font-mono text-slate-300">.env</code> file &amp;
                    reused on every launch.
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setModalOpen(false);
                  resetModalInputs();
                }}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="max-h-[76vh] space-y-4 overflow-y-auto px-5 py-4 text-xs">
              {/* Quick Link for New GitHub Users */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-500/30 bg-indigo-950/30 px-3.5 py-2.5">
                <div className="text-indigo-200">
                  Need a free Gemini API key? Create one in 10 seconds at Google AI Studio.
                </div>
                <a
                  href="https://aistudio.google.com/apikey"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-indigo-500"
                >
                  Get API Key
                  <ExternalLink className="h-3 w-3" />
                </a>
              </div>

              {/* Current Status Summary */}
              {status && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3.5 py-2.5">
                  <div className="flex items-center gap-2">
                    <ShieldCheck
                      className={`h-4 w-4 ${
                        status.status === "ok" || status.status === "configured"
                          ? "text-emerald-400"
                          : status.status === "error"
                            ? "text-rose-400"
                            : "text-amber-400"
                      }`}
                    />
                    <span className="text-slate-200">
                      Status:{" "}
                      <strong className="text-white">
                        {status.status === "ok"
                          ? "Verified & Active"
                          : status.status === "configured"
                            ? "Saved in .env"
                            : status.status === "missing"
                              ? "Not Configured Yet"
                              : status.status === "quota_warning"
                                ? "Quota / Rate Limit Warning"
                                : "Verification Error"}
                      </strong>
                    </span>
                  </div>
                  <button
                    type="button"
                    disabled={testingModal || !status.gemini_configured}
                    onClick={() => handleTestSaved(false)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-500/60 hover:text-white disabled:opacity-40"
                  >
                    {testingModal ? <Loader2 className="h-3 w-3 animate-spin" /> : <RefreshCw className="h-3 w-3" />}
                    Test Saved Key
                  </button>
                </div>
              )}

              {/* Inline Feedback / Error Notification inside Modal */}
              {modalFeedback && (
                <div
                  className={`rounded-xl border px-3.5 py-2.5 text-xs ${
                    modalFeedback.kind === "success"
                      ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-200"
                      : modalFeedback.kind === "warning"
                        ? "border-amber-500/40 bg-amber-950/40 text-amber-200"
                        : "border-rose-500/50 bg-rose-950/50 text-rose-200"
                  }`}
                >
                  <div className="flex items-start gap-2">
                    {modalFeedback.kind === "success" ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                    ) : modalFeedback.kind === "warning" ? (
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    ) : (
                      <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                    )}
                    <div className="space-y-2">
                      <div>{modalFeedback.message}</div>
                      {modalFeedback.allowSaveAnyway && (
                        <button
                          type="button"
                          disabled={saving}
                          onClick={() => handleSave(false, true)}
                          className="rounded-lg border border-rose-400/40 bg-rose-900/50 px-2.5 py-1 text-[11px] font-semibold text-rose-100 hover:bg-rose-800/70"
                        >
                          Save to .env anyway (without verification)
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* Primary Gemini API Key */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="font-semibold text-slate-200">
                    Gemini API Key <span className="text-rose-400">*</span>
                  </label>
                  {status?.keys.gemini_api_key.configured ? (
                    <span className="rounded-full bg-emerald-950/60 px-2 py-0.5 font-mono text-[10px] text-emerald-300 ring-1 ring-emerald-500/30">
                      Saved: {status.keys.gemini_api_key.masked}
                    </span>
                  ) : (
                    <span className="text-[10px] text-amber-300">Required for AI editing</span>
                  )}
                </div>
                <div className="relative">
                  <input
                    type={showPrimary ? "text" : "password"}
                    value={geminiKey}
                    onChange={(e) => setGeminiKey(e.target.value)}
                    placeholder={
                      status?.keys.gemini_api_key.configured
                        ? "Leave blank to keep current saved key, or paste new key to replace..."
                        : "Paste your Gemini API key (starts with AIza...)"
                    }
                    autoComplete="off"
                    spellCheck={false}
                    className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2.5 pr-10 font-mono text-xs text-white placeholder:font-sans placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPrimary((v) => !v)}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
                    aria-label="Toggle API key visibility"
                  >
                    {showPrimary ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              {/* Optional Paid Fallback Key */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="font-semibold text-slate-200">
                    Gemini Paid API Key{" "}
                    <span className="font-normal text-slate-400">(Optional auto-failover)</span>
                  </label>
                  <div className="flex items-center gap-2">
                    {status?.keys.gemini_paid_api_key.configured && !clearPaid && (
                      <>
                        <span className="rounded-full bg-indigo-950/60 px-2 py-0.5 font-mono text-[10px] text-indigo-300 ring-1 ring-indigo-500/30">
                          Saved: {status.keys.gemini_paid_api_key.masked}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            setClearPaid(true);
                            setPaidKey("");
                          }}
                          className="text-[10px] text-rose-400 hover:underline"
                        >
                          Remove
                        </button>
                      </>
                    )}
                    {clearPaid && (
                      <button
                        type="button"
                        onClick={() => setClearPaid(false)}
                        className="text-[10px] text-amber-300 hover:underline"
                      >
                        Will remove on save (Undo)
                      </button>
                    )}
                  </div>
                </div>
                <div className="relative">
                  <input
                    type={showPaid ? "text" : "password"}
                    value={paidKey}
                    disabled={clearPaid}
                    onChange={(e) => setPaidKey(e.target.value)}
                    placeholder="Optional: tries Free key ($0) first, auto-switches here if Free hits quota"
                    autoComplete="off"
                    spellCheck={false}
                    className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2.5 pr-10 font-mono text-xs text-white placeholder:font-sans placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-40"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPaid((v) => !v)}
                    className="absolute right-2.5 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white"
                    aria-label="Toggle paid API key visibility"
                  >
                    {showPaid ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              {/* Collapsible Optional Stock B-Roll Keys */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/40">
                <button
                  type="button"
                  onClick={() => setShowOptionalStock((v) => !v)}
                  className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-slate-300 hover:text-white"
                >
                  <span>
                    Optional Stock B-Roll API Keys (Pexels / Pixabay)
                    {(status?.keys.pexels_api_key.configured || status?.keys.pixabay_api_key.configured) && (
                      <span className="ml-2 text-[10px] text-emerald-400">Configured</span>
                    )}
                  </span>
                  {showOptionalStock ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                </button>
                {showOptionalStock && (
                  <div className="space-y-3 border-t border-slate-800 px-3.5 py-3">
                    <div className="space-y-1">
                      <div className="flex items-center justify-between">
                        <label className="text-[11px] font-medium text-slate-300">Pexels API Key</label>
                        {status?.keys.pexels_api_key.configured && !clearPexels && (
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-[10px] text-slate-400">
                              {status.keys.pexels_api_key.masked}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                setClearPexels(true);
                                setPexelsKey("");
                              }}
                              className="text-[10px] text-rose-400 hover:underline"
                            >
                              Remove
                            </button>
                          </div>
                        )}
                      </div>
                      <input
                        type="password"
                        value={pexelsKey}
                        disabled={clearPexels}
                        onChange={(e) => setPexelsKey(e.target.value)}
                        placeholder={
                          clearPexels ? "Will be removed on save" : "Optional Pexels API key for stock videos"
                        }
                        autoComplete="off"
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-white placeholder:font-sans placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-40"
                      />
                    </div>
                    <div className="space-y-1">
                      <div className="flex items-center justify-between">
                        <label className="text-[11px] font-medium text-slate-300">Pixabay API Key</label>
                        {status?.keys.pixabay_api_key.configured && !clearPixabay && (
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-[10px] text-slate-400">
                              {status.keys.pixabay_api_key.masked}
                            </span>
                            <button
                              type="button"
                              onClick={() => {
                                setClearPixabay(true);
                                setPixabayKey("");
                              }}
                              className="text-[10px] text-rose-400 hover:underline"
                            >
                              Remove
                            </button>
                          </div>
                        )}
                      </div>
                      <input
                        type="password"
                        value={pixabayKey}
                        disabled={clearPixabay}
                        onChange={(e) => setPixabayKey(e.target.value)}
                        placeholder={
                          clearPixabay ? "Will be removed on save" : "Optional Pixabay API key for stock videos"
                        }
                        autoComplete="off"
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-white placeholder:font-sans placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none disabled:opacity-40"
                      />
                    </div>
                  </div>
                )}
              </div>

              <p className="text-[11px] text-slate-500">
                Your keys are stored only in your local <code className="font-mono text-slate-400">.env</code> file
                (ignored by Git) and remain saved across restarts until you update them here.
              </p>
            </div>

            {/* Modal Footer */}
            <div className="flex flex-wrap items-center justify-end gap-2 border-t border-slate-800 bg-slate-900/50 px-5 py-3.5">
              <button
                type="button"
                disabled={saving}
                onClick={() => {
                  setModalOpen(false);
                  resetModalInputs();
                }}
                className="rounded-xl border border-slate-700 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 hover:text-white"
              >
                Close
              </button>
              <button
                type="button"
                disabled={saving || !hasPendingInput}
                onClick={() => handleSave(true, false)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
              >
                {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <CheckCircle2 className="h-3.5 w-3.5" />}
                {saving ? "Verifying & Saving..." : "Verify & Save to .env"}
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
