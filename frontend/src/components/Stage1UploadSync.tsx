"use client";

import { useState } from "react";
import { Upload, Film, AudioLines, RefreshCw, Trash2, CheckCircle2, Palette, ImagePlus, Clapperboard, FolderOpen } from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type { MediaAsset, MediaRole, Project, StyleProfile } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

const STYLE_PROFILES: { id: StyleProfile; label: string; desc: string }[] = [
  { id: "auto", label: "Auto (Balanced)", desc: "AI picks the best mix of captions, B-roll & callouts" },
  {
    id: "bento_explainer",
    label: "Bento Explainer",
    desc: "Dark dot-grid canvas, bottom PiP, checklists, flowcharts & KPI cards",
  },
  {
    id: "viral_retention",
    label: "Viral Retention",
    desc: "Fast hooks, 3D phone mockups, screen-in-screen, meme cutaways & whip-pans",
  },
  {
    id: "commercial_matting",
    label: "Commercial Matting",
    desc: "Top B-roll split header, sunburst charts, icon steppers & behind-head carousel",
  },
  {
    id: "lifestyle_vlog",
    label: "Lifestyle Vlog",
    desc: "Warm cinematic grade, huge behind-subject depth text, user B-roll & triptych",
  },
];

interface Stage1UploadSyncProps {
  project: Project;
  onRefresh: () => Promise<void>;
}

interface UploadItemState {
  id: string;
  filename: string;
  role: MediaRole;
  progress: number;
  status: "queued" | "uploading" | "processing" | "done" | "error";
  error?: string;
}

export function Stage1UploadSync({ project, onRefresh }: Stage1UploadSyncProps) {
  const [uploading, setUploading] = useState<MediaRole | null>(null);
  const [uploadQueue, setUploadQueue] = useState<UploadItemState[]>([]);
  const [localPathInput, setLocalPathInput] = useState<string>("");
  const [localPathRole, setLocalPathRole] = useState<MediaRole>("raw_video");
  const [splitSpeechGaps, setSplitSpeechGaps] = useState<boolean>(false);
  const [importingLocal, setImportingLocal] = useState<boolean>(false);
  const [pickingRole, setPickingRole] = useState<MediaRole | null>(null);
  const [indexingPool, setIndexingPool] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [selectedVideoId, setSelectedVideoId] = useState<string>("");
  const [selectedAudioId, setSelectedAudioId] = useState<string>("");
  const [previewAsset, setPreviewAsset] = useState<MediaAsset | null>(null);

  const videos = project.assets.filter((a) => a.role === "raw_video");
  const audios = project.assets.filter((a) => a.role === "external_audio");
  const userBrolls = project.assets.filter((a) => a.role === "user_b_roll");
  const cutaways = project.assets.filter((a) => a.role === "cutaway_library");

  const activePreview = previewAsset || videos[0] || userBrolls[0] || null;
  const activeVideoSrc = mediaUrl(
    activePreview?.proxy_url || activePreview?.synced_url || activePreview?.original_url
  );

  async function handleAudioModeToggle(mode: "embedded" | "external") {
    setError(null);
    try {
      await api.updateProject(project.id, { audio_mode: mode });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update audio mode");
    }
  }

  async function handleStyleChange(style: StyleProfile) {
    setError(null);
    try {
      await api.updateProject(project.id, { style_profile: style });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update edit style");
    }
  }

  async function handleFileUpload(files: FileList | null, role: MediaRole, inputEl?: HTMLInputElement | null) {
    if (!files || files.length === 0) return;
    const fileArr = Array.from(files);
    if (inputEl) inputEl.value = "";
    setError(null);
    setUploading(role);

    const initialQueue: UploadItemState[] = fileArr.map((f, idx) => ({
      id: `${Date.now()}_${idx}_${f.name}`,
      filename: f.name,
      role,
      progress: 0,
      status: "queued",
    }));
    setUploadQueue(initialQueue);

    let anyFailed = false;
    try {
      for (let i = 0; i < fileArr.length; i++) {
        const file = fileArr[i];
        const itemId = initialQueue[i].id;
        setUploadQueue((prev) =>
          prev.map((it) => (it.id === itemId ? { ...it, status: "uploading", progress: 2 } : it))
        );
        try {
          const uploaded = await api.uploadMedia(project.id, file, role, (pct, phase) => {
            setUploadQueue((prev) =>
              prev.map((it) => (it.id === itemId ? { ...it, progress: pct, status: phase } : it))
            );
          });
          setUploadQueue((prev) =>
            prev.map((it) => (it.id === itemId ? { ...it, progress: 100, status: "done" } : it))
          );
          if (role === "raw_video" || role === "user_b_roll") setPreviewAsset(uploaded);
        } catch (err) {
          anyFailed = true;
          const msg = err instanceof Error ? err.message : "Upload failed";
          setUploadQueue((prev) =>
            prev.map((it) => (it.id === itemId ? { ...it, status: "error", error: msg } : it))
          );
        }
      }
      if (role === "user_b_roll" || role === "cutaway_library") {
        setIndexingPool(true);
        try {
          await api.indexMediaPool(project.id);
        } finally {
          setIndexingPool(false);
        }
      }
      await onRefresh();
      if (anyFailed) {
        setError("Some files failed to upload — check per-file status below.");
      }
    } finally {
      setUploading(null);
    }
  }

  async function handlePickNativeLocalFiles(role: MediaRole) {
    setError(null);
    setPickingRole(role);
    try {
      const picked = await api.pickLocalFiles(role);
      if (!picked.file_paths || picked.file_paths.length === 0) {
        return;
      }
      const job = await api.importLocalFiles(
        project.id,
        picked.file_paths,
        role,
        role === "raw_video" ? splitSpeechGaps : false
      );
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to link local files");
    } finally {
      setPickingRole(null);
    }
  }

  async function handleImportLocalPath() {
    if (!localPathInput.trim()) return;
    setError(null);
    setImportingLocal(true);
    try {
      const job = await api.importLocalPath(
        project.id,
        localPathInput.trim(),
        localPathRole,
        splitSpeechGaps
      );
      setActiveJobId(job.id);
      setLocalPathInput("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start local file/folder import");
    } finally {
      setImportingLocal(false);
    }
  }

  async function handleRunSync() {
    const vId = selectedVideoId || videos[0]?.id;
    const aId = selectedAudioId || audios[0]?.id;
    if (!vId || !aId) {
      setError("Select both a raw video clip and an external audio file to sync.");
      return;
    }
    setError(null);
    try {
      const job = await api.triggerAudioSync(project.id, vId, aId);
      setActiveJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start audio sync");
    }
  }

  async function handleDelete(assetId: string) {
    try {
      await api.deleteMedia(project.id, assetId);
      if (previewAsset?.id === assetId) setPreviewAsset(null);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  }

  return (
    <div className="space-y-6">
      {/* Audio Mode Selector */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div>
          <h2 className="text-lg font-semibold text-white">Stage 1: Media Ingestion & Audio Sync</h2>
          <p className="text-sm text-slate-400">
            Link raw clips directly from your folder in &lt;1 second (zero proxy transcoding needed for uncut raw footage; only short stitched cuts build proxies).
          </p>
        </div>
        <div className="inline-flex rounded-xl border border-slate-700 bg-slate-950 p-1">
          <button
            type="button"
            onClick={() => handleAudioModeToggle("embedded")}
            className={`rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
              project.audio_mode === "embedded"
                ? "bg-indigo-600 text-white shadow"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Embedded Audio
          </button>
          <button
            type="button"
            onClick={() => handleAudioModeToggle("external")}
            className={`rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
              project.audio_mode === "external"
                ? "bg-indigo-600 text-white shadow"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Separate External Audio
          </button>
        </div>
      </div>

      {/* Edit Style Profile Selector */}
      <div className="rounded-2xl border border-indigo-500/25 bg-slate-900/60 p-4 space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-white">
            <Palette className="h-4 w-4 text-indigo-400" />
            Edit Style Profile (Guides Storyboard, Effects, Captions &amp; Pacing)
          </h3>
          <span className="font-mono text-[11px] text-indigo-300">{project.style_profile || "auto"}</span>
        </div>
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-5">
          {STYLE_PROFILES.map((sp) => {
            const active = (project.style_profile || "auto") === sp.id;
            return (
              <button
                key={sp.id}
                type="button"
                onClick={() => handleStyleChange(sp.id)}
                className={`rounded-xl border p-3 text-left transition ${
                  active
                    ? "border-indigo-500 bg-indigo-600/20 text-white shadow"
                    : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                }`}
              >
                <p className="text-xs font-semibold">{sp.label}</p>
                <p className="mt-1 text-[11px] leading-snug text-slate-400">{sp.desc}</p>
              </button>
            );
          })}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <JobProgressBar
        jobId={activeJobId}
        onComplete={async () => {
          await onRefresh();
        }}
      />

      {/* Upload Dropzones + Proxy Preview */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          {/* Primary Zero-Copy Raw Video Picker (Saves Proxies & Data Inside Raw Video Folder!) */}
          <button
            type="button"
            disabled={pickingRole !== null || uploading !== null}
            onClick={() => handlePickNativeLocalFiles("raw_video")}
            className="flex w-full cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-indigo-500/60 bg-indigo-950/20 p-6 text-center transition hover:border-indigo-400 hover:bg-indigo-950/40 disabled:opacity-50"
          >
            <Film className="h-8 w-8 text-indigo-400" />
            <span className="mt-2 font-semibold text-white">
              {pickingRole === "raw_video"
                ? "Opening Windows File Picker..."
                : "Select Raw Video Clip(s) (Zero C: Copy)"}
            </span>
            <span className="mt-1 text-xs text-slate-300">
              Links directly from your folder/USB &amp; creates{" "}
              <code className="font-mono text-indigo-300">_ai_studio_data\</code> inside your raw video folder
            </span>
          </button>

          <label className="flex items-center gap-2 px-1 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={splitSpeechGaps}
              onChange={(e) => setSplitSpeechGaps(e.target.checked)}
              className="h-3.5 w-3.5 accent-indigo-500"
            />
            <span>
              Optional: Auto-split very long (&gt;1 min) raw videos at speech pauses into{" "}
              <code className="font-mono text-slate-200">_ai_studio_data\...\splits\</code>
            </span>
          </label>

          {/* Optional User B-Roll & Cutaway Assets (Also Zero-Copy Native Picker!) */}
          <div className="grid gap-3 sm:grid-cols-2">
            <button
              type="button"
              disabled={pickingRole !== null || uploading !== null}
              onClick={() => handlePickNativeLocalFiles("user_b_roll")}
              className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-4 text-center transition hover:border-emerald-500/70 hover:bg-slate-900/70 disabled:opacity-50"
            >
              <Clapperboard className="h-6 w-6 text-emerald-400" />
              <span className="mt-1.5 text-xs font-medium text-slate-100">
                {pickingRole === "user_b_roll"
                  ? "Selecting B-Roll..."
                  : `Select User B-Roll (${userBrolls.length})`}
              </span>
              <span className="mt-0.5 text-[11px] text-slate-400">Zero-copy link from your drive</span>
            </button>
            <button
              type="button"
              disabled={pickingRole !== null || uploading !== null}
              onClick={() => handlePickNativeLocalFiles("cutaway_library")}
              className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-4 text-center transition hover:border-amber-500/70 hover:bg-slate-900/70 disabled:opacity-50"
            >
              <ImagePlus className="h-6 w-6 text-amber-400" />
              <span className="mt-1.5 text-xs font-medium text-slate-100">
                {pickingRole === "cutaway_library"
                  ? "Selecting Cutaways..."
                  : `Select Cutaways (${cutaways.length})`}
              </span>
              <span className="mt-0.5 text-[11px] text-slate-400">PNG props, logos, reaction clips</span>
            </button>
          </div>

          {/* Whole-Folder Link or Path Input */}
          <div className="rounded-2xl border border-sky-500/25 bg-sky-950/15 p-3.5 space-y-2.5">
            <p className="text-xs font-semibold text-sky-200">
              Or Link an Entire Shoot Folder in 1 Click
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={async () => {
                  const res = await api.pickLocalFolder().catch(() => ({ folder_path: "" }));
                  if (res.folder_path) setLocalPathInput(res.folder_path);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/50 bg-sky-950/60 px-2.5 py-1.5 text-xs font-semibold text-sky-200 hover:bg-sky-600 hover:text-white"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Browse Entire Folder
              </button>
              <input
                type="text"
                value={localPathInput}
                onChange={(e) => setLocalPathInput(e.target.value)}
                placeholder='e.g. "E:\Shoot"'
                className="min-w-[160px] flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
              />
              <select
                value={localPathRole}
                onChange={(e) => setLocalPathRole(e.target.value as MediaRole)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
              >
                <option value="raw_video">A-Roll</option>
                <option value="user_b_roll">B-Roll</option>
                <option value="cutaway_library">Cutaway</option>
                <option value="external_audio">Audio</option>
              </select>
              <button
                type="button"
                disabled={importingLocal || !localPathInput.trim()}
                onClick={handleImportLocalPath}
                className="rounded-lg bg-sky-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-500 disabled:opacity-40"
              >
                {importingLocal ? "Linking..." : "Link Folder"}
              </button>
            </div>
            <label className="inline-block cursor-pointer pt-1 text-[11px] text-slate-400 underline hover:text-slate-200">
              Accessing from another device? Browser upload (saves into project folder)
              <input
                type="file"
                accept="video/*"
                multiple
                disabled={uploading !== null}
                className="hidden"
                onChange={(e) => handleFileUpload(e.target.files, "raw_video", e.currentTarget)}
              />
            </label>
          </div>

          {/* Per-Video Upload & Proxy Progress List */}
          {uploadQueue.length > 0 && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-3.5 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-200">
                  Upload Progress ({uploadQueue.filter((u) => u.status === "done").length}/{uploadQueue.length})
                </span>
                {uploading === null && (
                  <button
                    type="button"
                    onClick={() => setUploadQueue([])}
                    className="text-[11px] text-slate-400 hover:text-white"
                  >
                    Clear
                  </button>
                )}
              </div>
              <div className="max-h-48 space-y-2 overflow-y-auto pr-1">
                {uploadQueue.map((item) => (
                  <div key={item.id} className="rounded-xl border border-slate-800 bg-slate-950/70 p-2 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-medium text-slate-200">{item.filename}</span>
                      <span
                        className={`shrink-0 font-mono text-[11px] ${
                          item.status === "done"
                            ? "text-emerald-400"
                            : item.status === "error"
                            ? "text-rose-400"
                            : "text-indigo-300"
                        }`}
                      >
                        {item.status === "queued"
                          ? "Queued"
                          : item.status === "uploading"
                          ? `Uploading ${item.progress}%`
                          : item.status === "processing"
                          ? "Building proxy..."
                          : item.status === "done"
                          ? "Done ✓"
                          : "Failed"}
                      </span>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full transition-all duration-200 ${
                          item.status === "error"
                            ? "bg-rose-500"
                            : item.status === "done"
                            ? "bg-emerald-500"
                            : "bg-indigo-500"
                        }`}
                        style={{ width: `${item.status === "done" ? 100 : item.progress}%` }}
                      />
                    </div>
                    {item.error && <p className="mt-1 text-[11px] text-rose-400">{item.error}</p>}
                  </div>
                ))}
              </div>
            </div>
          )}
          {indexingPool && (
            <p className="text-xs text-emerald-300">Indexing uploaded B-roll &amp; cutaway library for AI matching...</p>
          )}

          {/* External Audio Zero-Copy Picker */}
          {project.audio_mode === "external" && (
            <button
              type="button"
              disabled={pickingRole !== null || uploading !== null}
              onClick={() => handlePickNativeLocalFiles("external_audio")}
              className="flex w-full cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-700 bg-slate-900/40 p-6 text-center transition hover:border-emerald-500/70 hover:bg-slate-900/80 disabled:opacity-50"
            >
              <AudioLines className="h-8 w-8 text-emerald-400" />
              <span className="mt-2 font-medium text-slate-100">
                {pickingRole === "external_audio"
                  ? "Selecting External Audio..."
                  : "Select External Audio Track(s) (Zero Copy)"}
              </span>
              <span className="mt-1 text-xs text-slate-400">WAV, M4A, MP3 — auto-aligned via FFT cross-correlation</span>
            </button>
          )}

          {/* Waveform Sync Panel */}
          {project.audio_mode === "external" && videos.length > 0 && audios.length > 0 && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
              <h3 className="text-sm font-semibold text-white">Waveform Auto-Sync</h3>
              <div className="grid gap-2 sm:grid-cols-2">
                <select
                  value={selectedVideoId || videos[0]?.id}
                  onChange={(e) => setSelectedVideoId(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
                >
                  {videos.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.filename}
                    </option>
                  ))}
                </select>
                <select
                  value={selectedAudioId || audios[0]?.id}
                  onChange={(e) => setSelectedAudioId(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100"
                >
                  {audios.map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.filename}
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                onClick={handleRunSync}
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500"
              >
                <RefreshCw className="h-4 w-4" />
                Align & Sync External Audio
              </button>
            </div>
          )}
        </div>

        {/* Video Proxy Player */}
        <div className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col">
          <div className="mb-3 flex items-center justify-between">
            <span className="text-sm font-medium text-slate-200">
              {activePreview ? `Direct On-Demand Preview: ${activePreview.filename}` : "On-Demand Video Preview"}
            </span>
            {activePreview?.sync_offset_ms != null && (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Synced ({activePreview.sync_offset_ms >= 0 ? "+" : ""}
                {activePreview.sync_offset_ms.toFixed(1)} ms · {Math.round((activePreview.sync_confidence || 0) * 100)}% conf)
              </span>
            )}
          </div>
          {activeVideoSrc ? (
            <div className="flex w-full justify-center rounded-xl bg-black/90 p-1">
              <video
                key={activeVideoSrc}
                src={activeVideoSrc}
                controls
                preload="metadata"
                className={
                  (activePreview?.height || 0) > (activePreview?.width || 0)
                    ? "aspect-[9/16] max-h-[500px] w-auto rounded-lg bg-black object-contain"
                    : "aspect-video w-full rounded-lg bg-black object-contain"
                }
              />
            </div>
          ) : (
            <div className="flex aspect-video w-full flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-950/70 text-slate-500">
              <Upload className="h-8 w-8 mb-2 opacity-60" />
              <p className="text-sm">Upload a raw video clip to inspect its 720p proxy</p>
            </div>
          )}
        </div>
      </div>

      {/* Uploaded Media Inventory */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5">
        <h3 className="text-sm font-semibold text-slate-200 mb-3">
          Project Media Assets ({project.assets.length})
        </h3>
        {project.assets.length === 0 ? (
          <p className="text-sm text-slate-500">No media files uploaded yet.</p>
        ) : (
          <div className="divide-y divide-slate-800">
            {project.assets.map((asset) => (
              <div
                key={asset.id}
                className="flex flex-wrap items-center justify-between gap-3 py-3 text-sm"
              >
                <button
                  type="button"
                  onClick={() => asset.role === "raw_video" && setPreviewAsset(asset)}
                  className="flex items-center gap-3 text-left hover:text-indigo-300"
                >
                  {asset.role === "raw_video" ? (
                    <Film className="h-4 w-4 text-indigo-400" />
                  ) : (
                    <AudioLines className="h-4 w-4 text-emerald-400" />
                  )}
                  <div>
                    <p className="font-medium text-slate-100">{asset.filename}</p>
                    <p className="text-xs text-slate-400">
                      {asset.role === "raw_video"
                        ? `${asset.width || "?"}x${asset.height || "?"} · ${asset.fps || "?"} fps · ${(asset.duration_sec || 0).toFixed(2)}s`
                        : `${asset.sample_rate || "?"} Hz · ${asset.channels || "?"}ch · ${(asset.duration_sec || 0).toFixed(2)}s`}
                    </p>
                  </div>
                </button>
                <div className="flex items-center gap-3">
                  {asset.synced_path && (
                    <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs text-emerald-300">
                      Synced
                    </span>
                  )}
                  <button
                    type="button"
                    onClick={() => handleDelete(asset.id)}
                    className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-400"
                    title="Remove asset"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
