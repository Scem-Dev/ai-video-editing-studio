"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  Database,
  Edit3,
  Film,
  Image as ImageIcon,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Trash2,
  Video,
  X,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import { JobProgressBar } from "./JobProgressBar";

type BRollLibraryResponse = Awaited<ReturnType<typeof api.getBRollLibrary>>;
type BRollItem = BRollLibraryResponse["items"][number];
type CategoryFilter = "all" | "ai_image" | "ai_video" | "vault_broll" | "missing" | "unusable";

interface BRollLibraryManagerPanelProps {
  projectId: string;
  compactHeader?: boolean;
  onCountsChange?: (counts: { total: number; missing: number }) => void;
}

export function BRollLibraryManagerPanel({
  projectId,
  compactHeader = false,
  onCountsChange,
}: BRollLibraryManagerPanelProps) {
  const [data, setData] = useState<BRollLibraryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState<CategoryFilter>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedPaths, setSelectedPaths] = useState<Record<string, boolean>>({});
  const [deleting, setDeleting] = useState(false);
  const [indexJobId, setIndexJobId] = useState<string | null>(null);
  const [editingItem, setEditingItem] = useState<BRollItem | null>(null);
  const [editPrompt, setEditPrompt] = useState("");
  const [editSpoken, setEditSpoken] = useState("");
  const [editTags, setEditTags] = useState("");
  const [savingEdit, setSavingEdit] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadLibrary = useCallback(async () => {
    try {
      setLoading(true);
      const res = await api.getBRollLibrary(projectId);
      setData(res);
      onCountsChange?.({ total: res.counts.total, missing: res.counts.missing_metadata });
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load B-roll library");
    } finally {
      setLoading(false);
    }
  }, [projectId, onCountsChange]);

  useEffect(() => {
    loadLibrary();
  }, [loadLibrary]);

  const filteredItems = useMemo(() => {
    if (!data) return [];
    const q = searchQuery.trim().toLowerCase();
    return data.items.filter((it) => {
      if (filter === "missing" && it.has_metadata) return false;
      if (filter === "unusable" && !it.is_unusable_broll) return false;
      if (filter !== "all" && filter !== "missing" && filter !== "unusable" && it.category !== filter) return false;
      if (!q) return true;
      const hay = [
        it.filename,
        it.prompt,
        it.spoken_transcript,
        it.reference_entity || "",
        it.domain_category || "",
        it.unusable_reason || "",
        ...it.tags,
        ...it.concept_tags,
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [data, filter, searchQuery]);

  const unusablePaths = useMemo(
    () => (data ? data.items.filter((it) => it.is_unusable_broll).map((it) => it.file_path) : []),
    [data]
  );

  const selectedList = useMemo(
    () => Object.entries(selectedPaths).filter(([, v]) => v).map(([k]) => k),
    [selectedPaths]
  );

  function toggleSelect(filePath: string) {
    setSelectedPaths((prev) => ({ ...prev, [filePath]: !prev[filePath] }));
  }

  function toggleSelectAllVisible() {
    if (filteredItems.length === 0) return;
    const allSelected = filteredItems.every((it) => selectedPaths[it.file_path]);
    if (allSelected) {
      setSelectedPaths((prev) => {
        const next = { ...prev };
        for (const it of filteredItems) delete next[it.file_path];
        return next;
      });
    } else {
      setSelectedPaths((prev) => {
        const next = { ...prev };
        for (const it of filteredItems) next[it.file_path] = true;
        return next;
      });
    }
  }

  async function handleDeletePaths(paths: string[]) {
    if (paths.length === 0) return;
    const ok = window.confirm(
      `Permanently delete ${paths.length} B-roll file(s) AND all of their saved prompt/index metadata and derived caches?`
    );
    if (!ok) return;
    setDeleting(true);
    setNotice(null);
    setError(null);
    try {
      const res = await api.deleteBRollLibraryItems(projectId, paths);
      setSelectedPaths((prev) => {
        const next = { ...prev };
        for (const p of paths) delete next[p];
        return next;
      });
      setNotice(
        `Deleted ${res.deleted_count} file(s), removed ${res.cleaned_metadata_entries} metadata record(s), ` +
          `and cleared ${res.cleaned_cache_files} cached render(s).`
      );
      if (res.errors.length > 0) {
        setError(res.errors.join(" | "));
      }
      await loadLibrary();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    } finally {
      setDeleting(false);
    }
  }

  async function handleStartIndexExisting(forceRefresh = false) {
    setNotice(null);
    setError(null);
    try {
      const job = await api.indexExistingBRolls(projectId, forceRefresh);
      setIndexJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start B-roll indexing");
    }
  }

  function openEditor(item: BRollItem) {
    setEditingItem(item);
    setEditPrompt(item.prompt || "");
    setEditSpoken(item.spoken_transcript || "");
    setEditTags(item.tags.join(", "));
  }

  async function handleSaveEdit() {
    if (!editingItem) return;
    setSavingEdit(true);
    setError(null);
    try {
      const tagList = editTags
        .split(",")
        .map((t) => t.trim())
        .filter(Boolean);
      await api.updateBRollLibraryItem(projectId, {
        file_path: editingItem.file_path,
        prompt: editPrompt,
        spoken_transcript: editSpoken,
        tags: tagList,
      });
      setNotice(`Saved reusable metadata for ${editingItem.filename}.`);
      setEditingItem(null);
      await loadLibrary();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update metadata");
    } finally {
      setSavingEdit(false);
    }
  }

  const counts = data?.counts ?? {
    total: 0,
    ai_images: 0,
    ai_videos: 0,
    vault_brolls: 0,
    missing_metadata: 0,
    unusable: 0,
  };

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 space-y-4">
      {!compactHeader && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-base font-bold text-white">
              <Film className="h-4 w-4 text-cyan-400" />
              B-Roll, AI Images &amp; AI Videos Library Manager
            </h2>
            <p className="text-xs text-slate-400">
              Preview generated images, moving AI videos, and B-roll clips. Delete bad ones (with all metadata &amp;
              cache) or generate reusable AI data for existing B-rolls.
            </p>
          </div>
        </div>
      )}

      {/* Top Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {(
            [
              { id: "all", label: `All (${counts.total})` },
              { id: "ai_image", label: `AI Images (${counts.ai_images})` },
              { id: "ai_video", label: `AI Videos (${counts.ai_videos})` },
              { id: "vault_broll", label: `B-Roll Clips (${counts.vault_brolls})` },
              { id: "missing", label: `Needs Data (${counts.missing_metadata})` },
              { id: "unusable", label: `Unusable / Bad Framing (${counts.unusable})` },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setFilter(tab.id)}
              className={`rounded-full border px-3 py-1 font-semibold transition ${
                filter === tab.id
                  ? tab.id === "unusable"
                    ? "border-rose-400 bg-rose-500/25 text-rose-100"
                    : "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                  : tab.id === "unusable" && counts.unusable > 0
                    ? "border-rose-500/60 bg-rose-950/45 text-rose-200 hover:bg-rose-900/50"
                    : tab.id === "missing" && counts.missing_metadata > 0
                      ? "border-amber-500/50 bg-amber-950/35 text-amber-200 hover:bg-amber-900/40"
                      : "border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search prompt, speech, tags..."
              className="w-48 rounded-lg border border-slate-700 bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-white placeholder:text-slate-500 focus:border-cyan-500 focus:outline-none"
            />
          </div>

          <button
            type="button"
            disabled={Boolean(indexJobId)}
            onClick={() => handleStartIndexExisting(false)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-emerald-500 disabled:opacity-50"
            title="Inspect existing AI images, AI videos, and B-roll clips with AI Vision and save reusable prompts/speech cues/tags"
          >
            <Database className="h-3.5 w-3.5" />
            Create Data for Existing B-Rolls
          </button>

          <button
            type="button"
            disabled={Boolean(indexJobId)}
            onClick={() => handleStartIndexExisting(true)}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-semibold text-slate-300 hover:border-cyan-500/50 hover:text-white disabled:opacity-50"
            title="Re-analyze ALL existing B-rolls with AI Vision to refresh their reusable descriptions, domain locks, and unusable framing flags"
          >
            <Sparkles className="h-3.5 w-3.5 text-amber-400" />
            Re-Analyze All
          </button>

          {unusablePaths.length > 0 && (
            <button
              type="button"
              disabled={deleting}
              onClick={() => handleDeletePaths(unusablePaths)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-rose-500 disabled:opacity-50"
              title="Permanently delete every clip flagged as empty-stage, bad framing, blurry, or visiting card along with its metadata"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete All Unusable ({unusablePaths.length})
            </button>
          )}

          <button
            type="button"
            onClick={loadLibrary}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300 hover:text-white"
            title="Refresh library list"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      {/* Live Background Indexing Progress Bar */}
      {indexJobId && (
        <JobProgressBar
          jobId={indexJobId}
          startingTitle="Creating reusable AI metadata for existing B-rolls"
          onComplete={() => {
            setIndexJobId(null);
            setNotice("Reusable metadata created & saved for existing B-rolls!");
            void loadLibrary();
          }}
        />
      )}

      {/* Bulk Selection Bar */}
      {filteredItems.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={toggleSelectAllVisible}
              className="font-semibold text-cyan-300 hover:text-cyan-200"
            >
              {filteredItems.every((it) => selectedPaths[it.file_path]) ? "Unselect Visible" : "Select All Visible"}
            </button>
            <span className="text-slate-400">
              Showing <strong className="text-white">{filteredItems.length}</strong> of {counts.total} assets
            </span>
          </div>

          {selectedList.length > 0 && (
            <button
              type="button"
              disabled={deleting}
              onClick={() => handleDeletePaths(selectedList)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-bold text-white hover:bg-rose-500 disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete Selected ({selectedList.length}) + Data
            </button>
          )}
        </div>
      )}

      {notice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/35 px-3 py-2 text-xs text-emerald-200">
          {notice}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 px-3 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Asset Grid */}
      {loading && !data ? (
        <div className="py-10 text-center text-xs text-slate-400">Loading B-roll library...</div>
      ) : filteredItems.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 bg-slate-950/40 py-10 text-center text-xs text-slate-400">
          No B-roll images or videos found in this view. Drop existing clips into your B-Roll folder (or run Autopilot)
          and click <strong className="text-emerald-300">Create Data for Existing B-Rolls</strong> to index them.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {filteredItems.map((it) => {
            const isSel = Boolean(selectedPaths[it.file_path]);
            const srcUrl = mediaUrl(it.media_url) ?? undefined;
            const posterUrl = it.thumbnail_url ? (mediaUrl(it.thumbnail_url) ?? undefined) : undefined;
            return (
              <article
                key={it.item_id}
                className={`flex flex-col overflow-hidden rounded-xl border bg-slate-950/85 transition ${
                  isSel ? "border-rose-500 ring-1 ring-rose-500/50" : "border-slate-800 hover:border-slate-700"
                }`}
              >
                {/* Preview Box */}
                <div className="relative aspect-[9/12] max-h-60 w-full bg-black">
                  {it.category === "ai_image" ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={srcUrl}
                      alt={it.prompt || it.filename}
                      loading="lazy"
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <video
                      src={srcUrl}
                      poster={posterUrl}
                      controls
                      preload="metadata"
                      className="h-full w-full object-contain"
                    />
                  )}

                  {/* Top-left Select Checkbox */}
                  <label className="absolute left-2 top-2 inline-flex cursor-pointer items-center gap-1 rounded-md bg-black/75 px-2 py-1 text-[10px] font-semibold text-white backdrop-blur-sm">
                    <input
                      type="checkbox"
                      checked={isSel}
                      onChange={() => toggleSelect(it.file_path)}
                      className="h-3.5 w-3.5 accent-rose-500"
                    />
                    Select
                  </label>

                  {/* Top-right Category Pill */}
                  <span
                    className={`absolute right-2 top-2 inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold backdrop-blur-sm ${
                      it.category === "ai_image"
                        ? "bg-indigo-600/85 text-white"
                        : it.category === "ai_video"
                          ? "bg-fuchsia-600/85 text-white"
                          : "bg-cyan-700/85 text-white"
                    }`}
                  >
                    {it.category === "ai_image" ? (
                      <ImageIcon className="h-3 w-3" />
                    ) : (
                      <Video className="h-3 w-3" />
                    )}
                    {it.category === "ai_image"
                      ? "AI Image"
                      : it.category === "ai_video"
                        ? "AI Video"
                        : "B-Roll Clip"}
                  </span>
                </div>

                {/* Metadata Body */}
                <div className="flex flex-1 flex-col gap-2 p-3 text-[11px]">
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate font-semibold text-white" title={it.filename}>
                      {it.filename}
                    </span>
                    <span className="shrink-0 text-[10px] text-slate-400">
                      {it.file_size_mb}MB{it.duration_sec > 0 ? ` · ${it.duration_sec.toFixed(1)}s` : ""}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-1">
                    {it.is_unusable_broll && (
                      <span
                        className="inline-flex items-center gap-1 rounded-full bg-rose-950/85 px-2 py-0.5 text-[10px] font-bold text-rose-200 border border-rose-500/60"
                        title={it.unusable_reason || "Flagged unusable B-roll"}
                      >
                        UNUSABLE{it.unusable_reason ? `: ${it.unusable_reason.slice(0, 28)}` : ""}
                      </span>
                    )}
                    {it.domain_category && it.domain_category !== "lifestyle_general" && (
                      <span className="rounded-full bg-violet-950/70 px-2 py-0.5 text-[10px] font-semibold text-violet-200 border border-violet-500/35">
                        {it.domain_category.replaceAll("_", " ")}
                      </span>
                    )}
                    {it.has_metadata ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-950/70 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 border border-emerald-500/30">
                        <CheckCircle2 className="h-3 w-3" /> Reusable Data
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-950/70 px-2 py-0.5 text-[10px] font-semibold text-amber-300 border border-amber-500/40">
                        Needs Data
                      </span>
                    )}
                    {it.reuse_count > 0 && (
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[10px] text-cyan-300">
                        Reused ×{it.reuse_count}
                      </span>
                    )}
                    {it.aspect && (
                      <span className="rounded-full bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                        {it.aspect}
                      </span>
                    )}
                    {it.reference_entity && (
                      <span className="rounded-full bg-indigo-950 px-1.5 py-0.5 text-[10px] text-indigo-300">
                        Ref: {it.reference_entity}
                      </span>
                    )}
                  </div>

                  <p className="line-clamp-2 text-slate-300" title={it.prompt || "No visual prompt saved yet"}>
                    {it.prompt ? it.prompt : <span className="italic text-slate-500">No description/prompt yet</span>}
                  </p>

                  {it.spoken_transcript && (
                    <p
                      className="line-clamp-2 rounded-lg bg-slate-900 px-2 py-1 text-[10px] text-cyan-200/90"
                      title={it.spoken_transcript}
                    >
                      <span className="font-semibold text-cyan-400">Reuse cues:</span> {it.spoken_transcript}
                    </p>
                  )}

                  {it.tags.length > 0 && (
                    <div className="flex flex-wrap gap-1">
                      {it.tags.slice(0, 5).map((tag) => (
                        <span key={tag} className="rounded bg-slate-800/80 px-1.5 py-0.5 text-[9px] text-slate-300">
                          #{tag}
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="mt-auto flex items-center justify-between gap-2 border-t border-slate-800 pt-2">
                    <button
                      type="button"
                      onClick={() => openEditor(it)}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-semibold text-slate-200 hover:border-cyan-500/50 hover:text-white"
                    >
                      <Edit3 className="h-3 w-3" />
                      Edit Data
                    </button>

                    <button
                      type="button"
                      disabled={deleting}
                      onClick={() => handleDeletePaths([it.file_path])}
                      className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-950/40 px-2.5 py-1 text-[11px] font-semibold text-rose-200 hover:bg-rose-600 hover:text-white disabled:opacity-50"
                    >
                      <Trash2 className="h-3 w-3" />
                      Delete + Data
                    </button>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Inline Metadata Editor Modal */}
      {editingItem && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-2xl border border-slate-700 bg-slate-950 p-5 shadow-2xl space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-white">Edit Reusable B-Roll Data</h3>
              <button
                type="button"
                onClick={() => setEditingItem(null)}
                className="rounded-lg border border-slate-800 p-1 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="text-[11px] text-slate-400 truncate">{editingItem.filename}</div>

            <div className="space-y-3 text-xs">
              <label className="block space-y-1">
                <span className="font-semibold text-slate-200">Visual Description / Prompt</span>
                <textarea
                  rows={3}
                  value={editPrompt}
                  onChange={(e) => setEditPrompt(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs text-white focus:border-cyan-500 focus:outline-none"
                  placeholder="Describe what this B-roll shows so AI can match & reuse it..."
                />
              </label>

              <label className="block space-y-1">
                <span className="font-semibold text-slate-200">Spoken Reuse Cues (when should AI pick this?)</span>
                <textarea
                  rows={2}
                  value={editSpoken}
                  onChange={(e) => setEditSpoken(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2 text-xs text-white focus:border-cyan-500 focus:outline-none"
                  placeholder="e.g., Skandaa electric scooter showroom, EV two-wheeler sales and manufacturing"
                />
              </label>

              <label className="block space-y-1">
                <span className="font-semibold text-slate-200">Tags (comma-separated)</span>
                <input
                  type="text"
                  value={editTags}
                  onChange={(e) => setEditTags(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-2 text-xs text-white focus:border-cyan-500 focus:outline-none"
                  placeholder="skandaa, scooter, showroom, ev, electric"
                />
              </label>
            </div>

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setEditingItem(null)}
                className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-semibold text-slate-300 hover:text-white"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={savingEdit}
                onClick={handleSaveEdit}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-4 py-1.5 text-xs font-bold text-white hover:bg-cyan-500 disabled:opacity-50"
              >
                <Save className="h-3.5 w-3.5" />
                {savingEdit ? "Saving..." : "Save Metadata"}
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
