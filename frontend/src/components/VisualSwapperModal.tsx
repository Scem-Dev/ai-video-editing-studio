"use client";

import { useCallback, useEffect, useState } from "react";
import {
  X,
  Search,
  Sparkles,
  Ban,
  Trash2,
  Film,
  Laugh,
  Volume2,
  VolumeX,
  PauseCircle,
  CheckCircle2,
  RefreshCw,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type {
  CompositionEvent,
  EffectGalleryItem,
  FoldersCatalogResponse,
  Project,
  VaultClipItem,
} from "@/lib/schemas";

interface VisualSwapperModalProps {
  project: Project;
  event: CompositionEvent;
  compositionVersion?: number;
  onClose: () => void;
  onSwapped: () => Promise<void>;
}

type InsertMode = "cutaway_insert_pause_aroll" | "overlay_ducked_sfx" | "overlay_muted";

const INSERT_MODE_OPTIONS: { id: InsertMode; label: string; desc: string }[] = [
  {
    id: "cutaway_insert_pause_aroll",
    label: "Pause A-Roll & Play Comedy/Clip Dialogue (100% Audio)",
    desc: "Pauses the speaker cleanly, plays the meme/clip at full volume, then resumes A-roll and shifts downstream captions.",
  },
  {
    id: "overlay_ducked_sfx",
    label: "Overlay B-Roll + Built-In Sound (Ducked Under Voice)",
    desc: "Speaker keeps talking while B-roll plays visually with its built-in audio ducked softly beneath the speaker.",
  },
  {
    id: "overlay_muted",
    label: "Overlay Visual Only (Muted B-Roll)",
    desc: "Classic silent visual B-roll overlay over the speaker.",
  },
];

export function VisualSwapperModal({
  project,
  event,
  compositionVersion,
  onClose,
  onSwapped,
}: VisualSwapperModalProps) {
  const isBrollTrack = event.track === "b_roll" || event.effect_id.includes("b_roll") || event.effect_id.includes("cutaway");
  const [tab, setTab] = useState<"graphics" | "broll">(isBrollTrack ? "broll" : "graphics");

  // Graphics Gallery state
  const [gallery, setGallery] = useState<EffectGalleryItem[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("all");
  const [blacklistOld, setBlacklistOld] = useState(false);

  // B-Roll / Comedy Memes Vault state
  const [catalog, setCatalog] = useState<FoldersCatalogResponse | null>(null);
  const [vaultFilter, setVaultFilter] = useState<"all" | "broll" | "comedy_memes" | "working">("all");
  const [selectedClip, setSelectedClip] = useState<VaultClipItem | null>(null);
  const [insertMode, setInsertMode] = useState<InsertMode>(
    ((event.parameters?.insert_mode as string) || "overlay_muted") as InsertMode
  );
  const [volumeDb, setVolumeDb] = useState<number>(
    typeof event.parameters?.broll_volume_db === "number" ? event.parameters.broll_volume_db : -14
  );

  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [gal, cat] = await Promise.all([
        api.getEffectsGallery(project.brand_profile_id),
        api.getFoldersCatalog(project.id).catch(() => null),
      ]);
      setGallery(gal.items);
      setCategories(gal.categories);
      setCatalog(cat);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load visual swapper gallery");
    } finally {
      setLoading(false);
    }
  }, [project.id, project.brand_profile_id]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  async function handleSwapGraphic(newEffectId: string) {
    setSubmitting(true);
    setError(null);
    try {
      await api.swapCompositionEventZeroApi(project.id, {
        event_id: event.event_id,
        composition_version: compositionVersion,
        new_effect_id: newEffectId,
        blacklist_old_effect: blacklistOld,
      });
      await onSwapped();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to swap graphic");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleToggleBlacklist(item: EffectGalleryItem) {
    try {
      await api.toggleEffectBlacklist(item.id, !item.is_blacklisted, project.brand_profile_id);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update blacklist");
    }
  }

  async function handleSwapBrollClip() {
    if (!selectedClip) return;
    setSubmitting(true);
    setError(null);
    try {
      await api.swapCompositionEventZeroApi(project.id, {
        event_id: event.event_id,
        composition_version: compositionVersion,
        media_path: selectedClip.file_path,
        insert_mode: insertMode,
        broll_volume_db: insertMode === "cutaway_insert_pause_aroll" ? 0 : volumeDb,
        source_start_sec: 0,
      });
      await onSwapped();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to swap B-roll / Comedy clip");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleDeleteEvent() {
    setSubmitting(true);
    setError(null);
    try {
      await api.swapCompositionEventZeroApi(project.id, {
        event_id: event.event_id,
        composition_version: compositionVersion,
        delete_event: true,
        blacklist_old_effect: blacklistOld,
      });
      await onSwapped();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove event");
    } finally {
      setSubmitting(false);
    }
  }

  const filteredGraphics = gallery.filter((g) => {
    if (category !== "all" && g.category !== category) return false;
    if (search.trim()) {
      const q = search.toLowerCase();
      if (
        !g.name.toLowerCase().includes(q) &&
        !g.id.toLowerCase().includes(q) &&
        !g.description.toLowerCase().includes(q)
      ) {
        return false;
      }
    }
    return true;
  });

  const allVaultClips: VaultClipItem[] = [
    ...(catalog?.comedy_memes?.clips || []),
    ...(catalog?.broll?.clips || []),
    ...(catalog?.working?.clips || []),
  ].filter((c) => {
    if (vaultFilter !== "all" && c.folder_category !== vaultFilter) return false;
    if (search.trim()) {
      const q = search.toLowerCase();
      const hay = `${c.filename} ${c.visual_summary} ${c.dialogue_text} ${c.english_meaning} ${c.tags.join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
      <div className="flex max-h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-950 shadow-2xl">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-3.5">
          <div>
            <div className="flex items-center gap-2">
              <span className="rounded-full bg-emerald-500/20 border border-emerald-500/40 px-2.5 py-0.5 text-[10px] font-bold text-emerald-300">
                ₹0 ZERO API CREDITS
              </span>
              <h2 className="text-base font-bold text-white">Visual Graphic, B-Roll &amp; Comedy Meme Swapper</h2>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Editing <code className="font-mono text-indigo-300">{event.effect_id}</code> · Track:{" "}
              <span className="text-slate-200">{event.track}</span> ·{" "}
              {event.start_sec.toFixed(1)}s – {event.end_sec.toFixed(1)}s
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={submitting}
              onClick={handleDeleteEvent}
              className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-600 hover:text-white"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Remove Event
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-xl border border-slate-800 bg-slate-900 p-2 text-slate-400 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Mode Tabs & Search */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/50 px-5 py-2.5">
          <div className="inline-flex rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setTab("graphics")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                tab === "graphics" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5" />
              Motion Graphics GIF Gallery ({gallery.length})
            </button>
            <button
              type="button"
              onClick={() => setTab("broll")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-medium transition ${
                tab === "broll" ? "bg-emerald-600 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              <Film className="h-3.5 w-3.5" />
              B-Roll &amp; Comedy Memes ({allVaultClips.length})
            </button>
          </div>

          <div className="flex flex-1 min-w-[220px] max-w-md items-center gap-2">
            <div className="relative flex-1">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder={tab === "graphics" ? "Search 98+ animated GIF effects..." : "Search B-rolls or comedy memes..."}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 pl-8 pr-3 py-1.5 text-xs text-white placeholder:text-slate-500"
              />
            </div>
          </div>
        </div>

        {error && (
          <div className="mx-5 mt-3 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3.5 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-5">
          {loading ? (
            <div className="flex items-center justify-center gap-2 py-12 text-xs text-slate-400">
              <RefreshCw className="h-4 w-4 animate-spin" /> Loading animated preview GIFs &amp; folder vault...
            </div>
          ) : tab === "graphics" ? (
            <div className="space-y-4">
              {/* Category Pills + Blacklist Old Checkbox */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => setCategory("all")}
                    className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
                      category === "all" ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-400 hover:text-white"
                    }`}
                  >
                    All ({gallery.length})
                  </button>
                  {categories.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      onClick={() => setCategory(cat)}
                      className={`rounded-full px-2.5 py-1 text-[11px] font-medium capitalize ${
                        category === cat ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-400 hover:text-white"
                      }`}
                    >
                      {cat.replace(/_/g, " ")}
                    </button>
                  ))}
                </div>

                <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-rose-500/30 bg-rose-950/20 px-3 py-1.5 text-xs text-rose-200">
                  <input
                    type="checkbox"
                    checked={blacklistOld}
                    onChange={(e) => setBlacklistOld(e.target.checked)}
                    className="h-3.5 w-3.5 accent-rose-500"
                  />
                  Never auto-pick <code className="font-mono">{event.effect_id}</code> again
                </label>
              </div>

              {/* Looping Sample GIF Grid */}
              <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
                {filteredGraphics.map((item) => {
                  const isCurrent = item.id === event.effect_id;
                  const gifSrc = mediaUrl(item.preview_gif_url);
                  return (
                    <div
                      key={item.id}
                      className={`flex flex-col justify-between overflow-hidden rounded-xl border transition ${
                        isCurrent
                          ? "border-emerald-500 bg-emerald-950/20"
                          : item.is_blacklisted
                            ? "border-rose-500/30 bg-slate-950/60 opacity-60"
                            : "border-slate-800 bg-slate-900/60 hover:border-indigo-500/60"
                      }`}
                    >
                      <div className="relative aspect-video w-full bg-slate-950">
                        {gifSrc && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img
                            src={gifSrc}
                            alt={item.name}
                            loading="lazy"
                            className="h-full w-full object-cover"
                          />
                        )}
                        <div className="absolute left-1.5 top-1.5 flex flex-wrap gap-1">
                          {item.is_learned_skill && (
                            <span className="rounded bg-purple-600/90 px-1.5 py-0.5 text-[9px] font-bold text-white">
                              LEARNED SKILL
                            </span>
                          )}
                          {item.is_cooling_down && (
                            <span className="rounded bg-amber-600/90 px-1.5 py-0.5 text-[9px] font-bold text-white">
                              Used {item.usage_in_last_15}x / 15
                            </span>
                          )}
                          {item.is_blacklisted && (
                            <span className="rounded bg-rose-600/90 px-1.5 py-0.5 text-[9px] font-bold text-white">
                              BLACKLISTED
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="flex flex-1 flex-col justify-between p-2.5 space-y-2">
                        <div>
                          <p className="truncate text-xs font-semibold text-white">{item.name}</p>
                          <p className="line-clamp-2 text-[10px] text-slate-400">{item.description || item.id}</p>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={submitting || isCurrent}
                            onClick={() => handleSwapGraphic(item.id)}
                            className={`flex-1 rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition ${
                              isCurrent
                                ? "bg-emerald-700/40 text-emerald-200 cursor-default"
                                : "bg-indigo-600 text-white hover:bg-indigo-500"
                            }`}
                          >
                            {isCurrent ? "Current Active" : "Swap Graphic (₹0)"}
                          </button>
                          <button
                            type="button"
                            onClick={() => handleToggleBlacklist(item)}
                            title={item.is_blacklisted ? "Remove from blacklist" : "Blacklist (Never auto-pick)"}
                            className={`rounded-lg border p-1.5 transition ${
                              item.is_blacklisted
                                ? "border-rose-500/60 bg-rose-950/60 text-rose-300"
                                : "border-slate-700 bg-slate-900 text-slate-400 hover:text-rose-300"
                            }`}
                          >
                            <Ban className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Vault Category Filter */}
              <div className="flex flex-wrap gap-2 text-xs">
                {[
                  { id: "all", label: "All Vault Folders" },
                  { id: "comedy_memes", label: "Comedy Memes" },
                  { id: "broll", label: "Shared B-Roll Folder" },
                  { id: "working", label: "Working Footage" },
                ].map((f) => (
                  <button
                    key={f.id}
                    type="button"
                    onClick={() => setVaultFilter(f.id as typeof vaultFilter)}
                    className={`rounded-full px-3 py-1 font-medium ${
                      vaultFilter === f.id
                        ? "bg-emerald-600 text-white"
                        : "bg-slate-900 text-slate-400 hover:text-white"
                    }`}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              {allVaultClips.length === 0 ? (
                <div className="rounded-xl border border-dashed border-slate-800 p-8 text-center text-xs text-slate-400">
                  No indexed clips found. Link your Shared B-Roll or Comedy Memes Folder in Workspace 1 and click{" "}
                  <strong className="text-white">Scan New Clips</strong>.
                </div>
              ) : (
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {allVaultClips.map((clip) => {
                    const isSelected = selectedClip?.clip_id === clip.clip_id;
                    const thumb = mediaUrl(clip.thumbnail_url);
                    return (
                      <button
                        key={`${clip.folder_category}_${clip.clip_id}`}
                        type="button"
                        onClick={() => {
                          setSelectedClip(clip);
                          const rec = (clip.recommended_insert_mode || "overlay_muted") as InsertMode;
                          setInsertMode(rec);
                          setVolumeDb(clip.default_volume_db ?? -14);
                        }}
                        className={`flex flex-col overflow-hidden rounded-xl border text-left transition ${
                          isSelected
                            ? "border-emerald-400 bg-emerald-950/30 ring-1 ring-emerald-400/50"
                            : "border-slate-800 bg-slate-900/60 hover:border-slate-600"
                        }`}
                      >
                        <div className="relative aspect-video w-full bg-slate-950">
                          {thumb ? (
                            // eslint-disable-next-line @next/next/no-img-element
                            <img src={thumb} alt={clip.filename} className="h-full w-full object-cover" />
                          ) : (
                            <div className="flex h-full items-center justify-center text-slate-600">
                              <Film className="h-7 w-7" />
                            </div>
                          )}
                          <span
                            className={`absolute left-1.5 top-1.5 rounded px-1.5 py-0.5 text-[10px] font-bold ${
                              clip.folder_category === "comedy_memes"
                                ? "bg-amber-500 text-slate-950"
                                : "bg-sky-600 text-white"
                            }`}
                          >
                            {clip.folder_category === "comedy_memes" ? "COMEDY MEME" : clip.folder_category.toUpperCase()}
                          </span>
                          <span className="absolute bottom-1.5 right-1.5 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-white">
                            {clip.duration_sec.toFixed(1)}s
                          </span>
                        </div>
                        <div className="p-2.5 space-y-1">
                          <p className="truncate text-xs font-semibold text-white">{clip.filename}</p>
                          <p className="line-clamp-2 text-[11px] text-slate-400">
                            {clip.visual_summary || clip.english_meaning || clip.dialogue_text || "Indexed clip"}
                          </p>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}

              {/* 3-Mode B-Roll & Comedy Meme Audio/Pause Selector */}
              {selectedClip && (
                <div className="rounded-2xl border border-emerald-500/40 bg-emerald-950/20 p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-xs font-semibold text-white">
                      <Laugh className="h-4 w-4 text-amber-400" />
                      Selected: <span className="text-emerald-300">{selectedClip.filename}</span>
                    </div>
                    <button
                      type="button"
                      disabled={submitting}
                      onClick={handleSwapBrollClip}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-bold text-white hover:bg-emerald-500 disabled:opacity-50"
                    >
                      <CheckCircle2 className="h-4 w-4" />
                      {submitting ? "Applying..." : "Apply B-Roll / Meme Swap (₹0)"}
                    </button>
                  </div>

                  <div className="grid gap-2 md:grid-cols-3">
                    {INSERT_MODE_OPTIONS.map((m) => {
                      const active = insertMode === m.id;
                      const Icon =
                        m.id === "cutaway_insert_pause_aroll"
                          ? PauseCircle
                          : m.id === "overlay_ducked_sfx"
                            ? Volume2
                            : VolumeX;
                      return (
                        <button
                          key={m.id}
                          type="button"
                          onClick={() => setInsertMode(m.id)}
                          className={`rounded-xl border p-2.5 text-left transition ${
                            active
                              ? "border-emerald-400 bg-emerald-900/40 text-white"
                              : "border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600"
                          }`}
                        >
                          <div className="flex items-center gap-1.5 text-xs font-semibold">
                            <Icon className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                            <span>{m.label}</span>
                          </div>
                          <p className="mt-1 text-[10px] text-slate-400">{m.desc}</p>
                        </button>
                      );
                    })}
                  </div>

                  {insertMode === "overlay_ducked_sfx" && (
                    <div className="flex items-center gap-3 text-xs text-slate-200">
                      <span>Built-in B-Roll Volume (under A-roll voice):</span>
                      <input
                        type="range"
                        min={-28}
                        max={-4}
                        step={1}
                        value={volumeDb}
                        onChange={(e) => setVolumeDb(Number(e.target.value))}
                        className="w-44 accent-emerald-500"
                      />
                      <span className="font-mono font-semibold text-emerald-300">{volumeDb} dB</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
