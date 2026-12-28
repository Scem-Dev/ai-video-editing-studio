"use client";

import { useCallback, useEffect, useState } from "react";
import { Sparkles, Search, Ban, RefreshCw, Film } from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type { EffectGalleryItem } from "@/lib/schemas";

interface SkillsAnimatedGalleryPanelProps {
  brandId?: string | null;
  compactHeader?: boolean;
}

export function SkillsAnimatedGalleryPanel({
  brandId,
  compactHeader = false,
}: SkillsAnimatedGalleryPanelProps) {
  const [items, setItems] = useState<EffectGalleryItem[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [filter, setFilter] = useState<string>("all");
  const [search, setSearch] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(true);
  const [generating, setGenerating] = useState<boolean>(false);
  const [cacheBust, setCacheBust] = useState<number>(1);
  const [notice, setNotice] = useState<string | null>(null);

  const loadGallery = useCallback(async () => {
    setLoading(true);
    try {
      const res = await api.getEffectsGallery(brandId);
      setItems(res.items);
      setCategories(res.categories);
    } catch {
      setItems([]);
    } finally {
      setLoading(false);
    }
  }, [brandId]);

  useEffect(() => {
    loadGallery();
  }, [loadGallery]);

  async function handleGenerateAllGifs() {
    setGenerating(true);
    setNotice(null);
    try {
      const res = await api.generateAllEffectPreviews(false);
      setCacheBust((v) => v + 1);
      setNotice(`Verified ${res.generated} animated skill preview GIFs on disk (${res.failed} failed, ₹0 local).`);
      await loadGallery();
    } finally {
      setGenerating(false);
    }
  }

  async function handleToggleBlacklist(item: EffectGalleryItem) {
    await api.toggleEffectBlacklist(item.id, !item.is_blacklisted, brandId);
    await loadGallery();
  }

  const agencyCount = items.filter((i) => i.id.startsWith("ag_")).length;
  const eclipseCount = items.filter((i) => i.id.startsWith("ec_")).length;
  const lightboxCount = items.filter((i) => i.id.startsWith("lb_")).length;
  const vlogCount = items.filter((i) => i.id.startsWith("vl_")).length;
  const amethystCount = items.filter((i) => i.id.startsWith("am_")).length;
  const gymCount = items.filter((i) => i.id.startsWith("gy_")).length;
  const ghostCount = items.filter((i) => i.id.startsWith("ge_")).length;
  const learnedCount = items.filter((i) => i.is_learned_skill).length;

  const filtered = items.filter((it) => {
    if (filter === "agency_pro" && !it.id.startsWith("ag_")) return false;
    else if (filter === "eclipse" && !it.id.startsWith("ec_")) return false;
    else if (filter === "lightbox" && !it.id.startsWith("lb_")) return false;
    else if (filter === "vlog_edits" && !it.id.startsWith("vl_")) return false;
    else if (filter === "amethyst" && !it.id.startsWith("am_")) return false;
    else if (filter === "gym_edits" && !it.id.startsWith("gy_")) return false;
    else if (filter === "ghost_editor" && !it.id.startsWith("ge_")) return false;
    else if (filter === "learned" && !it.is_learned_skill) return false;
    else if (
      filter !== "all" &&
      filter !== "agency_pro" &&
      filter !== "eclipse" &&
      filter !== "lightbox" &&
      filter !== "vlog_edits" &&
      filter !== "amethyst" &&
      filter !== "gym_edits" &&
      filter !== "ghost_editor" &&
      filter !== "learned" &&
      it.category !== filter
    )
      return false;

    if (search.trim()) {
      const q = search.toLowerCase();
      if (
        !it.name.toLowerCase().includes(q) &&
        !it.id.toLowerCase().includes(q) &&
        !it.description.toLowerCase().includes(q)
      ) {
        return false;
      }
    }
    return true;
  });

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
      {!compactHeader && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-white flex items-center gap-2">
              <Film className="h-4 w-4 text-indigo-400" />
              Animated Skills &amp; Motion Graphics GIF Library ({items.length} Skills)
            </h2>
            <p className="text-xs text-slate-400">
              Every built-in plugin, Agency Pro, Eclipse (13), Lightbox (7), Vlog Edits (6), Amethyst Glass (8),
              Gym Edits (7), Ghost-Editor (19), and Learned Skill auto-generates a live looping animated GIF preview.
            </p>
          </div>
          <button
            type="button"
            disabled={generating}
            onClick={handleGenerateAllGifs}
            className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-950/40 px-3 py-1.5 text-xs font-semibold text-indigo-200 hover:bg-indigo-600 hover:text-white disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${generating ? "animate-spin" : ""}`} />
            {generating ? "Generating GIFs..." : "Verify / Generate All GIFs (₹0)"}
          </button>
        </div>
      )}

      {notice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-3.5 py-2 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      {/* Search + Category Pills */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => setFilter("all")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "all" ? "bg-indigo-600 text-white" : "bg-slate-950 text-slate-400 hover:text-white"
            }`}
          >
            All ({items.length})
          </button>
          <button
            type="button"
            onClick={() => setFilter("agency_pro")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "agency_pro"
                ? "bg-gradient-to-r from-red-600 to-amber-500 text-white"
                : "bg-amber-950/50 text-amber-200 border border-amber-500/40 hover:bg-amber-600/40"
            }`}
          >
            Agency Pro ({agencyCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("eclipse")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "eclipse"
                ? "bg-red-600 text-white"
                : "bg-red-950/50 text-red-200 border border-red-500/40 hover:bg-red-600/40"
            }`}
          >
            Eclipse ({eclipseCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("lightbox")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "lightbox"
                ? "bg-rose-500 text-white"
                : "bg-rose-950/50 text-rose-200 border border-rose-400/40 hover:bg-rose-600/40"
            }`}
          >
            Lightbox ({lightboxCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("vlog_edits")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "vlog_edits"
                ? "bg-gradient-to-r from-violet-600 to-amber-500 text-white"
                : "bg-yellow-950/50 text-yellow-200 border border-yellow-500/40 hover:bg-yellow-600/40"
            }`}
          >
            Vlog Edits ({vlogCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("amethyst")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "amethyst"
                ? "bg-gradient-to-r from-purple-600 to-fuchsia-500 text-white"
                : "bg-purple-950/50 text-purple-200 border border-purple-400/40 hover:bg-purple-600/40"
            }`}
          >
            Amethyst ({amethystCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("gym_edits")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "gym_edits"
                ? "bg-gradient-to-r from-teal-600 to-red-600 text-white"
                : "bg-teal-950/50 text-teal-200 border border-teal-500/40 hover:bg-teal-600/40"
            }`}
          >
            Gym Edits ({gymCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("ghost_editor")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "ghost_editor"
                ? "bg-amber-500 text-slate-950"
                : "bg-amber-950/40 text-amber-200 border border-amber-500/30 hover:bg-amber-500/30"
            }`}
          >
            Ghost-Editor ({ghostCount})
          </button>
          <button
            type="button"
            onClick={() => setFilter("learned")}
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              filter === "learned"
                ? "bg-purple-600 text-white"
                : "bg-purple-950/40 text-purple-200 border border-purple-500/30 hover:bg-purple-600/30"
            }`}
          >
            Learned Skills ({learnedCount})
          </button>
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setFilter(cat)}
              className={`rounded-full px-2.5 py-1 text-[11px] font-medium capitalize ${
                filter === cat ? "bg-indigo-600 text-white" : "bg-slate-950 text-slate-400 hover:text-white"
              }`}
            >
              {cat.replace(/_/g, " ")}
            </button>
          ))}
        </div>

        <div className="relative min-w-[220px]">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search skills (e.g. Ghost, HUD, Swiss)..."
            className="w-full rounded-xl border border-slate-700 bg-slate-950 pl-8 pr-3 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
        </div>
      </div>

      {/* Animated GIF Grid */}
      {loading ? (
        <div className="flex items-center justify-center gap-2 py-12 text-xs text-slate-400">
          <RefreshCw className="h-4 w-4 animate-spin" /> Loading animated skill GIFs...
        </div>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
          {filtered.map((item) => {
            const gifUrl = mediaUrl(`${item.preview_gif_url}?cb=${cacheBust}`);
            return (
              <div
                key={item.id}
                className={`flex flex-col overflow-hidden rounded-xl border transition ${
                  item.is_blacklisted
                    ? "border-rose-500/40 bg-slate-950/60 opacity-60"
                    : "border-slate-800 bg-slate-950/80 hover:border-indigo-500/60"
                }`}
              >
                <div className="relative aspect-video w-full bg-slate-900">
                  {gifUrl && (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={gifUrl} alt={item.name} loading="lazy" className="h-full w-full object-cover" />
                  )}
                  <div className="absolute left-1.5 top-1.5 flex flex-wrap gap-1">
                    {item.id.startsWith("ag_") && (
                      <span className="rounded bg-gradient-to-r from-red-600 to-amber-500 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        AGENCY PRO
                      </span>
                    )}
                    {item.id.startsWith("ec_") && (
                      <span className="rounded bg-red-600 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        ECLIPSE
                      </span>
                    )}
                    {item.id.startsWith("lb_") && (
                      <span className="rounded bg-rose-500 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        LIGHTBOX
                      </span>
                    )}
                    {item.id.startsWith("vl_") && (
                      <span className="rounded bg-gradient-to-r from-violet-600 to-amber-500 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        VLOG EDITS
                      </span>
                    )}
                    {item.id.startsWith("am_") && (
                      <span className="rounded bg-gradient-to-r from-purple-600 to-fuchsia-500 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        AMETHYST
                      </span>
                    )}
                    {item.id.startsWith("gy_") && (
                      <span className="rounded bg-gradient-to-r from-teal-600 to-red-600 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        GYM EDITS
                      </span>
                    )}
                    {item.id.startsWith("ge_") && (
                      <span className="rounded bg-amber-500 px-1.5 py-0.5 text-[9px] font-bold text-slate-950">
                        GHOST STYLE
                      </span>
                    )}
                    {item.is_learned_skill && (
                      <span className="rounded bg-purple-600 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        LEARNED
                      </span>
                    )}
                    {item.is_cooling_down && (
                      <span className="rounded bg-sky-600/90 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        Used {item.usage_in_last_15}x/15
                      </span>
                    )}
                    {item.is_blacklisted && (
                      <span className="rounded bg-rose-600 px-1.5 py-0.5 text-[9px] font-bold text-white">
                        BLACKLISTED
                      </span>
                    )}
                  </div>
                </div>

                <div className="flex flex-1 flex-col justify-between p-2.5 space-y-2">
                  <div>
                    <div className="flex items-center justify-between gap-1">
                      <p className="truncate text-xs font-semibold text-white">{item.name}</p>
                      <button
                        type="button"
                        onClick={() => handleToggleBlacklist(item)}
                        title={item.is_blacklisted ? "Unblock skill" : "Blacklist (Never auto-pick)"}
                        className={`rounded-lg border p-1 transition ${
                          item.is_blacklisted
                            ? "border-rose-500/60 bg-rose-950/60 text-rose-300"
                            : "border-slate-800 bg-slate-900 text-slate-400 hover:text-rose-300"
                        }`}
                      >
                        <Ban className="h-3 w-3" />
                      </button>
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[10px] text-slate-400">
                      {item.description || item.id}
                    </p>
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono text-slate-500">
                    <span className="truncate">{item.id}</span>
                    <span className="inline-flex items-center gap-0.5 text-indigo-300">
                      <Sparkles className="h-2.5 w-2.5" /> {item.category}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
