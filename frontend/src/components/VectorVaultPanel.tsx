"use client";

import { useCallback, useEffect, useState } from "react";
import { Loader2, Plus, Sparkles, Trash2 } from "lucide-react";
import { api } from "@/lib/api";

type VectorCatalogPayload = Awaited<ReturnType<typeof api.getVectorVault>>;

const PREVIEW_PALETTES = [
  { id: "amber_sky", label: "Amber + Sky", primary: "#F59E0B", secondary: "#0EA5E9", accent: "#EC4899" },
  { id: "emerald_gold", label: "Emerald + Gold", primary: "#10B981", secondary: "#6366F1", accent: "#F59E0B" },
  { id: "coral_violet", label: "Coral + Violet", primary: "#FB7185", secondary: "#8B5CF6", accent: "#FACC15" },
  { id: "cyan_crimson", label: "Cyan + Crimson", primary: "#06B6D4", secondary: "#1E293B", accent: "#E11D48" },
];

export function VectorVaultPanel() {
  const [data, setData] = useState<VectorCatalogPayload | null>(null);
  const [category, setCategory] = useState("all");
  const [finish, setFinish] = useState("sticker_diecut");
  const [paletteIdx, setPaletteIdx] = useState(0);
  const [conceptPrompt, setConceptPrompt] = useState("");
  const [categoryHint, setCategoryHint] = useState("idea_insight");
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const res = await api.getVectorVault(category);
      setData(res);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load Vector Vault");
    }
  }, [category]);

  useEffect(() => {
    void load();
  }, [load]);

  const activePal = PREVIEW_PALETTES[paletteIdx] || PREVIEW_PALETTES[0];

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!conceptPrompt.trim() || generating) return;
    setGenerating(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.generateAiVector(conceptPrompt.trim(), categoryHint);
      setConceptPrompt("");
      setNotice(`Saved new reusable AI vector "${res.vector.name}" (${res.vector.id}) to Vector Vault!`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "AI vector creation failed");
    } finally {
      setGenerating(false);
    }
  };

  const handleDelete = async (id: string, name: string) => {
    if (!confirm(`Delete saved vector "${name}" from the Shared Vector Vault?`)) return;
    try {
      await api.deleteVaultVector(id);
      setNotice(`Removed "${name}" from Vector Vault.`);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Delete failed");
    }
  };

  return (
    <div className="space-y-4">
      {/* Generate Brand-New Reusable AI Vector */}
      <form
        onSubmit={handleGenerate}
        className="rounded-2xl border border-indigo-500/30 bg-indigo-950/20 p-4 space-y-3"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Sparkles className="h-4 w-4 text-amber-400" />
            Create Reusable AI Vector Icon (Palette-Adaptive SVG · ~₹0.01 · Saved Forever)
          </div>
          <span className="text-[11px] text-slate-400">
            Automatically recolors to all 40 palettes, animates &amp; extrudes into 3D across future videos
          </span>
        </div>
        <div className="grid gap-2.5 sm:grid-cols-12">
          <input
            type="text"
            value={conceptPrompt}
            onChange={(e) => setConceptPrompt(e.target.value)}
            placeholder="Describe object/symbol (e.g., EV charging plug, wedding garland, coffee cup, parrot, solar panel)..."
            className="sm:col-span-7 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs text-white placeholder:text-slate-500"
          />
          <select
            value={categoryHint}
            onChange={(e) => setCategoryHint(e.target.value)}
            className="sm:col-span-3 rounded-xl border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-slate-200"
          >
            <option value="idea_insight">Idea &amp; Insight</option>
            <option value="celebration">Celebration &amp; Party</option>
            <option value="communication">Communication &amp; Call</option>
            <option value="money_growth">Business &amp; Growth</option>
            <option value="mobility_auto">Auto &amp; EV Mobility</option>
            <option value="tech_ai">Tech &amp; AI</option>
            <option value="travel_lifestyle">Travel &amp; Lifestyle</option>
            <option value="trust_authority">Trust &amp; Authority</option>
          </select>
          <button
            type="submit"
            disabled={generating || !conceptPrompt.trim()}
            className="sm:col-span-2 inline-flex items-center justify-center gap-1.5 rounded-xl bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {generating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Plus className="h-3.5 w-3.5" />}
            {generating ? "Creating..." : "Create Vector"}
          </button>
        </div>
      </form>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-4 py-2.5 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      {/* Filter + Live Palette / Finish Preview Controls */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-900/60 px-3.5 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => setCategory("all")}
            className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
              category === "all"
                ? "bg-indigo-600 text-white"
                : "border border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500"
            }`}
          >
            All ({data?.total ?? 0})
          </button>
          {(data?.categories || []).map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategory(cat)}
              className={`rounded-full px-2.5 py-1 text-[11px] font-medium ${
                category === cat
                  ? "bg-indigo-600 text-white"
                  : "border border-slate-700 bg-slate-950 text-slate-300 hover:border-slate-500"
              }`}
            >
              {cat.replace(/_/g, " ")}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2">
          <select
            value={String(paletteIdx)}
            onChange={(e) => setPaletteIdx(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200"
          >
            {PREVIEW_PALETTES.map((pl, idx) => (
              <option key={pl.id} value={String(idx)}>
                Preview Palette: {pl.label}
              </option>
            ))}
          </select>
          <select
            value={finish}
            onChange={(e) => setFinish(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] text-slate-200"
          >
            <option value="sticker_diecut">Finish: Sticker Die-Cut</option>
            <option value="matte_vector">Finish: Matte Vector</option>
            <option value="neon_edge">Finish: Neon Glow</option>
            <option value="frosted_glass">Finish: Frosted Glass</option>
            <option value="halftone_print">Finish: Halftone Print</option>
          </select>
        </div>
      </div>

      {/* Vector Grid */}
      <div className="grid gap-3 sm:grid-cols-2 md:grid-cols-4 lg:grid-cols-6">
        {(data?.vectors || []).map((v) => (
          <div
            key={v.id}
            className="group relative flex flex-col items-center rounded-2xl border border-slate-800 bg-slate-900/70 p-3 text-center transition hover:border-indigo-500/50"
          >
            <button
              type="button"
              onClick={() => void handleDelete(v.id, v.name)}
              title="Delete vector from vault"
              className="absolute right-2 top-2 rounded-lg p-1 text-slate-500 opacity-0 transition hover:bg-rose-950 hover:text-rose-300 group-hover:opacity-100"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
            <div className="flex h-20 w-20 items-center justify-center rounded-xl bg-slate-950/70 p-1.5">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={api.getVectorPreviewUrl(v.id, {
                  size: 128,
                  primary: activePal.primary,
                  secondary: activePal.secondary,
                  accent: activePal.accent,
                  finish,
                })}
                alt={v.name}
                className="h-16 w-16 object-contain"
                loading="lazy"
              />
            </div>
            <div className="mt-2 text-xs font-semibold text-white line-clamp-1">{v.name}</div>
            <div className="mt-0.5 text-[10px] text-sky-300">
              {v.default_motion.replace(/_/g, " ")} · {v.source === "ai_generated" ? "AI" : "Starter"}
            </div>
            <div className="mt-1 line-clamp-2 text-[10px] text-slate-400">
              {v.broad_themes.slice(0, 5).join(", ")}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
