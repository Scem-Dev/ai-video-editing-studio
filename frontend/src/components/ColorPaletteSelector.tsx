"use client";

import { useEffect, useMemo, useState } from "react";
import { Check, ChevronDown, ChevronUp, Palette, Search, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import type { ColorPaletteItem, ColorPalettesResponse } from "@/lib/schemas";

let cachedPalettesResponse: ColorPalettesResponse | null = null;

interface ColorPaletteSelectorProps {
  value: string;
  disabled?: boolean;
  compact?: boolean;
  onChange: (paletteId: string) => void | Promise<void>;
}

export function ColorPaletteSelector({
  value,
  disabled = false,
  compact = false,
  onChange,
}: ColorPaletteSelectorProps) {
  const [data, setData] = useState<ColorPalettesResponse | null>(cachedPalettesResponse);
  const [open, setOpen] = useState(false);
  const [category, setCategory] = useState<string>("All");
  const [search, setSearch] = useState("");
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (cachedPalettesResponse) return;
    api
      .getColorPalettes()
      .then((res) => {
        cachedPalettesResponse = res;
        setData(res);
      })
      .catch(() => {});
  }, []);

  const palettes: ColorPaletteItem[] = data?.palettes ?? [];
  const categories = useMemo(() => ["All", ...(data?.categories ?? [])], [data?.categories]);
  const selectedPalette = useMemo(
    () => (value && value !== "auto" ? palettes.find((p) => p.id === value) ?? null : null),
    [palettes, value]
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return palettes.filter((p) => {
      if (category !== "All" && p.category !== category) return false;
      if (!q) return true;
      return (
        p.name.toLowerCase().includes(q) ||
        p.category.toLowerCase().includes(q) ||
        p.id.toLowerCase().includes(q) ||
        p.colors.some((hex) => hex.toLowerCase().includes(q))
      );
    });
  }, [palettes, category, search]);

  async function handleSelect(nextId: string) {
    if (disabled || saving) return;
    setSaving(true);
    try {
      await onChange(nextId);
      setOpen(false);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-200">
          <Palette className="h-3.5 w-3.5 text-amber-400" />
          <span>Unified Video Color Palette</span>
          <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
            Top 40 ColorHunt · 6 Colors
          </span>
        </div>

        <button
          type="button"
          disabled={disabled || saving}
          onClick={() => setOpen((v) => !v)}
          className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition disabled:opacity-50 ${
            open
              ? "border-amber-400 bg-amber-500/15 text-white"
              : "border-slate-700 bg-slate-900/90 text-slate-200 hover:border-amber-400/70"
          }`}
        >
          {selectedPalette ? (
            <>
              <span className="flex overflow-hidden rounded border border-white/20">
                {selectedPalette.colors.map((hex, i) => (
                  <span key={`${selectedPalette.id}_${i}`} className="h-3.5 w-3" style={{ backgroundColor: hex }} />
                ))}
              </span>
              <span className="max-w-[170px] truncate font-semibold text-white">{selectedPalette.name}</span>
            </>
          ) : (
            <>
              <Sparkles className="h-3.5 w-3.5 text-amber-300" />
              <span className="font-semibold text-amber-200">Auto (Smart Match · Max 2/Round)</span>
            </>
          )}
          {open ? <ChevronUp className="h-3.5 w-3.5 opacity-80" /> : <ChevronDown className="h-3.5 w-3.5 opacity-80" />}
        </button>
      </div>

      {!compact && (
        <p className="text-[11px] text-slate-400">
          Applies ONE harmonized 6-color ColorHunt palette across <strong>all</strong> skills, motion graphics, badges,
          CTAs, and subtitle highlights. In <strong>Auto</strong> mode, AI matches your video theme and never reuses the
          same palette on more than <strong>2 videos in a round</strong>.
        </p>
      )}

      {open && (
        <div className="rounded-xl border border-slate-700/90 bg-slate-950/95 p-3 shadow-xl space-y-3">
          {/* Auto Option + Search */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <button
              type="button"
              disabled={disabled || saving}
              onClick={() => handleSelect("auto")}
              className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                !selectedPalette
                  ? "border-amber-400 bg-amber-500/20 text-amber-100"
                  : "border-slate-800 bg-slate-900 text-slate-300 hover:border-slate-600"
              }`}
            >
              <Sparkles className="h-3.5 w-3.5 text-amber-300" />
              <span>Auto Select (Theme Match · Max 2 Videos/Round)</span>
              {!selectedPalette && <Check className="h-3.5 w-3.5 text-amber-300" />}
            </button>

            <div className="relative flex-1 min-w-[160px] max-w-[240px]">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search 40 palettes..."
                className="w-full rounded-lg border border-slate-800 bg-slate-900 py-1 pl-8 pr-2.5 text-xs text-slate-200 placeholder:text-slate-500 focus:border-amber-400 focus:outline-none"
              />
            </div>
          </div>

          {/* Category filter pills */}
          <div className="flex flex-wrap gap-1">
            {categories.map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => setCategory(cat)}
                className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold transition ${
                  category === cat
                    ? "border-amber-400/80 bg-amber-500/20 text-amber-200"
                    : "border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          {/* 40 ColorHunt 6-Color Swatch Grid */}
          <div className="grid max-h-[290px] grid-cols-1 gap-2 overflow-y-auto pr-1 sm:grid-cols-2 lg:grid-cols-4">
            {filtered.map((pal) => {
              const isSelected = value === pal.id;
              return (
                <button
                  key={pal.id}
                  type="button"
                  disabled={disabled || saving}
                  onClick={() => handleSelect(pal.id)}
                  className={`group rounded-xl border p-2 text-left transition ${
                    isSelected
                      ? "border-amber-400 bg-amber-500/15 ring-1 ring-amber-400/60"
                      : "border-slate-800 bg-slate-900/80 hover:border-slate-600 hover:bg-slate-900"
                  }`}
                >
                  <div className="mb-1.5 flex h-6 w-full overflow-hidden rounded-md border border-white/15 shadow-inner">
                    {pal.colors.map((hex, idx) => (
                      <span
                        key={`${pal.id}_c${idx}`}
                        className="h-full flex-1"
                        style={{ backgroundColor: hex }}
                        title={hex}
                      />
                    ))}
                  </div>
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate text-[11px] font-semibold text-slate-100">{pal.name}</span>
                    {isSelected && <Check className="h-3.5 w-3.5 shrink-0 text-amber-300" />}
                  </div>
                  <div className="mt-0.5 flex items-center justify-between text-[9px] text-slate-400">
                    <span>{pal.category}</span>
                    <span className="font-mono opacity-75">{pal.accent_hex}</span>
                  </div>
                </button>
              );
            })}
            {filtered.length === 0 && (
              <div className="col-span-full py-4 text-center text-xs text-slate-500">
                No palettes matched &ldquo;{search}&rdquo;.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
