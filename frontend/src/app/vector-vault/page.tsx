"use client";

import Link from "next/link";
import { ArrowLeft, Shapes } from "lucide-react";
import { VectorVaultPanel } from "@/components/VectorVaultPanel";

export default function VectorVaultPage() {
  return (
    <main className="mx-auto max-w-6xl px-5 py-6 space-y-5">
      <header className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/70 px-5 py-4">
        <div className="flex items-center gap-3">
          <Link
            href="/"
            className="rounded-xl border border-slate-800 bg-slate-950 p-2 text-slate-300 hover:border-slate-700 hover:text-white"
            title="Back to Studio Projects"
          >
            <ArrowLeft className="h-4 w-4" />
          </Link>
          <div>
            <h1 className="flex items-center gap-2 text-lg font-bold text-white">
              <Shapes className="h-4 w-4 text-indigo-400" />
              Reusable AI Vector Vault &amp; Skill Morph Props
            </h1>
            <p className="text-xs text-slate-400">
              Palette-adaptive SVGs reused loosely across similar video situations — morphing cards, icon-chain lines,
              floating motion stickers &amp; rotating 3D extruded objects at ₹0 after creation.
            </p>
          </div>
        </div>
      </header>
      <VectorVaultPanel />
    </main>
  );
}
