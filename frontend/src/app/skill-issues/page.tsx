"use client";

import Link from "next/link";
import { ArrowLeft, Wrench } from "lucide-react";
import { SkillIssueLogPanel } from "@/components/SkillIssueLogPanel";

export default function SkillIssuesPage() {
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
              <Wrench className="h-4 w-4 text-amber-400" />
              Skill QA Issue Log &amp; Health Monitor
            </h1>
            <p className="text-xs text-slate-400">
              Every failed skill attempt (up to 4 non-duplicate replacements per edit) is logged here &amp; saved to
              <span className="font-mono text-slate-300"> skill_issues_log.txt</span> so you can rectify skills cleanly.
            </p>
          </div>
        </div>
      </header>
      <SkillIssueLogPanel />
    </main>
  );
}
