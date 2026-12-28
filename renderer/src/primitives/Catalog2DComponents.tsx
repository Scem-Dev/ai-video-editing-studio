import React from "react";
import { AbsoluteFill, interpolate } from "remotion";
import { GlassCard, anchorStyle, useEntranceExit } from "./MotionPrimitives";
import type { EffectComponentProps } from "../types";

export const Catalog2DEffectView: React.FC<EffectComponentProps & { variant: string }> = ({
  variant,
  event,
  frame,
  durationInFrames,
  fps,
  width,
  height,
}) => {
  const { enter, opacity } = useEntranceExit(frame, durationInFrames, fps);
  const progress = frame / Math.max(1, durationInFrames);
  const p = event.parameters;
  const accent = String(p.accent_color || p.color || "#6366f1");

  if (variant === "check_list") {
    const items = Array.isArray(p.items) ? (p.items as string[]) : ["Ingest & Sync", "AI Script Cut", "3D Effects"];
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity }}>
        <GlassCard accentColor={accent} style={{ minWidth: 320 }}>
          <div style={{ fontSize: 16, fontWeight: 800, color: accent, letterSpacing: "0.08em", marginBottom: 12 }}>
            {String(p.title || "CHECKLIST").toUpperCase()}
          </div>
          {items.map((item, i) => {
            const done = progress >= (i + 0.45) / Math.max(items.length, 1);
            return (
              <div key={i} style={{ display: "flex", alignItems: "center", gap: 12, marginBottom: 10, fontSize: 22, fontWeight: 600 }}>
                <div style={{ width: 24, height: 24, borderRadius: 6, background: done ? "#10b981" : "#334155", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 15 }}>
                  {done ? "✓" : ""}
                </div>
                <span style={{ opacity: done ? 1 : 0.65 }}>{item}</span>
              </div>
            );
          })}
        </GlassCard>
      </div>
    );
  }

  if (variant === "chart_grow") {
    const vals = Array.isArray(p.values) ? (p.values as number[]) : [28, 52, 74, 96];
    const maxVal = Math.max(...vals, 1);
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity }}>
        <GlassCard accentColor={accent} style={{ width: 380 }}>
          <div style={{ fontSize: 18, fontWeight: 800, marginBottom: 16 }}>{String(p.title || "GROWTH METRIC")}</div>
          <div style={{ display: "flex", alignItems: "flex-end", gap: 18, height: 180 }}>
            {vals.map((v, i) => {
              const barPct = (v / maxVal) * Math.min(1, progress * 1.6) * 100;
              return (
                <div key={i} style={{ flex: 1, height: `${barPct}%`, background: accent, borderRadius: "8px 8px 0 0" }} />
              );
            })}
          </div>
        </GlassCard>
      </div>
    );
  }

  if (variant === "reject_stamp") {
    const scale = interpolate(frame, [0, 6], [2.4, 1.0], { extrapolateRight: "clamp" });
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity, transform: `${anchorStyle(event.position, width, height).transform} scale(${scale}) rotate(-11deg)` }}>
        <div style={{ border: `8px solid ${accent}`, color: accent, padding: "14px 36px", borderRadius: 12, fontSize: Math.round(height * 0.075), fontWeight: 900, letterSpacing: "0.08em", background: "rgba(127,29,29,0.22)", fontFamily: "system-ui, sans-serif" }}>
          {String(p.text || "REJECTED").toUpperCase()}
        </div>
      </div>
    );
  }

  if (variant === "the_bill") {
    const lines = Array.isArray(p.line_items) ? (p.line_items as string[]) : ["Raw Edit ...... $400", "Motion FX ..... $250", "TOTAL ......... $650"];
    const clipPct = Math.min(100, Math.round(progress * 180));
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity, clipPath: `inset(0 0 ${100 - clipPct}% 0)` }}>
        <div style={{ background: "#f8f6ee", color: "#0f172a", padding: "22px 26px", borderRadius: 6, width: 310, fontFamily: "monospace", boxShadow: "0 20px 50px rgba(0,0,0,0.5)" }}>
          <div style={{ fontWeight: 900, fontSize: 18, borderBottom: "2px dashed #94a3b8", paddingBottom: 8, marginBottom: 12 }}>
            {String(p.vendor || "STUDIO RECEIPT").toUpperCase()}
          </div>
          {lines.map((ln, i) => (
            <div key={i} style={{ fontSize: 15, marginBottom: 6 }}>{ln}</div>
          ))}
        </div>
      </div>
    );
  }

  if (variant === "claude_ui") {
    const reply = String(p.response || "Generating beat-synced storyboard & 3D composition...");
    const visible = reply.slice(0, Math.max(1, Math.floor(reply.length * Math.min(1, progress * 1.4))));
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity }}>
        <div style={{ background: "rgba(26,25,23,0.92)", border: "1.5px solid #d97757", borderRadius: 18, padding: "20px 24px", width: 440, color: "#f8fafc", fontFamily: "system-ui, sans-serif" }}>
          <div style={{ fontSize: 13, fontWeight: 800, color: "#d97757", letterSpacing: "0.08em" }}>AI STUDIO PROMPT</div>
          <div style={{ marginTop: 8, fontSize: 17, color: "#94a3b8" }}>{String(p.prompt || "Auto-edit talking head clip")}</div>
          <div style={{ marginTop: 12, fontSize: 18, lineHeight: 1.4 }}>{visible}</div>
        </div>
      </div>
    );
  }

  if (variant === "tier_list") {
    const items = Array.isArray(p.items) ? (p.items as string[]) : ["AI Pipeline", "3D Motion", "Auto Sync", "Manual Cuts"];
    const tiers = [
      { k: "S", c: "#ef4444" },
      { k: "A", c: "#f97316" },
      { k: "B", c: "#eab308" },
      { k: "C", c: "#22c55e" },
    ];
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity }}>
        <GlassCard accentColor="#94a3b8" style={{ width: 420, padding: 14 }}>
          {tiers.map((t, i) => (
            <div key={t.k} style={{ display: "flex", alignItems: "center", gap: 14, marginBottom: 8, background: "rgba(2,6,23,0.7)", borderRadius: 8, overflow: "hidden" }}>
              <div style={{ width: 52, height: 48, background: t.c, color: "#0f172a", fontWeight: 900, fontSize: 24, display: "flex", alignItems: "center", justifyContent: "center" }}>{t.k}</div>
              <div style={{ fontSize: 18, fontWeight: 700, opacity: progress >= i * 0.2 ? 1 : 0.15 }}>{items[i] || ""}</div>
            </div>
          ))}
        </GlassCard>
      </div>
    );
  }

  if (variant === "countdown") {
    const startFrom = Number(p.start_from || 3);
    const current = Math.max(1, startFrom - Math.floor(progress * startFrom));
    return (
      <AbsoluteFill style={{ justifyContent: "center", alignItems: "center", opacity }}>
        <div style={{ width: 220, height: 220, borderRadius: "50%", border: `10px solid ${accent}`, background: "rgba(9,11,16,0.78)", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 112, fontWeight: 900, color: "#fff", fontFamily: "system-ui, sans-serif" }}>
          {current}
        </div>
      </AbsoluteFill>
    );
  }

  if (variant === "doodle_boil" || variant === "scribble") {
    const jitter = ((frame % 3) - 1) * 2.5;
    const strokeDash = Math.max(0, 320 * (1 - Math.min(1, progress * 2.2)));
    return (
      <div style={{ ...anchorStyle(event.position, width, height), opacity }}>
        <svg width={340} height={90} viewBox="0 0 340 90">
          <path
            d={`M 12 ${52 + jitter} Q 170 ${22 - jitter} 328 ${50 + jitter}`}
            fill="none"
            stroke={accent}
            strokeWidth={8}
            strokeLinecap="round"
            strokeDasharray={320}
            strokeDashoffset={strokeDash}
          />
        </svg>
      </div>
    );
  }

  if (variant === "dot_reveal") {
    const r = Math.sin(Math.PI * progress) * 14;
    return (
      <AbsoluteFill style={{ opacity: 0.75 }}>
        <svg width={width} height={height}>
          <defs>
            <pattern id="dotGrid" width="44" height="44" patternUnits="userSpaceOnUse">
              <circle cx="22" cy="22" r={Math.max(0, r)} fill={accent} />
            </pattern>
          </defs>
          <rect width={width} height={height} fill="url(#dotGrid)" />
        </svg>
      </AbsoluteFill>
    );
  }

  // Generic rich editorial / glass / social / roadmap / polaroid / terminal / map card
  const title = String(p.headline || p.text || p.title || p.quote || variant.replaceAll("_", " ").toUpperCase());
  const subtitle = String(p.subtitle || p.author || p.handle || "");
  return (
    <div style={{ ...anchorStyle(event.position, width, height), opacity, transform: `${anchorStyle(event.position, width, height).transform} translateY(${(1 - enter) * 24}px)` }}>
      <GlassCard accentColor={accent} style={{ minWidth: 320, maxWidth: 520 }}>
        <div style={{ fontSize: 13, fontWeight: 800, color: accent, letterSpacing: "0.09em", textTransform: "uppercase" }}>
          {variant.replaceAll("_", " ")}
        </div>
        <div style={{ marginTop: 6, fontSize: Math.round(height * 0.034), fontWeight: 800, lineHeight: 1.15 }}>
          {title}
        </div>
        {subtitle && <div style={{ marginTop: 8, fontSize: 18, color: "#cbd5e1" }}>{subtitle}</div>}
      </GlassCard>
    </div>
  );
};
