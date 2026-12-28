import React from "react";
import type { EffectComponentProps } from "@renderer/types";
import { FONT_STACKS, resolvePalette } from "../../renderer/src/primitives/designTokens";

export const GlassLowerThird: React.FC<EffectComponentProps> = ({ event, width, height, frame, fps }) => {
  const isPortrait = height > width;
  const p = event.parameters || {};
  const label = String(p.label || p.role || "FEATURED").toUpperCase();
  const title = String(p.title || p.name || p.headline || "Highlight");
  const pal = resolvePalette(String(p.palette || "hot_magenta"), title.toLowerCase());
  const baseDim = Math.min(width, height);
  const titleSize = Math.round(baseDim * (isPortrait ? 0.078 : 0.064));
  const slide = Math.min(1, frame / Math.max(1, fps * 0.28));
  const tx = Math.round((1 - slide) * -320);

  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        top: `${Math.round((event.position?.y_norm ?? (isPortrait ? 0.71 : 0.78)) * 100)}%`,
        transform: `translate(${tx}px, -50%)`,
        padding: isPortrait ? "18px 42px 20px 64px" : "16px 38px 18px 54px",
        borderTopRightRadius: 28,
        borderBottomRightRadius: 28,
        background: `radial-gradient(ellipse at 58% 65%, ${pal.glowHex}, rgba(40, 40, 46, 0.8) 72%)`,
        border: "2px solid rgba(255, 255, 255, 0.75)",
        borderLeft: "none",
        backdropFilter: "blur(14px)",
        boxShadow: "0 12px 28px rgba(0,0,0,0.45)",
      }}
    >
      <div
        style={{
          fontFamily: FONT_STACKS.sansBold,
          fontSize: Math.round(titleSize * 0.42),
          fontWeight: 800,
          color: "#ffffff",
          letterSpacing: "0.04em",
          marginBottom: 2,
        }}
      >
        {label}
      </div>
      <div
        style={{
          fontFamily: FONT_STACKS.displayCondensed,
          fontSize: titleSize,
          fontWeight: 900,
          lineHeight: 0.98,
          backgroundImage: `linear-gradient(180deg, ${pal.topHex} 0%, ${pal.bottomHex} 100%)`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
          filter: `drop-shadow(0 3px 12px ${pal.glowHex})`,
        }}
      >
        {title}
      </div>
    </div>
  );
};

export default GlassLowerThird;
