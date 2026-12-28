import React from "react";
import type { EffectComponentProps } from "@renderer/types";
import { FONT_STACKS, pickHeroWordIndex, resolvePalette } from "../../renderer/src/primitives/designTokens";

export const GlassEditorialCaptions: React.FC<EffectComponentProps> = ({
  event,
  globalTimeSec,
  stitchedTranscript,
  width,
  height,
}) => {
  const isPortrait = height > width;
  const words = stitchedTranscript?.clips?.[0]?.words || [];
  const activeWindow = words
    .filter((w) => w.end_sec >= globalTimeSec - 0.35 && w.start_sec <= globalTimeSec + 0.75)
    .slice(0, isPortrait ? 3 : 4)
    .map((w) => ({
      id: w.id,
      text: w.text,
      active: globalTimeSec >= w.start_sec && globalTimeSec <= w.end_sec,
    }));

  if (activeWindow.length === 0) return null;

  const p = event.parameters || {};
  const heroIdx = pickHeroWordIndex(activeWindow);
  const heroWord = activeWindow[heroIdx]?.text || "";
  const pal = resolvePalette(String(p.palette || "auto_rainbow"), heroWord.toLowerCase());
  const fontScale = Number(p.fontScale || p.font_scale || 1.0);
  const baseDim = Math.min(width, height);
  const heroSize = Math.round(baseDim * (isPortrait ? 0.105 : 0.088) * fontScale);

  const leadText = activeWindow
    .slice(0, heroIdx)
    .map((w) => w.text.charAt(0).toUpperCase() + w.text.slice(1).toLowerCase())
    .join(" ");
  const trailText = activeWindow
    .slice(heroIdx + 1)
    .map((w) => w.text.toLowerCase())
    .join(" ");

  return (
    <div
      style={{
        position: "absolute",
        left: "50%",
        top: `${Math.round((event.position?.y_norm ?? (isPortrait ? 0.68 : 0.8)) * 100)}%`,
        transform: "translate(-50%, -50%)",
        minWidth: isPortrait ? "82%" : "44%",
        maxWidth: "90%",
        padding: isPortrait ? "24px 36px" : "20px 42px",
        borderRadius: 34,
        background: `radial-gradient(ellipse at 50% 54%, ${pal.glowHex}, rgba(36, 36, 42, 0.78) 68%)`,
        border: "2px solid rgba(255, 255, 255, 0.78)",
        boxShadow: "0 14px 36px rgba(0, 0, 0, 0.48)",
        backdropFilter: "blur(16px)",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
      }}
    >
      {leadText && (
        <div
          style={{
            alignSelf: "flex-start",
            marginTop: -Math.round(heroSize * 0.42),
            marginBottom: -Math.round(heroSize * 0.14),
            marginLeft: 12,
            fontFamily: FONT_STACKS.scriptCalligraphic,
            fontSize: Math.round(heroSize * 0.54),
            color: "#ffffff",
            textShadow: "0 3px 10px rgba(0,0,0,0.8)",
          }}
        >
          {leadText}
        </div>
      )}
      <div
        style={{
          fontFamily: FONT_STACKS.displayCondensed,
          fontSize: heroSize,
          fontWeight: 900,
          lineHeight: 0.96,
          letterSpacing: "0.01em",
          backgroundImage: `linear-gradient(180deg, ${pal.topHex} 0%, ${pal.bottomHex} 100%)`,
          WebkitBackgroundClip: "text",
          WebkitTextFillColor: "transparent",
          filter: `drop-shadow(0 4px 16px ${pal.glowHex})`,
        }}
      >
        {heroWord.charAt(0).toUpperCase() + heroWord.slice(1)}
      </div>
      {trailText && (
        <div
          style={{
            alignSelf: "flex-end",
            marginTop: -Math.round(heroSize * 0.08),
            marginRight: 16,
            fontFamily: FONT_STACKS.sansLight,
            fontSize: Math.round(heroSize * 0.36),
            fontWeight: 300,
            color: "#ffffff",
            textShadow: "0 2px 8px rgba(0,0,0,0.8)",
          }}
        >
          {trailText}
        </div>
      )}
    </div>
  );
};

export default GlassEditorialCaptions;
