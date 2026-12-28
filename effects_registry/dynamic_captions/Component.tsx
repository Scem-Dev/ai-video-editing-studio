import React from "react";
import type { EffectComponentProps } from "@renderer/types";
import { GlassEditorialCaptions } from "../glass_editorial_captions/Component";
import { FONT_STACKS, pickHeroWordIndex, resolvePalette } from "../../renderer/src/primitives/designTokens";

export const DynamicCaptions: React.FC<EffectComponentProps> = (props) => {
  const preset = String(props.event.parameters?.preset_style || "glass_editorial").toLowerCase();
  if (preset === "glass_editorial") {
    return <GlassEditorialCaptions {...props} />;
  }

  const { event, globalTimeSec, stitchedTranscript, width, height } = props;
  const isPortrait = height > width;
  const words = stitchedTranscript?.clips?.[0]?.words || [];
  const activeWindow = words
    .filter((w) => w.end_sec >= globalTimeSec - 0.4 && w.start_sec <= globalTimeSec + 0.8)
    .slice(0, isPortrait ? 4 : 5)
    .map((w) => ({
      id: w.id,
      text: w.text,
      active: globalTimeSec >= w.start_sec && globalTimeSec <= w.end_sec,
    }));
  if (activeWindow.length === 0) return null;

  const heroIdx = pickHeroWordIndex(activeWindow);
  const pal = resolvePalette(String(event.parameters?.palette || "auto_rainbow"), activeWindow[heroIdx]?.text || "");
  const fontScale = Number(event.parameters?.font_scale || 1.0);
  const baseDim = Math.min(width, height);

  return (
    <div
      style={{
        position: "absolute",
        left: "50%",
        bottom: Math.round(height * (isPortrait ? 0.22 : 0.12)),
        transform: "translateX(-50%)",
        maxWidth: "88%",
        display: "flex",
        flexWrap: "wrap",
        justifyContent: "center",
        alignItems: "center",
        gap: isPortrait ? 12 : 16,
        padding: isPortrait ? "14px 24px" : "14px 30px",
        borderRadius: 24,
        background: "rgba(22, 24, 32, 0.78)",
        border: "1.5px solid rgba(255, 255, 255, 0.65)",
        backdropFilter: "blur(14px)",
        fontFamily: preset === "serif_starburst" ? FONT_STACKS.sansBold : FONT_STACKS.displayCondensed,
        fontWeight: 800,
        fontSize: Math.round(baseDim * (isPortrait ? 0.062 : 0.05) * fontScale),
        lineHeight: 1.12,
        textTransform: "uppercase",
      }}
    >
      {activeWindow.map((w, idx) => {
        const isHero = idx === heroIdx || w.active;
        return (
          <span
            key={w.id}
            style={{
              padding: preset === "colorful_pop_pills" && isHero ? "4px 12px" : "0 2px",
              borderRadius: 12,
              background: preset === "colorful_pop_pills" && isHero ? pal.bottomHex : "transparent",
              color:
                preset === "colorful_pop_pills" && isHero
                  ? "#0c0f18"
                  : isHero
                  ? pal.bottomHex
                  : String(event.parameters?.text_color || "#ffffff"),
              fontFamily:
                preset === "serif_starburst" && idx === heroIdx
                  ? FONT_STACKS.serifItalic
                  : FONT_STACKS.sansBold,
              fontStyle: preset === "serif_starburst" && idx === heroIdx ? "italic" : "normal",
              transform: isHero ? "scale(1.08)" : "scale(1)",
              textShadow: isHero ? `0 4px 16px ${pal.glowHex}` : "0 3px 10px rgba(0,0,0,0.75)",
            }}
          >
            {w.text}
            {preset === "serif_starburst" && idx === heroIdx ? " ✳" : ""}
          </span>
        );
      })}
    </div>
  );
};

export default DynamicCaptions;
