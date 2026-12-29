import React from "react";
import { interpolate, spring } from "remotion";
import type { EffectComponentProps } from "@renderer/types";

export const EffectComponent: React.FC<EffectComponentProps> = ({
  event,
  frame,
  durationInFrames,
  fps,
  width,
  height,
}) => {
  const params = event.parameters || {};
  const headline = String(params.headline || params.title || "THE REAL SECRET");
  const subtitle = String(params.subtitle || "");
  const badgeText = String(params.badge_text || "STORY NOTE").toUpperCase();
  const accent = String(params.accent_color || "#f97316");
  const secondary = String(params.secondary_color || "#eab308");
  const paperBg = String(params.bg_color || "#fcf8ec");
  const textColor = String(params.text_color || "#18181b");

  // Quantize to 12fps for authentic tactile stop-motion Instagram collage feel
  const qStep = Math.floor((frame / Math.max(1, fps)) * 12);
  const jitterRot = [-1.8, 1.4, -0.9, 1.9][qStep % 4];
  const jitterX = [-2, 2, -1, 1][qStep % 4];
  const jitterY = [1, -2, 2, -1][qStep % 4];

  const enter = spring({ frame, fps, config: { damping: 11, stiffness: 210, mass: 0.6 } });
  const exitFrames = Math.max(5, Math.round(fps * 0.2));
  const exitOpacity = interpolate(
    frame,
    [Math.max(0, durationInFrames - exitFrames), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const swipePct = Math.min(100, Math.round(enter * 105));

  const isPortrait = height > width;
  const cardW = Math.round(width * (isPortrait ? 0.82 : 0.44));
  const cx = (event.position?.x_norm ?? 0.5) * width;
  const cy = (event.position?.y_norm ?? (isPortrait ? 0.22 : 0.24)) * height;

  return (
    <div
      style={{
        position: "absolute",
        left: cx,
        top: cy,
        width: cardW,
        transform: `translate(calc(-50% + ${jitterX}px), calc(-50% + ${jitterY}px)) rotate(${jitterRot}deg) scale(${0.7 + 0.3 * enter})`,
        opacity: Math.min(1, enter) * exitOpacity,
        background: paperBg,
        border: `4px solid ${accent}`,
        boxShadow: `12px 12px 0px #0f172a`,
        padding: isPortrait ? "22px 26px" : "20px 26px",
        fontFamily: "Georgia, 'Times New Roman', serif",
      }}
    >
      {/* Halftone editorial dot accent */}
      <div
        style={{
          position: "absolute",
          top: 12,
          right: 14,
          width: 46,
          height: 22,
          backgroundImage: `radial-gradient(${secondary} 3px, transparent 3px)`,
          backgroundSize: "11px 11px",
        }}
      />
      {badgeText ? (
        <div
          style={{
            display: "inline-block",
            padding: "4px 12px",
            background: "#18181b",
            color: paperBg,
            fontFamily: "system-ui, sans-serif",
            fontWeight: 900,
            fontSize: isPortrait ? 16 : 14,
            letterSpacing: "0.1em",
            marginBottom: 10,
          }}
        >
          {badgeText}
        </div>
      ) : null}
      <div style={{ position: "relative", display: "inline-block", width: "100%" }}>
        <div
          style={{
            position: "absolute",
            left: -4,
            bottom: 4,
            height: "48%",
            width: `${swipePct}%`,
            background: `${accent}66`,
            zIndex: 0,
          }}
        />
        <div
          style={{
            position: "relative",
            zIndex: 1,
            color: textColor,
            fontWeight: 900,
            fontStyle: "italic",
            fontSize: isPortrait ? 44 : 36,
            lineHeight: 1.08,
          }}
        >
          {headline}
        </div>
      </div>
      {subtitle ? (
        <div
          style={{
            marginTop: 8,
            color: "#3f3f46",
            fontFamily: "system-ui, sans-serif",
            fontWeight: 700,
            fontSize: isPortrait ? 22 : 18,
          }}
        >
          {subtitle}
        </div>
      ) : null}
    </div>
  );
};

export default EffectComponent;
