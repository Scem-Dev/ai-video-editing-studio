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
  const locationTag = String(params.location_tag || "").trim().toUpperCase();
  const question = String(params.question || "").trim();
  const headline = String(params.headline || params.title || "").trim();
  const seriesLabel = String(params.series_label || "").trim().toUpperCase();
  const accent = String(params.accent_color || "#f59e0b");
  const mainCopy = question || headline;

  if (!mainCopy && !locationTag) return null;

  const enter = spring({ frame, fps, config: { damping: 14, stiffness: 190, mass: 0.65 } });
  const exitFrames = Math.max(6, Math.round(fps * 0.28));
  const exitOpacity = interpolate(
    frame,
    [Math.max(0, durationInFrames - exitFrames), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const isPortrait = height > width;
  const cardW = Math.round(width * (isPortrait ? 0.88 : 0.56));
  const topPx = Math.round(height * 0.065);

  return (
    <div
      style={{
        position: "absolute",
        left: "50%",
        top: topPx,
        width: cardW,
        transform: `translate(-50%, ${Math.round((1 - Math.min(1, enter)) * -20)}px)`,
        opacity: Math.min(1, enter) * exitOpacity,
        background: "rgba(12, 16, 26, 0.88)",
        backdropFilter: "blur(12px)",
        border: "2px solid rgba(255, 255, 255, 0.2)",
        borderRadius: 16,
        boxShadow: "0 12px 32px rgba(0,0,0,0.45)",
        padding: isPortrait ? "14px 18px 14px 24px" : "14px 20px 14px 26px",
        fontFamily: "system-ui, -apple-system, sans-serif",
        overflow: "hidden",
      }}
    >
      <div
        style={{
          position: "absolute",
          left: 8,
          top: 10,
          bottom: 10,
          width: 5,
          borderRadius: 99,
          background: accent,
        }}
      />
      {(locationTag || seriesLabel) && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            marginBottom: mainCopy ? 8 : 0,
          }}
        >
          {locationTag ? (
            <span
              style={{
                display: "inline-block",
                padding: "3px 10px",
                borderRadius: 999,
                background: accent,
                color: "#0f172a",
                fontWeight: 800,
                fontSize: isPortrait ? 14 : 13,
                letterSpacing: "0.06em",
              }}
            >
              {locationTag}
            </span>
          ) : (
            <span />
          )}
          {seriesLabel ? (
            <span
              style={{
                display: "inline-block",
                padding: "3px 10px",
                borderRadius: 999,
                background: "rgba(255,255,255,0.12)",
                border: "1px solid rgba(255,255,255,0.25)",
                color: "#f8fafc",
                fontWeight: 700,
                fontSize: isPortrait ? 13 : 12,
                letterSpacing: "0.05em",
              }}
            >
              {seriesLabel}
            </span>
          ) : null}
        </div>
      )}
      {mainCopy ? (
        <div
          style={{
            color: "#f8fafc",
            fontWeight: 800,
            fontSize: isPortrait ? 24 : 22,
            lineHeight: 1.24,
            letterSpacing: "-0.01em",
          }}
        >
          {mainCopy}
        </div>
      ) : null}
    </div>
  );
};

export default EffectComponent;
