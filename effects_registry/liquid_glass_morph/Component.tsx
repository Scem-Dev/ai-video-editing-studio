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
  const headline = String(params.headline || params.title || "LIQUID MOTION");
  const subtitle = String(params.subtitle || "");
  const badgeText = String(params.badge_text || "KEY INSIGHT").toUpperCase();
  const accent = String(params.accent_color || "#38bdf8");
  const secondary = String(params.secondary_color || "#a855f7");
  const textColor = String(params.text_color || "#f8fafc");

  const enter = spring({ frame, fps, config: { damping: 14, stiffness: 150, mass: 0.7 } });
  const exitFrames = Math.max(6, Math.round(fps * 0.22));
  const exitOpacity = interpolate(
    frame,
    [Math.max(0, durationInFrames - exitFrames), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const progress = durationInFrames > 1 ? frame / (durationInFrames - 1) : 0;
  const sheenX = interpolate(progress, [0, 1], [-45, 145]);
  const tiltY = Math.sin(progress * Math.PI * 2) * 5.5;
  const tiltX = Math.cos(progress * Math.PI * 2) * 3.0;

  const isPortrait = height > width;
  const cardW = Math.round(width * (isPortrait ? 0.84 : 0.46));
  const cx = (event.position?.x_norm ?? 0.5) * width;
  const cy = (event.position?.y_norm ?? (isPortrait ? 0.2 : 0.22)) * height;

  return (
    <div
      style={{
        position: "absolute",
        left: cx,
        top: cy,
        width: cardW,
        transform: `translate(-50%, -50%) perspective(1100px) rotateY(${tiltY}deg) rotateX(${tiltX}deg) scale(${0.75 + 0.25 * enter})`,
        opacity: Math.min(1, enter) * exitOpacity,
        borderRadius: 34,
        padding: isPortrait ? "24px 28px" : "22px 30px",
        background: `linear-gradient(135deg, rgba(15,23,42,0.72), rgba(15,23,42,0.44))`,
        backdropFilter: "blur(24px) saturate(165%)",
        WebkitBackdropFilter: "blur(24px) saturate(165%)",
        border: `1.5px solid rgba(255,255,255,0.34)`,
        boxShadow: `0 20px 60px rgba(0,0,0,0.45), 0 0 38px ${accent}44, inset 0 1px 1px rgba(255,255,255,0.55)`,
        overflow: "hidden",
        fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif",
      }}
    >
      {/* Animated refractive specular sweep */}
      <div
        style={{
          position: "absolute",
          inset: -20,
          background: `linear-gradient(115deg, transparent 36%, rgba(255,255,255,0.28) 49%, ${accent}33 54%, transparent 66%)`,
          transform: `translateX(${sheenX}%)`,
          pointerEvents: "none",
        }}
      />
      {badgeText ? (
        <div
          style={{
            display: "inline-flex",
            alignItems: "center",
            padding: "5px 14px",
            borderRadius: 999,
            background: `linear-gradient(90deg, ${accent}, ${secondary})`,
            color: "#0b1120",
            fontWeight: 800,
            fontSize: isPortrait ? 18 : 16,
            letterSpacing: "0.08em",
            marginBottom: 10,
          }}
        >
          {badgeText}
        </div>
      ) : null}
      <div
        style={{
          color: textColor,
          fontWeight: 900,
          fontSize: isPortrait ? 44 : 38,
          lineHeight: 1.08,
          letterSpacing: "-0.02em",
          textShadow: `0 4px 24px ${accent}66`,
        }}
      >
        {headline}
      </div>
      {subtitle ? (
        <div
          style={{
            marginTop: 8,
            color: "rgba(241,245,249,0.88)",
            fontWeight: 600,
            fontSize: isPortrait ? 24 : 20,
            lineHeight: 1.25,
          }}
        >
          {subtitle}
        </div>
      ) : null}
    </div>
  );
};

export default EffectComponent;
