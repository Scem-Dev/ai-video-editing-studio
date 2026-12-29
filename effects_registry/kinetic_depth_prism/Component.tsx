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
  const headline = String(params.headline || params.title || "NEXT LEVEL 3D");
  const subtitle = String(params.subtitle || "");
  const badgeText = String(params.badge_text || "DEPTH MODE").toUpperCase();
  const accent = String(params.accent_color || "#ec4899");
  const secondary = String(params.secondary_color || "#22d3ee");
  const bg = String(params.bg_color || "#09090b");
  const textColor = String(params.text_color || "#ffffff");

  const enter = spring({ frame, fps, config: { damping: 12, stiffness: 170, mass: 0.65 } });
  const exitFrames = Math.max(6, Math.round(fps * 0.22));
  const exitOpacity = interpolate(
    frame,
    [Math.max(0, durationInFrames - exitFrames), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );
  const progress = durationInFrames > 1 ? frame / (durationInFrames - 1) : 0;
  const rotY = Math.sin(progress * Math.PI * 2) * 11;
  const rotX = Math.cos(progress * Math.PI * 2) * 5;
  const orbitDeg = progress * 360;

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
        transform: `translate(-50%, -50%) perspective(1200px) rotateY(${rotY}deg) rotateX(${rotX}deg) scale(${0.65 + 0.35 * enter})`,
        transformStyle: "preserve-3d",
        opacity: Math.min(1, enter) * exitOpacity,
        fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif",
      }}
    >
      {/* Layered 3D depth extrusion plates */}
      {[18, 10].map((depth, i) => (
        <div
          key={depth}
          style={{
            position: "absolute",
            inset: 0,
            borderRadius: 28,
            transform: `translate3d(${depth * 0.6}px, ${depth * 0.6}px, -${depth}px)`,
            background: i === 0 ? `${secondary}44` : `${accent}66`,
            border: `2px solid ${i === 0 ? secondary : accent}`,
            filter: "blur(1px)",
          }}
        />
      ))}

      {/* Main prism face */}
      <div
        style={{
          position: "relative",
          borderRadius: 28,
          padding: isPortrait ? "24px 28px" : "20px 28px",
          background: `radial-gradient(circle at 20% 10%, ${accent}33, ${bg}ee 68%)`,
          border: `2.5px solid ${accent}`,
          boxShadow: `0 22px 64px rgba(0,0,0,0.55), 0 0 42px ${secondary}55`,
        }}
      >
        <div
          style={{
            position: "absolute",
            top: -10,
            right: 28,
            width: 18,
            height: 18,
            borderRadius: 999,
            background: secondary,
            boxShadow: `0 0 20px ${secondary}`,
            transform: `translateX(${Math.cos((orbitDeg * Math.PI) / 180) * 32}px)`,
          }}
        />
        {badgeText ? (
          <div
            style={{
              display: "inline-block",
              padding: "4px 12px",
              borderRadius: 8,
              background: accent,
              color: "#09090b",
              fontWeight: 900,
              fontSize: isPortrait ? 17 : 15,
              letterSpacing: "0.1em",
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
            fontSize: isPortrait ? 46 : 38,
            lineHeight: 1.05,
            textTransform: "uppercase",
            letterSpacing: "-0.02em",
            textShadow: `0 0 28px ${accent}88`,
          }}
        >
          {headline}
        </div>
        {subtitle ? (
          <div style={{ marginTop: 8, color: secondary, fontWeight: 700, fontSize: isPortrait ? 23 : 19 }}>
            {subtitle}
          </div>
        ) : null}
      </div>
    </div>
  );
};

export default EffectComponent;
