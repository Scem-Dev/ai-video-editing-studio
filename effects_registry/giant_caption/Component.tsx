import React from "react";
import { AbsoluteFill } from "remotion";
import { useEntranceExit } from "@renderer/primitives/MotionPrimitives";
import type { EffectComponentProps } from "@renderer/types";

export const GiantCaption: React.FC<EffectComponentProps> = ({
  event,
  frame,
  durationInFrames,
  fps,
  height,
}) => {
  const { enter, opacity } = useEntranceExit(frame, durationInFrames, fps);
  const text = String(event.parameters.text || "BIG IDEA").toUpperCase();
  const accent = String(event.parameters.accent_color || "#facc15");
  const dim = Number(event.parameters.backdrop_dim ?? 0.45);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: `rgba(5, 7, 12, ${dim * opacity})`,
        justifyContent: "center",
        alignItems: "center",
      }}
    >
      <div
        style={{
          color: accent,
          fontSize: Math.round(height * 0.145),
          fontWeight: 900,
          letterSpacing: "-0.03em",
          textAlign: "center",
          padding: "0 6%",
          lineHeight: 0.96,
          opacity,
          transform: `scale(${0.7 + 0.3 * enter})`,
          textShadow: "0 18px 50px rgba(0,0,0,0.85)",
          fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif",
        }}
      >
        {text}
      </div>
    </AbsoluteFill>
  );
};

export default GiantCaption;
