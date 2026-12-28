import React from "react";
import { GlassCard, anchorStyle, useEntranceExit } from "@renderer/primitives/MotionPrimitives";
import type { EffectComponentProps } from "@renderer/types";

export const GlassWidgets: React.FC<EffectComponentProps> = ({
  event,
  frame,
  durationInFrames,
  fps,
  width,
  height,
}) => {
  const { enter, opacity } = useEntranceExit(frame, durationInFrames, fps);
  const label = String(event.parameters.label || "METRIC");
  const value = String(event.parameters.value || "100%");
  const delta = String(event.parameters.delta || "");
  const accent = String(event.parameters.accent_color || "#38bdf8");

  return (
    <div
      style={{
        ...anchorStyle(event.position, width, height),
        opacity,
        transform: `${anchorStyle(event.position, width, height).transform} scale(${0.85 + 0.15 * enter})`,
      }}
    >
      <GlassCard accentColor={accent} style={{ minWidth: 250 }}>
        <div style={{ fontSize: Math.round(height * 0.017), fontWeight: 700, color: "#94a3b8", letterSpacing: "0.08em" }}>
          {label.toUpperCase()}
        </div>
        <div style={{ fontSize: Math.round(height * 0.056), fontWeight: 900, color: "#ffffff", marginTop: 4 }}>
          {value}
        </div>
        {delta && (
          <div
            style={{
              marginTop: 8,
              display: "inline-block",
              padding: "4px 10px",
              borderRadius: 999,
              background: `${accent}26`,
              color: accent,
              fontSize: Math.round(height * 0.018),
              fontWeight: 700,
            }}
          >
            {delta}
          </div>
        )}
      </GlassCard>
    </div>
  );
};

export default GlassWidgets;
