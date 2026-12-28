import React from "react";
import { GlassCard, anchorStyle, useEntranceExit } from "@renderer/primitives/MotionPrimitives";
import type { EffectComponentProps } from "@renderer/types";

export const KineticKeywordCallout: React.FC<EffectComponentProps> = ({
  event,
  frame,
  durationInFrames,
  fps,
  width,
  height,
}) => {
  const { enter, opacity } = useEntranceExit(frame, durationInFrames, fps);
  const headline = String(event.parameters.headline || "KEY INSIGHT");
  const subtitle = String(event.parameters.subtitle || "");
  const accent = String(event.parameters.accent_color || "#6366f1");

  return (
    <div
      style={{
        ...anchorStyle(event.position, width, height),
        opacity,
        transform: `${anchorStyle(event.position, width, height).transform} translateY(${(1 - enter) * 28}px)`,
      }}
    >
      <GlassCard accentColor={accent} style={{ minWidth: 280, maxWidth: 460 }}>
        <div style={{ width: 38, height: 4, borderRadius: 99, background: accent, marginBottom: 10 }} />
        <div style={{ fontSize: Math.round(height * 0.036), fontWeight: 800, letterSpacing: "-0.01em" }}>
          {headline}
        </div>
        {subtitle && (
          <div style={{ marginTop: 6, fontSize: Math.round(height * 0.022), color: "#cbd5e1" }}>
            {subtitle}
          </div>
        )}
      </GlassCard>
    </div>
  );
};

export default KineticKeywordCallout;
