import React from "react";
import { useEntranceExit } from "@renderer/primitives/MotionPrimitives";
import type { EffectComponentProps } from "@renderer/types";

export const LowerThird: React.FC<EffectComponentProps> = ({
  event,
  frame,
  durationInFrames,
  fps,
  width,
  height,
}) => {
  const { enter, opacity } = useEntranceExit(frame, durationInFrames, fps);
  const name = String(event.parameters.name || "Speaker");
  const role = String(event.parameters.role || "");
  const accent = String(event.parameters.accent_color || "#10b981");

  return (
    <div
      style={{
        position: "absolute",
        left: Math.round(width * 0.05),
        bottom: Math.round(height * 0.11),
        display: "flex",
        alignItems: "stretch",
        opacity,
        transform: `translateX(${(1 - enter) * -60}px)`,
        fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif",
      }}
    >
      <div style={{ width: 8, background: accent, borderRadius: "6px 0 0 6px" }} />
      <div
        style={{
          background: "rgba(9, 11, 16, 0.84)",
          padding: "14px 26px",
          borderRadius: "0 14px 14px 0",
          border: "1px solid rgba(255,255,255,0.12)",
          borderLeft: "none",
        }}
      >
        <div style={{ fontSize: Math.round(height * 0.034), fontWeight: 800, color: "#ffffff" }}>{name}</div>
        {role && <div style={{ fontSize: Math.round(height * 0.021), color: "#94a3b8", marginTop: 2 }}>{role}</div>}
      </div>
    </div>
  );
};

export default LowerThird;
