import React from "react";
import { interpolate, spring } from "remotion";
import type { EventPosition } from "../types";

export function useEntranceExit(frame: number, durationInFrames: number, fps: number) {
  const enter = spring({ frame, fps, config: { damping: 14, stiffness: 140, mass: 0.7 } });
  const exitFrames = Math.min(10, Math.floor(durationInFrames / 4));
  const exit =
    exitFrames > 0
      ? interpolate(frame, [durationInFrames - exitFrames, durationInFrames], [1, 0], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
        })
      : 1;
  return { enter, exit, opacity: Math.min(1, enter * exit) };
}

export function anchorStyle(position: EventPosition, width: number, height: number): React.CSSProperties {
  const left = position.x_norm * width;
  const top = position.y_norm * height;
  return {
    position: "absolute",
    left,
    top,
    transform: `translate(-50%, -50%) scale(${position.scale || 1}) rotate(${position.rotation_deg || 0}deg)`,
    transformOrigin: "center center",
  };
}

export const GlassCard: React.FC<{
  children: React.ReactNode;
  accentColor?: string;
  style?: React.CSSProperties;
}> = ({ children, accentColor = "#6366f1", style }) => (
  <div
    style={{
      background: "rgba(15, 23, 42, 0.72)",
      backdropFilter: "blur(18px)",
      WebkitBackdropFilter: "blur(18px)",
      border: `1.5px solid ${accentColor}88`,
      borderRadius: 20,
      boxShadow: `0 18px 45px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.18)`,
      padding: "18px 24px",
      color: "#f8fafc",
      fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif",
      ...style,
    }}
  >
    {children}
  </div>
);
