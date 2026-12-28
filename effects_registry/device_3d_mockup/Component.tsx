import React from "react";
import type { EffectComponentProps } from "@renderer/types";

export const Component: React.FC<EffectComponentProps> = ({ event, width, height }) => {
  const isPortrait = height > width;
  const p = event.parameters || {};
  const title = String(p.title || p.headline || p.stat_value || p.root_label || p.message || "3D Floating Smartphone Mockup");
  const accentRaw = String(p.accent_color || "#f59e0b");
  const accent = accentRaw.startsWith("#") ? accentRaw : `#${accentRaw}`;

  return (
    <div
      style={{
        position: "absolute",
        left: "50%",
        top: `${Math.round((event.position?.y_norm ?? 0.18) * 100)}%`,
        transform: "translate(-50%, -50%)",
        width: isPortrait ? "84%" : "38%",
        padding: "18px 22px",
        borderRadius: 20,
        background: "rgba(15, 18, 28, 0.88)",
        border: `2px solid ${accent}`,
        color: "#f8fafc",
        fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif",
        textAlign: "center",
      }}
    >
      <div style={{ fontSize: Math.round(Math.min(width, height) * 0.042), fontWeight: 800 }}>
        {title}
      </div>
    </div>
  );
};

export default Component;
