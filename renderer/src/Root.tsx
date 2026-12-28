import React from "react";
import { Composition } from "remotion";
import { OverlayComposition } from "./OverlayComposition";
import type { OverlayCompositionProps } from "./types";

const defaultProps: OverlayCompositionProps = {
  composition: {
    schema_version: "1.0",
    project_id: "demo",
    composition_version: 1,
    fps: 30,
    resolution: { width: 1920, height: 1080 },
    events: [],
  },
  visualAnalysis: null,
  stitchedTranscript: null,
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="OverlayComposition"
      component={OverlayComposition as unknown as React.FC<Record<string, unknown>>}
      durationInFrames={300}
      fps={30}
      width={1920}
      height={1080}
      defaultProps={defaultProps as unknown as Record<string, unknown>}
      calculateMetadata={({ props }) => {
        const p = props as unknown as OverlayCompositionProps;
        const comp = p?.composition;
        const fps = comp?.fps || 30;
        const maxEnd = Math.max(
          2,
          ...(comp?.events || []).map((e) => e.end_sec || 0)
        );
        return {
          fps,
          width: comp?.resolution?.width || 1920,
          height: comp?.resolution?.height || 1080,
          durationInFrames: Math.max(1, Math.ceil(maxEnd * fps)),
        };
      }}
    />
  );
};
