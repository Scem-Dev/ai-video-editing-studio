import React from "react";
import { AbsoluteFill, Sequence, useCurrentFrame, useVideoConfig } from "remotion";
import { REMOTION_EFFECT_REGISTRY } from "./generated/registryMap";
import type { OverlayCompositionProps } from "./types";

export const OverlayComposition: React.FC<OverlayCompositionProps> = ({
  composition,
  stitchedTranscript,
}) => {
  const { fps, width, height } = useVideoConfig();
  const globalFrame = useCurrentFrame();
  const globalTimeSec = globalFrame / fps;

  return (
    <AbsoluteFill style={{ backgroundColor: "transparent" }}>
      {(composition?.events || []).map((ev) => {
        const Component = REMOTION_EFFECT_REGISTRY[ev.effect_id];
        if (!Component) return null;
        const from = Math.max(0, Math.round(ev.start_sec * fps));
        const durationInFrames = Math.max(1, Math.round((ev.end_sec - ev.start_sec) * fps));
        const localFrame = Math.max(0, globalFrame - from);

        return (
          <Sequence key={ev.event_id} from={from} durationInFrames={durationInFrames}>
            <Component
              event={ev}
              frame={localFrame}
              durationInFrames={durationInFrames}
              fps={fps}
              width={width}
              height={height}
              globalTimeSec={globalTimeSec}
              stitchedTranscript={stitchedTranscript}
            />
          </Sequence>
        );
      })}
    </AbsoluteFill>
  );
};
