import React from "react";
import { anchorStyle } from "@renderer/primitives/MotionPrimitives";
import { Procedural3DScene } from "@renderer/three/Scene3D";
import type { EffectComponentProps } from "@renderer/types";

export const PhoneMockupEffect: React.FC<EffectComponentProps> = ({ event, frame, fps, width, height }) => {
  const boxSize = Math.round(Math.min(width, height) * 0.48);
  return (
    <div style={{ ...anchorStyle(event.position, width, height), width: boxSize, height: boxSize }}>
      <Procedural3DScene
        shape="smartphone"
        color={String(event.parameters.accent_color || "#38bdf8")}
        materialPreset="metallic"
        animation="flip_reveal"
        frame={frame}
        fps={fps}
        width={boxSize}
        height={boxSize}
      />
    </div>
  );
};

export default PhoneMockupEffect;
