import React from "react";
import { anchorStyle } from "@renderer/primitives/MotionPrimitives";
import { Procedural3DScene, type MaterialPreset, type Primitive3DShape } from "@renderer/three/Scene3D";
import type { EffectComponentProps } from "@renderer/types";

export const OrbitEffect: React.FC<EffectComponentProps> = ({ event, frame, fps, width, height }) => {
  const boxSize = Math.round(Math.min(width, height) * 0.44);
  return (
    <div style={{ ...anchorStyle(event.position, width, height), width: boxSize, height: boxSize }}>
      <Procedural3DScene
        shape={(event.parameters.shape as Primitive3DShape) || "rounded_card"}
        color={String(event.parameters.color || "#818cf8")}
        materialPreset={(event.parameters.material_preset as MaterialPreset) || "holographic"}
        animation="orbit"
        frame={frame}
        fps={fps}
        width={boxSize}
        height={boxSize}
      />
    </div>
  );
};

export default OrbitEffect;
