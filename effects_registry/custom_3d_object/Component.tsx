import React from "react";
import { anchorStyle } from "@renderer/primitives/MotionPrimitives";
import { Procedural3DScene, type MaterialPreset, type Primitive3DShape } from "@renderer/three/Scene3D";
import type { EffectComponentProps } from "@renderer/types";

export const Custom3DObjectEffect: React.FC<EffectComponentProps> = ({ event, frame, fps, width, height }) => {
  const boxSize = Math.round(Math.min(width, height) * 0.42);
  const anim = (event.parameters.animation as "orbit" | "float_bob" | "pop_in_spring" | "flip_reveal" | "spin_y") || "spin_y";

  return (
    <div style={{ ...anchorStyle(event.position, width, height), width: boxSize, height: boxSize }}>
      <Procedural3DScene
        shape={(event.parameters.shape as Primitive3DShape) || "coin"}
        color={String(event.parameters.color || "#f59e0b")}
        materialPreset={(event.parameters.material_preset as MaterialPreset) || "metallic"}
        animation={anim}
        frame={frame}
        fps={fps}
        width={boxSize}
        height={boxSize}
      />
    </div>
  );
};

export default Custom3DObjectEffect;
