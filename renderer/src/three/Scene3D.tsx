import React from "react";
import { ThreeCanvas } from "@remotion/three";
import { interpolate, spring } from "remotion";

export type Primitive3DShape =
  | "cube"
  | "sphere"
  | "coin"
  | "torus"
  | "smartphone"
  | "rounded_card"
  | "bar_chart_3d"
  | "arrow_3d";

export type MaterialPreset = "matte" | "metallic" | "frosted_glass" | "holographic" | "emissive_neon";

export interface Procedural3DProps {
  shape: Primitive3DShape;
  color?: string;
  materialPreset?: MaterialPreset;
  animation?: "orbit" | "float_bob" | "pop_in_spring" | "flip_reveal" | "spin_y";
  frame: number;
  fps: number;
  width: number;
  height: number;
  scale?: number;
}

function MaterialNode({ color = "#6366f1", preset = "metallic" }: { color?: string; preset?: MaterialPreset }) {
  if (preset === "frosted_glass") {
    return (
      <meshPhysicalMaterial
        color={color}
        transparent
        opacity={0.72}
        roughness={0.18}
        metalness={0.1}
        clearcoat={1}
      />
    );
  }
  if (preset === "emissive_neon") {
    return <meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.2} roughness={0.25} />;
  }
  if (preset === "holographic") {
    return <meshPhysicalMaterial color={color} metalness={0.85} roughness={0.12} iridescence={1.0} />;
  }
  if (preset === "matte") {
    return <meshStandardMaterial color={color} metalness={0.05} roughness={0.85} />;
  }
  return <meshStandardMaterial color={color} metalness={0.78} roughness={0.22} />;
}

function ShapeMesh({
  shape,
  color,
  preset,
}: {
  shape: Primitive3DShape;
  color: string;
  preset: MaterialPreset;
}) {
  switch (shape) {
    case "sphere":
      return (
        <mesh>
          <sphereGeometry args={[1.15, 48, 48]} />
          <MaterialNode color={color} preset={preset} />
        </mesh>
      );
    case "coin":
      return (
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[1.2, 1.2, 0.22, 48]} />
          <MaterialNode color={color} preset={preset} />
        </mesh>
      );
    case "torus":
      return (
        <mesh>
          <torusGeometry args={[1.0, 0.34, 24, 64]} />
          <MaterialNode color={color} preset={preset} />
        </mesh>
      );
    case "smartphone":
      return (
        <group>
          <mesh>
            <boxGeometry args={[1.35, 2.65, 0.14]} />
            <meshStandardMaterial color="#0f172a" metalness={0.85} roughness={0.2} />
          </mesh>
          <mesh position={[0, 0, 0.08]}>
            <planeGeometry args={[1.2, 2.45]} />
            <MaterialNode color={color} preset="emissive_neon" />
          </mesh>
        </group>
      );
    case "rounded_card":
      return (
        <mesh>
          <boxGeometry args={[2.2, 1.35, 0.1]} />
          <MaterialNode color={color} preset={preset} />
        </mesh>
      );
    case "bar_chart_3d":
      return (
        <group position={[-0.9, -0.7, 0]}>
          {[0.8, 1.4, 2.1, 2.7].map((h, i) => (
            <mesh key={i} position={[i * 0.6, h / 2, 0]}>
              <boxGeometry args={[0.42, h, 0.42]} />
              <MaterialNode color={color} preset={preset} />
            </mesh>
          ))}
        </group>
      );
    case "arrow_3d":
      return (
        <group rotation={[0, 0, -Math.PI / 4]}>
          <mesh position={[0, -0.45, 0]}>
            <cylinderGeometry args={[0.24, 0.24, 1.3, 24]} />
            <MaterialNode color={color} preset={preset} />
          </mesh>
          <mesh position={[0, 0.55, 0]}>
            <coneGeometry args={[0.6, 0.9, 24]} />
            <MaterialNode color={color} preset={preset} />
          </mesh>
        </group>
      );
    case "cube":
    default:
      return (
        <mesh>
          <boxGeometry args={[1.55, 1.55, 1.55]} />
          <MaterialNode color={color} preset={preset} />
        </mesh>
      );
  }
}

export const Procedural3DScene: React.FC<Procedural3DProps> = ({
  shape,
  color = "#6366f1",
  materialPreset = "metallic",
  animation = "float_bob",
  frame,
  fps,
  width,
  height,
  scale = 1,
}) => {
  const t = frame / Math.max(1, fps);
  const pop = spring({ frame, fps, config: { damping: 12, stiffness: 120 } });

  let posX = 0;
  let posY = Math.sin(t * 2.4) * 0.18;
  let posZ = 0;
  let rotX = 0.25;
  let rotY = t * 1.15;
  let effScale = scale * pop;

  if (animation === "orbit") {
    posX = Math.cos(t * 2.1) * 1.35;
    posZ = Math.sin(t * 2.1) * 0.9;
    rotY = -t * 2.1;
  } else if (animation === "flip_reveal") {
    rotY = interpolate(frame, [0, 20], [Math.PI, 0.18], { extrapolateRight: "clamp" });
  } else if (animation === "spin_y") {
    rotY = t * 2.6;
  } else if (animation === "pop_in_spring") {
    effScale = scale * pop;
    rotY = Math.sin(t * 1.5) * 0.35;
  }

  return (
    <ThreeCanvas width={width} height={height} camera={{ position: [0, 0.4, 5.2], fov: 42 }}>
      <ambientLight intensity={0.75} />
      <directionalLight position={[4, 6, 5]} intensity={1.8} />
      <pointLight position={[-4, -2, 3]} intensity={1.1} color="#38bdf8" />
      <group position={[posX, posY, posZ]} rotation={[rotX, rotY, 0]} scale={[effScale, effScale, effScale]}>
        <ShapeMesh shape={shape} color={color} preset={materialPreset} />
      </group>
    </ThreeCanvas>
  );
};
