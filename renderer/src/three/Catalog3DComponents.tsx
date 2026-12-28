import React from "react";
import { ThreeCanvas } from "@remotion/three";
import { anchorStyle } from "../primitives/MotionPrimitives";
import type { EffectComponentProps } from "../types";

export const Catalog3DEffectView: React.FC<EffectComponentProps & { variant: string }> = ({
  variant,
  event,
  frame,
  fps,
  width,
  height,
}) => {
  const t = frame / Math.max(1, fps);
  const color = String(event.parameters.color || event.parameters.accent_color || "#6366f1");
  const isFullFrame = variant === "couch_wall" || variant === "ui_world" || variant === "rabbit_hole" || variant === "3d_perspective_grid";
  const boxW = isFullFrame ? width : Math.round(Math.min(width, height) * 0.52);
  const boxH = isFullFrame ? height : Math.round(Math.min(width, height) * 0.52);

  const renderScene = () => {
    if (variant === "couch_wall" || variant === "headline_wall") {
      return (
        <group rotation={[0.08, Math.sin(t * 0.8) * 0.25, 0]}>
          {[-2.2, 0, 2.2].map((x, ix) =>
            [-1.1, 1.1].map((y, iy) => (
              <mesh key={`${ix}_${iy}`} position={[x, y, -0.5]}>
                <boxGeometry args={[1.85, 0.92, 0.08]} />
                <meshStandardMaterial color={ix === 1 && iy === 1 ? color : "#1e293b"} metalness={0.5} roughness={0.3} />
              </mesh>
            ))
          )}
        </group>
      );
    }
    if (variant === "phone_fan") {
      return (
        <group rotation={[0.1, Math.sin(t * 1.1) * 0.35, 0]}>
          {[-1.5, 0, 1.5].map((x, i) => (
            <mesh key={i} position={[x, 0, -Math.abs(i - 1) * 0.5]} rotation={[0, (i - 1) * -0.35, 0]}>
              <boxGeometry args={[1.15, 2.25, 0.12]} />
              <meshStandardMaterial color={i === 1 ? color : "#0f172a"} metalness={0.8} roughness={0.2} />
            </mesh>
          ))}
        </group>
      );
    }
    if (variant === "rabbit_hole") {
      return (
        <group>
          {[0, 1, 2, 3, 4, 5].map((i) => {
            const z = ((t * 3.0 + i * 1.4) % 8.4) - 6.0;
            return (
              <mesh key={i} position={[0, 0, z]} rotation={[0, 0, i * 0.15 + t * 0.4]}>
                <torusGeometry args={[1.9, 0.07, 12, 4]} />
                <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.9} />
              </mesh>
            );
          })}
        </group>
      );
    }
    if (variant === "3d_globe_pin") {
      return (
        <group rotation={[0.2, t * 0.9, 0]}>
          <mesh>
            <sphereGeometry args={[1.45, 36, 36]} />
            <meshStandardMaterial color="#1d4ed8" wireframe />
          </mesh>
          <mesh position={[0, 1.6, 0]}>
            <coneGeometry args={[0.16, 0.42, 16]} />
            <meshStandardMaterial color={color} emissive={color} emissiveIntensity={1.0} />
          </mesh>
        </group>
      );
    }
    if (variant === "3d_book_flip") {
      return (
        <group rotation={[0.28, -0.3 + Math.sin(t * 1.2) * 0.35, 0]}>
          <mesh position={[-0.95, 0, 0]}>
            <boxGeometry args={[1.8, 2.3, 0.12]} />
            <meshStandardMaterial color="#0f172a" roughness={0.4} />
          </mesh>
          <mesh position={[0.95, 0, 0]} rotation={[0, -Math.min(Math.PI * 0.85, t * 1.4), 0]}>
            <boxGeometry args={[1.8, 2.3, 0.08]} />
            <meshStandardMaterial color={color} metalness={0.35} roughness={0.3} />
          </mesh>
        </group>
      );
    }
    if (variant === "3d_magnifying_glass") {
      return (
        <group position={[Math.sin(t * 1.8) * 0.6, Math.cos(t * 1.4) * 0.3, 0]} rotation={[0.1, 0.25, -0.4]}>
          <mesh>
            <torusGeometry args={[1.1, 0.14, 20, 48]} />
            <meshStandardMaterial color={color} metalness={0.85} roughness={0.18} />
          </mesh>
          <mesh position={[0, -1.75, 0]}>
            <cylinderGeometry args={[0.15, 0.18, 1.4, 20]} />
            <meshStandardMaterial color="#1e293b" metalness={0.7} roughness={0.3} />
          </mesh>
        </group>
      );
    }
    // ui_world, 3d_card_tilt, 3d_perspective_grid
    return (
      <group rotation={[0.22, Math.sin(t * 1.3) * 0.45, 0]}>
        <mesh>
          <boxGeometry args={[2.6, 1.55, 0.12]} />
          <meshPhysicalMaterial color={color} metalness={0.65} roughness={0.18} clearcoat={1} />
        </mesh>
        <mesh position={[0.9, -0.5, 0.45]}>
          <boxGeometry args={[1.4, 0.85, 0.08]} />
          <meshStandardMaterial color="#38bdf8" emissive="#38bdf8" emissiveIntensity={0.4} />
        </mesh>
      </group>
    );
  };

  return (
    <div style={isFullFrame ? { position: "absolute", inset: 0 } : { ...anchorStyle(event.position, width, height), width: boxW, height: boxH }}>
      <ThreeCanvas width={boxW} height={boxH} camera={{ position: [0, 0.3, 5.5], fov: 44 }}>
        <ambientLight intensity={0.8} />
        <directionalLight position={[4, 6, 5]} intensity={1.7} />
        <pointLight position={[-4, -3, 3]} intensity={1.1} color="#38bdf8" />
        {renderScene()}
      </ThreeCanvas>
    </div>
  );
};
