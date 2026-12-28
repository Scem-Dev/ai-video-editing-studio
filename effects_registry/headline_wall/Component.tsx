import React from "react";
import { Catalog3DEffectView } from "@renderer/three/Catalog3DComponents";
import type { EffectComponentProps } from "@renderer/types";

export const EffectComponent: React.FC<EffectComponentProps> = (props) => (
  <Catalog3DEffectView {...props} variant="headline_wall" />
);

export default EffectComponent;
