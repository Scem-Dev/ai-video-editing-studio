import React from "react";
import { Catalog2DEffectView } from "@renderer/primitives/Catalog2DComponents";
import type { EffectComponentProps } from "@renderer/types";

export const EffectComponent: React.FC<EffectComponentProps> = (props) => (
  <Catalog2DEffectView {...props} variant="quote_card_cinematic" />
);

export default EffectComponent;
