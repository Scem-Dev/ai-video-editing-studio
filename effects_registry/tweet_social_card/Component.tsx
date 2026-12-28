import React from "react";
import { Catalog2DEffectView } from "@renderer/primitives/Catalog2DComponents";
import type { EffectComponentProps } from "@renderer/types";

export const EffectComponent: React.FC<EffectComponentProps> = (props) => (
  <Catalog2DEffectView {...props} variant="tweet_social_card" />
);

export default EffectComponent;
