export interface EventPosition {
  anchor: string;
  x_norm: number;
  y_norm: number;
  scale: number;
  rotation_deg: number;
}

export interface CompositionEvent {
  event_id: string;
  effect_id: string;
  track: string;
  start_sec: number;
  end_sec: number;
  position: EventPosition;
  parameters: Record<string, unknown>;
  justification?: string;
}

export interface CompositionDocument {
  schema_version: string;
  project_id: string;
  composition_version: number;
  fps: number;
  resolution: { width: number; height: number };
  events: CompositionEvent[];
}

export interface WordTimestamp {
  id: string;
  text: string;
  start_sec: number;
  end_sec: number;
}

export interface StitchedTranscript {
  clips?: Array<{ words: WordTimestamp[] }>;
}

export interface OverlayCompositionProps {
  composition: CompositionDocument;
  visualAnalysis?: Record<string, unknown> | null;
  stitchedTranscript?: StitchedTranscript | null;
}

export interface EffectComponentProps {
  event: CompositionEvent;
  frame: number;
  durationInFrames: number;
  fps: number;
  width: number;
  height: number;
  globalTimeSec: number;
  stitchedTranscript?: StitchedTranscript | null;
}
