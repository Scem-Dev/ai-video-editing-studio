import { z } from "zod";

export const StyleProfileSchema = z.enum([
  "auto",
  "bento_explainer",
  "viral_retention",
  "commercial_matting",
  "lifestyle_vlog",
]);
export type StyleProfile = z.infer<typeof StyleProfileSchema>;

export const SubtitleModeSchema = z.enum(["english_clause", "spoken_phonetic"]);
export type SubtitleMode = z.infer<typeof SubtitleModeSchema>;

export const EditingIntensitySchema = z.enum(["low", "medium", "high"]);
export type EditingIntensity = z.infer<typeof EditingIntensitySchema>;

export const VisualStyleModeSchema = z.enum([
  "ai_all_combined",
  "simple_clean",
  "fancy_colorful",
  "eclipse_poster",
  "agency_pro",
  "lightbox_editorial",
  "vlog_cinematic",
  "amethyst_glass",
  "gym_hype",
]);
export type VisualStyleMode = z.infer<typeof VisualStyleModeSchema>;

export const AudioEnhancePresetSchema = z.enum([
  "off",
  "studio_light",
  "stage_mic_hall",
  "expo_crowd_isolate",
  "agency_broadcast",
]);
export type AudioEnhancePreset = z.infer<typeof AudioEnhancePresetSchema>;

export const ColorPaletteItemSchema = z.object({
  id: z.string(),
  name: z.string(),
  category: z.string(),
  themes: z.array(z.string()).default([]),
  surface_dark_hex: z.string(),
  primary_hex: z.string(),
  secondary_hex: z.string(),
  accent_hex: z.string(),
  highlight_hex: z.string(),
  surface_light_hex: z.string(),
  colors: z.array(z.string()),
  source: z.string().default("colorhunt.co"),
});
export type ColorPaletteItem = z.infer<typeof ColorPaletteItemSchema>;

export const ColorPalettesResponseSchema = z.object({
  count: z.number(),
  max_per_round_auto: z.number().default(2),
  categories: z.array(z.string()).default([]),
  palettes: z.array(ColorPaletteItemSchema).default([]),
  recent_history: z.array(z.string()).default([]),
});
export type ColorPalettesResponse = z.infer<typeof ColorPalettesResponseSchema>;

export const MediaRoleSchema = z.enum(["raw_video", "external_audio", "user_b_roll", "cutaway_library"]);
export type MediaRole = z.infer<typeof MediaRoleSchema>;

export const MediaAssetSchema = z.object({
  id: z.string(),
  project_id: z.string(),
  role: MediaRoleSchema,
  filename: z.string(),
  original_path: z.string(),
  original_url: z.string().nullable().optional(),
  proxy_path: z.string().nullable().optional(),
  synced_path: z.string().nullable().optional(),
  proxy_url: z.string().nullable().optional(),
  synced_url: z.string().nullable().optional(),
  duration_sec: z.number().nullable().optional(),
  width: z.number().nullable().optional(),
  height: z.number().nullable().optional(),
  fps: z.number().nullable().optional(),
  sample_rate: z.number().nullable().optional(),
  channels: z.number().nullable().optional(),
  has_audio: z.boolean().default(false),
  sync_offset_ms: z.number().nullable().optional(),
  sync_confidence: z.number().nullable().optional(),
  order_index: z.number().default(0),
  created_at: z.string(),
});

export const ArtifactVersionSchema = z.object({
  id: z.string(),
  project_id: z.string(),
  artifact_type: z.string(),
  version: z.number(),
  file_path: z.string(),
  parent_version: z.number().nullable().optional(),
  created_at: z.string(),
});

export const StudioOptionsSchema = z.object({
  master_quality: z.enum(["720p", "1080p", "4k"]).default("1080p"),
  auto_render_high_quality: z.boolean().default(false),
  force_vertical_9_16: z.boolean().default(true),
  pacing_speed: z.number().default(1.06),
  max_shorts_limit: z.string().default("auto"),
  enable_veo_broll: z.boolean().default(false),
  enable_split_screen_hook: z.boolean().default(false),
  enable_story_breather_pauses: z.boolean().default(false),
  enable_follow_cta: z.boolean().default(true),
  follow_handle: z.string().default(""),
  enable_visual_qa: z.boolean().default(true),
  export_davinci_package: z.boolean().default(false),
  subtitle_style_override: z
    .enum(["auto", "cinematic_dual_font", "cinematic_two_line", "cinematic_word_highlight"])
    .default("auto"),
  single_stitched_aroll: z.boolean().default(false),
  transcribe_mode: z.enum(["auto", "gemini", "whisper"]).default("auto"),
});
export type StudioOptions = z.infer<typeof StudioOptionsSchema>;

export const ProjectSchema = z.object({
  id: z.string(),
  name: z.string(),
  audio_mode: z.enum(["embedded", "external"]),
  style_profile: StyleProfileSchema.default("auto"),
  subtitles_enabled: z.boolean().default(true),
  subtitle_mode: SubtitleModeSchema.default("english_clause"),
  editing_intensity: EditingIntensitySchema.default("medium"),
  visual_style_mode: VisualStyleModeSchema.default("ai_all_combined"),
  color_palette_id: z.string().default("auto"),
  workspace_dir: z.string().nullable().optional(),
  workspace_volume_serial: z.string().nullable().optional(),
  workspace_volume_label: z.string().nullable().optional(),
  storage_available: z.boolean().default(true),
  original_footage_folder: z.string().nullable().optional(),
  broll_folder_path: z.string().nullable().optional(),
  comedy_memes_folder_path: z.string().nullable().optional(),
  faces_folder_path: z.string().nullable().optional(),
  brand_profile_id: z.string().nullable().optional(),
  company_name: z.string().nullable().optional(),
  speaker_name: z.string().nullable().optional(),
  business_vertical: z.string().nullable().optional(),
  social_handle: z.string().nullable().optional(),
  key_terms: z.string().nullable().optional(),
  audio_enhance_preset: AudioEnhancePresetSchema.default("stage_mic_hall"),
  allow_paid_ai_broll: z.boolean().default(false),
  pause_trim_sec: z.number().default(0.55),
  storage_free_gb: z.number().nullable().optional(),
  on_system_drive: z.boolean().default(false),
  active_master_cut_version: z.number().nullable().optional(),
  active_short_id: z.string().nullable().optional(),
  selected_short_ids: z.array(z.string()).default([]),
  studio_options: StudioOptionsSchema.default({}),
  current_stage: z.number(),
  status: z.string(),
  created_at: z.string(),
  updated_at: z.string(),
  assets: z.array(MediaAssetSchema).default([]),
  artifacts: z.array(ArtifactVersionSchema).default([]),
});

export const ReconnectDrivesResponseSchema = z.object({
  checked_projects: z.number(),
  remapped_projects: z.array(z.record(z.unknown())).default([]),
  reconnected_projects: z.array(z.record(z.unknown())).default([]),
  discovered_projects: z.array(z.record(z.unknown())).default([]),
  offline_projects: z.array(z.record(z.unknown())).default([]),
  brands_remapped: z.number().default(0),
  scanned_drives: z
    .array(
      z.object({
        drive_letter: z.string(),
        volume_label: z.string().nullable().optional(),
        volume_serial: z.string().nullable().optional(),
        drive_type: z.string().default("fixed"),
      })
    )
    .default([]),
});
export type ReconnectDrivesResponse = z.infer<typeof ReconnectDrivesResponseSchema>;

export const JobEtaSchema = z.object({
  estimated_remaining_sec: z.number().nullable().optional(),
  estimated_total_sec: z.number().nullable().optional(),
  elapsed_sec: z.number().default(0),
  confidence: z.enum(["learning", "medium", "high"]).default("learning"),
  source: z.enum(["history", "blended", "hardware_prior", "live"]).default("hardware_prior"),
  sample_count: z.number().default(0),
  current_stage_key: z.string().nullable().optional(),
  hardware_tier: z.string().default("medium"),
});

export const JobSchema = z.object({
  id: z.string(),
  project_id: z.string(),
  job_type: z.string(),
  status: z.enum(["queued", "running", "completed", "failed", "cancelled", "interrupted"]),
  progress: z.number().min(0).max(1),
  message: z.string(),
  result: z.record(z.unknown()).nullable().optional(),
  error: z.string().nullable().optional(),
  eta: JobEtaSchema.nullable().optional(),
  created_at: z.string().optional(),
  updated_at: z.string().optional(),
});

export const HardwareProfileSchema = z.object({
  cpu_count: z.number(),
  total_ram_gb: z.number(),
  gpu_vendor: z.enum(["nvidia", "amd", "intel", "none"]).default("none"),
  gpu_name: z.string().nullable().optional(),
  gpu_vram_gb: z.number().nullable().optional(),
  nvenc_available: z.boolean().default(false),
  cuda_available: z.boolean().default(false),
  video_encoder: z.enum(["h264_nvenc", "libx264"]).default("libx264"),
  whisper_device: z.enum(["cuda", "cpu"]).default("cpu"),
  whisper_compute_type: z.string().default("int8"),
  whisper_cpu_threads: z.number().default(4),
  remotion_concurrency: z.number().default(1),
  remotion_gl: z.string().nullable().optional(),
  clip_intel_workers: z.number().default(2),
  performance_tier: z.enum(["compact", "medium", "high"]).default("medium"),
  gpu_tier: z.enum(["cpu_only", "gpu_8gb", "gpu_16gb", "gpu_24gb_plus"]).default("cpu_only"),
  vram_mode: z.enum(["cpu", "staged", "resident"]).default("cpu"),
  ollama_installed: z.boolean().default(false),
  ollama_running: z.boolean().default(false),
  ollama_models: z.array(z.string()).default([]),
  recommended_local_llm: z.string().nullable().optional(),
  active_local_llm: z.string().nullable().optional(),
  active_local_vision_llm: z.string().nullable().optional(),
  local_llm_context_len: z.number().default(8192),
  onnx_providers: z.array(z.string()).default([]),
  onnx_gpu_available: z.boolean().default(false),
  matting_backend: z.enum(["onnx_cuda", "onnx_dml", "onnx_cpu", "grabcut"]).default("grabcut"),
  supports_3d_shaders: z.boolean().default(false),
  supports_local_generative: z.boolean().default(false),
  creative_engine_mode: z.enum(["cloud_only", "hybrid_local_gpu", "workstation_max"]).default("cloud_only"),
  batch_render_workers: z.number().default(1),
});

export const VramSchedulerSnapshotSchema = z.object({
  active_stage: z.string().default("idle"),
  vram_mode: z.string().default("cpu"),
  evictions_count: z.number().default(0),
  last_evicted_stage: z.string().nullable().optional(),
  active_ollama_model: z.string().nullable().optional(),
});

export const LocalLlmInstallPlanSchema = z.object({
  eligible: z.boolean().default(false),
  already_ready: z.boolean().default(false),
  needs_ollama_install: z.boolean().default(false),
  needs_daemon_start: z.boolean().default(false),
  needs_model_pull: z.boolean().default(false),
  target_model: z.string().nullable().optional(),
  estimated_download_gb: z.number().default(0),
  required_free_disk_gb: z.number().default(0),
  available_free_disk_gb: z.number().default(0),
  models_drive: z.string().default(""),
  gpu_tier: z.string().default("cpu_only"),
  reason: z.string().default(""),
});

export const LocalLlmInstallStatusSchema = z.object({
  state: z.string().default("idle"),
  progress_pct: z.number().default(0),
  message: z.string().default("Idle"),
  target_model: z.string().nullable().optional(),
  downloaded_mb: z.number().default(0),
  total_mb: z.number().default(0),
  error: z.string().nullable().optional(),
  updated_at: z.number().default(0),
  plan: LocalLlmInstallPlanSchema.optional(),
});
export type LocalLlmInstallStatus = z.infer<typeof LocalLlmInstallStatusSchema>;

export const HardwareAutoSetupResponseSchema = z.object({
  updated_at: z.string(),
  hardware: HardwareProfileSchema,
  vram_scheduler: VramSchedulerSnapshotSchema.optional(),
  local_llm_install: LocalLlmInstallStatusSchema.optional(),
  actions_taken: z.array(z.string()).default([]),
  recommendations: z.array(z.string()).default([]),
});
export type HardwareAutoSetupResponse = z.infer<typeof HardwareAutoSetupResponseSchema>;

export const TrendSkillItemSchema = z.object({
  effect_id: z.string(),
  name: z.string(),
  niche: z.string().default("auto"),
  engine: z.string().default("remotion_2d"),
  layout_archetype: z.string().default("liquid_glass_morph"),
  accent_hex: z.string().default("#38bdf8"),
  secondary_hex: z.string().default("#a855f7"),
  trend_source_note: z.string().default(""),
  ai_source: z.string().default("curated_ig_trends"),
  verification_checks: z.array(z.string()).default([]),
  created_at: z.string().optional(),
  preview_gif_url: z.string().optional(),
});
export type TrendSkillItem = z.infer<typeof TrendSkillItemSchema>;

export const TrendForgeOverviewSchema = z.object({
  total_effects: z.number().default(0),
  trend_skills: z.array(TrendSkillItemSchema).default([]),
  curated_trend_seeds: z
    .array(
      z.object({
        seed_id: z.string(),
        trend_title: z.string(),
        niche: z.string(),
        layout_archetype: z.string(),
        accent_hex: z.string(),
        trend_source_note: z.string(),
      })
    )
    .default([]),
  aesthetic_dna_history: z
    .array(
      z.object({
        timestamp: z.string().optional(),
        project_id: z.string().optional(),
        video_title: z.string().optional(),
        dna_id: z.string(),
        display_name: z.string(),
        accent_hex: z.string().optional(),
        motion_feel: z.string().optional(),
      })
    )
    .default([]),
  creative_engine_mode: z.string().default("cloud_only"),
  active_local_llm: z.string().nullable().optional(),
  gpu_tier: z.string().default("cpu_only"),
});
export type TrendForgeOverview = z.infer<typeof TrendForgeOverviewSchema>;

export const AutoForgeTrendResponseSchema = z.object({
  ai_source: z.string(),
  forged: z.array(TrendSkillItemSchema).default([]),
  rejected: z.array(z.record(z.unknown())).default([]),
  remotion_registry_synced: z.boolean().default(false),
  total_registered_effects: z.number().default(0),
});
export type AutoForgeTrendResponse = z.infer<typeof AutoForgeTrendResponseSchema>;

export const ApiKeyAlertSchema = z.object({
  id: z.string(),
  severity: z.enum(["error", "warning", "info"]).default("error"),
  code: z.string(),
  title: z.string(),
  message: z.string(),
  key_slot: z.string().default("gemini_api_key"),
  model: z.string().nullable().optional(),
  timestamp: z.string().optional(),
  dismissed: z.boolean().default(false),
});
export type ApiKeyAlert = z.infer<typeof ApiKeyAlertSchema>;

export const ApiKeySlotSchema = z.object({
  configured: z.boolean().default(false),
  masked: z.string().nullable().optional(),
});

export const ApiKeyStatusSchema = z.object({
  status: z.enum(["ok", "configured", "missing", "error", "quota_warning"]).default("missing"),
  ai_provider: z.string().default("gemini"),
  env_file_exists: z.boolean().default(false),
  env_file_name: z.string().default(".env"),
  gemini_configured: z.boolean().default(false),
  gemini_key_mode: z.enum(["free_plus_paid", "single_key", "unconfigured"]).default("unconfigured"),
  keys: z.object({
    gemini_api_key: ApiKeySlotSchema,
    gemini_paid_api_key: ApiKeySlotSchema,
    pexels_api_key: ApiKeySlotSchema,
    pixabay_api_key: ApiKeySlotSchema,
  }),
  last_verified_ok: z.boolean().nullable().optional(),
  last_verified_at: z.string().nullable().optional(),
  last_success_at: z.string().nullable().optional(),
  last_error_at: z.string().nullable().optional(),
  active_alert: ApiKeyAlertSchema.nullable().optional(),
});
export type ApiKeyStatus = z.infer<typeof ApiKeyStatusSchema>;

export const ApiKeyVerifyResultSchema = z.object({
  ok: z.boolean(),
  code: z.string(),
  title: z.string().optional(),
  message: z.string(),
  sample_model: z.string().nullable().optional(),
  detail: z.string().optional(),
});

export const SaveApiKeysResponseSchema = z.object({
  saved: z.boolean(),
  verified: z.boolean().nullable().optional(),
  message: z.string(),
  verification_results: z.record(ApiKeyVerifyResultSchema).default({}),
  status: ApiKeyStatusSchema,
});
export type SaveApiKeysResponse = z.infer<typeof SaveApiKeysResponseSchema>;

export const TestApiKeysResponseSchema = z.object({
  ok: z.boolean(),
  message: z.string(),
  results: z.record(ApiKeyVerifyResultSchema).default({}),
  status: ApiKeyStatusSchema,
});
export type TestApiKeysResponse = z.infer<typeof TestApiKeysResponseSchema>;

export const HealthSchema = z.object({
  status: z.string(),
  ffmpeg: z.object({
    ffmpeg_ok: z.boolean(),
    ffprobe_ok: z.boolean(),
    ffmpeg_version: z.string().optional(),
    ffprobe_version: z.string().optional(),
  }),
  hardware: HardwareProfileSchema.optional(),
  vram_scheduler: VramSchedulerSnapshotSchema.optional(),
  local_llm_install: LocalLlmInstallStatusSchema.optional(),
  ai_provider: z.string(),
  hybrid_creative_mode: z.boolean().optional(),
  local_llm_enabled: z.boolean().optional(),
  gemini_configured: z.boolean(),
  gemini_key_mode: z.enum(["free_plus_paid", "single_key", "unconfigured"]).optional(),
  api_key_alert: ApiKeyAlertSchema.nullable().optional(),
  free_tier_cooldowns: z.record(z.number()).optional(),
});

export const WordTimestampSchema = z.object({
  id: z.string(),
  text: z.string(),
  start_sec: z.number(),
  end_sec: z.number(),
  confidence: z.number().default(1.0),
  speaker: z.string().nullable().optional(),
});

export const SilenceSpanSchema = z.object({
  start_sec: z.number(),
  end_sec: z.number(),
  duration_sec: z.number(),
});

export const TranslatedSegmentSpanSchema = z.object({
  start_sec: z.number(),
  end_sec: z.number(),
  text: z.string(),
  english_text: z.string().default(""),
});

export const ClipTranscriptSchema = z.object({
  asset_id: z.string(),
  duration_sec: z.number(),
  language: z.string().default("en"),
  english_translation: z.string().default(""),
  translated_segments: z.array(TranslatedSegmentSpanSchema).default([]),
  words: z.array(WordTimestampSchema).default([]),
  silences: z.array(SilenceSpanSchema).default([]),
});

export const TranscriptDocumentSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  clips: z.array(ClipTranscriptSchema).default([]),
});

export const TakeOptionSchema = z.object({
  take_id: z.string(),
  asset_id: z.string(),
  start_sec: z.number(),
  end_sec: z.number(),
  rank: z.number(),
  quality_score: z.number(),
  flags: z.array(z.string()).default([]),
  reason: z.string().default(""),
});

export const ScriptSegmentSchema = z.object({
  segment_id: z.string(),
  order: z.number(),
  take_group_id: z.string(),
  selected_take_id: z.string(),
  point_label: z.string().default(""),
  text: z.string(),
  english_translation: z.string().default(""),
  takes: z.array(TakeOptionSchema),
  included: z.boolean().default(true),
});

export const ScriptProposalSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  transcript_version: z.number(),
  detected_languages: z.array(z.string()).default([]),
  key_points_covered: z.array(z.string()).default([]),
  cut_padding_preset: z.enum(["tight", "natural", "custom"]).default("tight"),
  cut_padding_ms: z.number().default(50),
  segments: z.array(ScriptSegmentSchema).default([]),
});

export const ApprovedScriptSchema = ScriptProposalSchema.extend({
  approved_by_user: z.boolean().default(true),
  denoise_enabled: z.boolean().default(true),
  crossfade_ms: z.number().default(20),
  target_lufs: z.number().default(-14.0),
  remove_pauses_over_sec: z.number().nullable().optional(),
  remove_filler_words: z.boolean().default(true),
  excluded_word_ids: z.array(z.string()).default([]),
});

export const PlannedShortSchema = z.object({
  short_id: z.string(),
  title: z.string(),
  duration_tier: z.enum(["1_min", "1_5_min", "2_min", "3_min"]).default("1_min"),
  tier_max_sec: z.number().default(60),
  hook_line: z.string(),
  opening_setup: z.string().default(""),
  middle_story: z.string().default(""),
  closing_payoff: z.string().default(""),
  story_arc_summary: z.string().default(""),
  topic_summary: z.string().default(""),
  key_points_covered: z.array(z.string()).default([]),
  estimated_duration_sec: z.number(),
  retention_score: z.number().default(8.5),
  completeness_score: z.number().default(9.0),
  has_complete_arc: z.boolean().default(true),
  // Cold-Viewer Clarity & Autonomous Context-Bridging Strategy
  cold_viewer_clarity_score: z.number().default(8.5),
  missing_context_facts: z.array(z.string()).default([]),
  context_strategy: z
    .enum([
      "native_clear",
      "anchor_clip_prepend",
      "context_banner_only",
      "anchor_plus_banner",
      "voiceover_bridge_plus_banner",
    ])
    .default("native_clear"),
  context_strategy_rationale: z.string().default(""),
  opening_context_location: z.string().default(""),
  opening_context_headline: z.string().default(""),
  opening_context_question: z.string().default(""),
  anchor_clip_prepended: z.boolean().default(false),
  voiceover_bridge_script_spoken: z.string().default(""),
  voiceover_bridge_script_en: z.string().default(""),
  voiceover_bridge_audio_path: z.string().nullable().optional(),
  voiceover_bridge_source: z
    .enum(["none", "gemini_cloned_tts", "gemini_prebuilt_tts", "browser_mic"])
    .default("none"),
  series_label: z.string().default(""),
  segments: z.array(ScriptSegmentSchema),
});

export const VoiceProfileSchema = z.object({
  profile_id: z.string(),
  display_name: z.string(),
  language_code: z.string().default("ta-IN"),
  model: z.string().default("gemini-3.8-flash-tts"),
  gemini_voice_id: z.string(),
  stored_remotely: z.boolean().default(true),
  source_project_id: z.string().nullable().optional(),
  created_at: z.string().optional(),
});
export type VoiceProfile = z.infer<typeof VoiceProfileSchema>;

export const VoiceProfilesResponseSchema = z.object({
  detected_language_code: z.string().default("ta-IN"),
  tts_model: z.string().default("gemini-3.8-flash-tts"),
  estimated_cost_per_3s_inr: z.number().default(0.07),
  consent_phrases: z.record(z.string()).default({}),
  profiles: z.array(VoiceProfileSchema).default([]),
});
export type VoiceProfilesResponse = z.infer<typeof VoiceProfilesResponseSchema>;

export const VoiceoverBridgeResultSchema = z.object({
  shorts_plan_version: z.number(),
  short_id: z.string(),
  audio_url: z.string().nullable().optional(),
  duration_sec: z.number(),
  source: z.string(),
  voice_label: z.string().optional(),
  model: z.string().optional(),
  language_code: z.string().optional(),
});
export type VoiceoverBridgeResult = z.infer<typeof VoiceoverBridgeResultSchema>;

export const ShortsPlanSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  transcript_version: z.number(),
  target_short_count: z.number().default(0),
  multi_tier_auto: z.boolean().default(true),
  max_duration_sec: z.number(),
  total_raw_speech_sec: z.number().default(0),
  planning_notes: z.string().default(""),
  shorts: z.array(PlannedShortSchema).default([]),
});

export const StitchedShortStatusSchema = z.object({
  short_id: z.string(),
  title: z.string(),
  is_active: z.boolean().default(false),
  master_cut_version: z.number().nullable().optional(),
  stitched_duration_sec: z.number().nullable().optional(),
  measured_lufs: z.number().nullable().optional(),
  a_roll_url: z.string().nullable().optional(),
  a_roll_proxy_url: z.string().nullable().optional(),
  a_roll_download_url: z.string().nullable().optional(),
  stage_progress: z.enum(["planned", "stitched", "storyboarded", "composed", "rendered"]).default("planned"),
  storyboard_version: z.number().nullable().optional(),
  composition_version: z.number().nullable().optional(),
  final_rendered_url: z.string().nullable().optional(),
  final_download_url: z.string().nullable().optional(),
});

export const ShortsPlanResponseSchema = z.object({
  version: z.number(),
  artifact_id: z.string(),
  active_short_id: z.string().nullable().optional(),
  active_master_cut_version: z.number().nullable().optional(),
  plan: ShortsPlanSchema,
  stitched_shorts: z.array(StitchedShortStatusSchema).default([]),
});

export const EDLClipSchema = z.object({
  cut_id: z.string(),
  segment_id: z.string(),
  source_asset_id: z.string(),
  source_in_sec: z.number(),
  source_out_sec: z.number(),
  timeline_in_sec: z.number(),
  timeline_out_sec: z.number(),
});

export const MasterCutEDLSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  approved_script_version: z.number(),
  fps: z.number(),
  resolution: z.object({ width: z.number(), height: z.number() }),
  audio_settings: z.object({
    crossfade_ms: z.number(),
    target_lufs: z.number(),
    true_peak_db: z.number(),
    denoise_enabled: z.boolean(),
  }),
  clips: z.array(EDLClipSchema),
  total_duration_sec: z.number(),
});

export const SafeZoneScoreSchema = z.object({
  zone: z.string(),
  score: z.number(),
  anchor_x_norm: z.number(),
  anchor_y_norm: z.number(),
});

export const FrameVisualTelemetrySchema = z.object({
  timestamp_sec: z.number(),
  face_box_norm: z.array(z.number()).nullable().optional(),
  eye_line_y_norm: z.number().nullable().optional(),
  subject_box_norm: z.array(z.number()).nullable().optional(),
  subject_center_norm: z.array(z.number()).default([0.5, 0.5]),
  framing: z.string().default("medium_closeup"),
  motion_energy: z.number().default(0),
  dominant_colors: z.array(z.string()).default([]),
  safe_zones: z.array(SafeZoneScoreSchema).default([]),
});

export const VisualAnalysisSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  a_roll_version: z.number(),
  sample_fps: z.number(),
  width: z.number(),
  height: z.number(),
  duration_sec: z.number(),
  has_subject_mask: z.boolean().default(false),
  frames: z.array(FrameVisualTelemetrySchema).default([]),
});

export const EffectManifestSchema = z.object({
  id: z.string(),
  version: z.string(),
  name: z.string(),
  category: z.string(),
  engine: z.string(),
  default_track: z.string(),
  ai_summary: z.string(),
  ai_usage_guidelines: z.string(),
  tags: z.array(z.string()).default([]),
  recommended_sfx: z.array(z.string()).default([]),
  parameters_schema: z.record(z.unknown()).default({}),
  preview_metadata: z.object({ accent_color: z.string(), icon: z.string() }).optional(),
});

export const EffectsCatalogResponseSchema = z.object({
  count: z.number(),
  categories: z.array(z.string()),
  effects: z.array(EffectManifestSchema),
});

export const PlannedEffectSpecSchema = z.object({
  effect_id: z.string(),
  trigger_word: z.string().nullable().optional(),
  anticipation_ms: z.number().default(0),
  placement: z.string().default("auto_safe_zone"),
  on_screen_text: z.string().default(""),
  animation_description: z.string().default(""),
  ai_image_prompt: z.string().default(""),
  intent_note: z.string().default(""),
});

export const StoryboardBeatSchema = z.object({
  beat_id: z.string(),
  start_sec: z.number(),
  end_sec: z.number(),
  spoken_text: z.string(),
  english_summary: z.string().default(""),
  caption_keywords: z.string().default(""),
  upcoming_cue: z.string().default(""),
  framing: z.string().default("medium_closeup"),
  best_safe_zone: z.string().default("right_third"),
  energy_level: z.enum(["low", "medium", "high"]).default("medium"),
  creative_intent: z.string(),
  planned_effects: z.array(PlannedEffectSpecSchema).default([]),
  planned_sfx: z.array(z.string()).default([]),
  music_mood: z.string().default("minimal_pulse"),
  keyframe_path: z.string().nullable().optional(),
  keyframe_url: z.string().nullable().optional(),
  preview_image_path: z.string().nullable().optional(),
  preview_image_url: z.string().nullable().optional(),
  motion_preview_paths: z.array(z.string()).default([]),
  motion_preview_urls: z.array(z.string()).default([]),
});

export const StoryboardDocumentSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  master_cut_version: z.number(),
  visual_analysis_version: z.number().nullable().optional(),
  beats: z.array(StoryboardBeatSchema).default([]),
});

export const CompositionEventSchema = z.object({
  event_id: z.string(),
  effect_id: z.string(),
  track: z.string(),
  start_sec: z.number(),
  end_sec: z.number(),
  position: z.object({
    anchor: z.string().default("center"),
    x_norm: z.number().default(0.5),
    y_norm: z.number().default(0.5),
    scale: z.number().default(1.0),
    rotation_deg: z.number().default(0.0),
  }),
  parameters: z.record(z.unknown()).default({}),
  justification: z.string().default(""),
});

export const CompositionDocumentSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  composition_version: z.number(),
  parent_version: z.number().nullable().optional(),
  master_cut_version: z.number(),
  storyboard_version: z.number().nullable().optional(),
  fps: z.number().default(30),
  resolution: z.object({ width: z.number(), height: z.number() }),
  audio_mix: z.object({
    music_track_id: z.string().nullable().optional(),
    music_base_db: z.number().default(-22),
    duck_under_speech_db: z.number().default(-10),
    duck_attack_ms: z.number().default(180),
    duck_release_ms: z.number().default(450),
    target_lufs: z.number().default(-14),
    sfx_events: z
      .array(
        z.object({
          sfx_id: z.string(),
          timestamp_sec: z.number(),
          gain_db: z.number().default(-6),
          linked_event_id: z.string().nullable().optional(),
        })
      )
      .default([]),
  }),
  events: z.array(CompositionEventSchema).default([]),
});

export const TranscriptResponseSchema = z.object({
  version: z.number(),
  artifact_id: z.string(),
  transcript: TranscriptDocumentSchema,
  transcripts_dir: z.string().nullable().optional(),
  full_transcript_txt_url: z.string().nullable().optional(),
  txt_files: z.array(z.string()).default([]),
});

export const APIUsageEntrySchema = z.object({
  timestamp: z.string(),
  project_id: z.string().nullable().optional(),
  stage: z.string(),
  model: z.string(),
  input_tokens: z.number().default(0),
  cached_input_tokens: z.number().default(0),
  output_tokens: z.number().default(0),
  thought_tokens: z.number().default(0),
  media_seconds: z.number().default(0),
  images_generated: z.number().default(0),
  cost_usd: z.number().default(0),
  cost_inr: z.number().default(0),
  cost_inr_with_gst: z.number().default(0),
  cached: z.boolean().default(false),
  saved_usd: z.number().default(0),
  estimated: z.boolean().default(false),
  note: z.string().default(""),
});

export const StageCostBreakdownSchema = z.object({
  stage: z.string(),
  calls: z.number().default(0),
  cached_hits: z.number().default(0),
  input_tokens: z.number().default(0),
  output_tokens: z.number().default(0),
  thought_tokens: z.number().default(0),
  images_generated: z.number().default(0),
  cost_usd: z.number().default(0),
  cost_inr: z.number().default(0),
  cost_inr_with_gst: z.number().default(0),
});

export const ModelCostBreakdownSchema = z.object({
  model: z.string(),
  calls: z.number().default(0),
  input_tokens: z.number().default(0),
  output_tokens: z.number().default(0),
  thought_tokens: z.number().default(0),
  images_generated: z.number().default(0),
  cost_usd: z.number().default(0),
  cost_inr: z.number().default(0),
  cost_inr_with_gst: z.number().default(0),
});

export const UsageSummarySchema = z.object({
  usd_to_inr_rate: z.number().default(87),
  gst_rate_pct: z.number().default(18),
  active_service_tier: z.string().default("flex"),
  allow_paid_ai_broll: z.boolean().default(false),
  project_spend_cap_inr: z.number().default(0),
  monthly_spend_cap_inr: z.number().default(0),
  monthly_total_inr_with_gst: z.number().default(0),
  total_usd: z.number().default(0),
  total_inr: z.number().default(0),
  total_inr_with_gst: z.number().default(0),
  total_thought_tokens: z.number().default(0),
  call_count: z.number().default(0),
  cached_hits_count: z.number().default(0),
  estimated_saved_usd: z.number().default(0),
  estimated_saved_inr: z.number().default(0),
  has_historical_estimates: z.boolean().default(false),
  project_id: z.string().nullable().optional(),
  project_total_usd: z.number().default(0),
  project_total_inr: z.number().default(0),
  project_total_inr_with_gst: z.number().default(0),
  project_thought_tokens: z.number().default(0),
  project_call_count: z.number().default(0),
  project_cached_hits_count: z.number().default(0),
  by_stage: z.array(StageCostBreakdownSchema).default([]),
  by_model: z.array(ModelCostBreakdownSchema).default([]),
  recent_calls: z.array(APIUsageEntrySchema).default([]),
});

export const ScriptProposalResponseSchema = z.object({
  version: z.number(),
  artifact_id: z.string(),
  proposal: ScriptProposalSchema,
});

export const ARollResponseSchema = z.object({
  version: z.number(),
  short_id: z.string().nullable().optional(),
  short_title: z.string().nullable().optional(),
  master_cut: MasterCutEDLSchema,
  stitched_transcript: TranscriptDocumentSchema.nullable().optional(),
  a_roll_url: z.string().nullable().optional(),
  a_roll_proxy_url: z.string().nullable().optional(),
  download_url: z.string().nullable().optional(),
  measured_lufs: z.number().nullable().optional(),
  measured_tp: z.number().nullable().optional(),
  raw_total_duration_sec: z.number(),
  stitched_duration_sec: z.number(),
  remove_pauses_over_sec: z.number().nullable().optional(),
  remove_filler_words: z.boolean().optional(),
});

export const VisionResponseSchema = z.object({
  version: z.number(),
  artifact_id: z.string(),
  visual_analysis: VisualAnalysisSchema,
});

export const StoryboardResponseSchema = z.object({
  version: z.number(),
  artifact_id: z.string(),
  storyboard: StoryboardDocumentSchema,
});

export const SelectedShortStoryboardItemSchema = z.object({
  short_id: z.string(),
  title: z.string(),
  master_cut_version: z.number(),
  version: z.number().nullable().optional(),
  storyboard: StoryboardDocumentSchema.nullable().optional(),
});

export const SelectedStoryboardsResponseSchema = z.object({
  items: z.array(SelectedShortStoryboardItemSchema).default([]),
});

export const CompositionResponseSchema = z.object({
  version: z.number(),
  artifact_id: z.string(),
  available_versions: z.array(z.number()).default([]),
  composition: CompositionDocumentSchema,
  rendered_url: z.string().nullable().optional(),
  rendered_proxy_url: z.string().nullable().optional(),
});

export const QAIssueSchema = z.object({
  issue_id: z.string(),
  timestamp_sec: z.number(),
  category: z.enum(["visual_obstruction", "timing_sync", "pacing_fatigue", "audio_balance"]),
  severity: z.enum(["critical", "major", "minor"]),
  description: z.string(),
});

export const JSONPatchOpSchema = z.object({
  op: z.enum(["add", "remove", "replace"]),
  path: z.string(),
  value: z.unknown().optional(),
});

export const QAPatchProposalSchema = z.object({
  patch_id: z.string(),
  issue_id: z.string(),
  reason: z.string(),
  operations: z.array(JSONPatchOpSchema),
});

export const QACritiqueReportSchema = z.object({
  schema_version: z.string().default("1.0"),
  project_id: z.string(),
  composition_version_reviewed: z.number(),
  iteration: z.number(),
  scores: z.object({
    visual_obstruction: z.number(),
    timing_sync: z.number(),
    pacing_fatigue: z.number(),
    audio_balance: z.number(),
    overall: z.number(),
  }),
  approved_as_is: z.boolean().default(false),
  summary: z.string().default(""),
  issues: z.array(QAIssueSchema).default([]),
  patches: z.array(QAPatchProposalSchema).default([]),
});

export const QAReportsResponseSchema = z.object({
  reports: z.array(z.object({ version: z.number(), report: QACritiqueReportSchema })).default([]),
  rendered_versions: z
    .array(
      z.object({
        composition_version: z.number(),
        rendered_url: z.string().nullable().optional(),
        rendered_proxy_url: z.string().nullable().optional(),
        event_count: z.number().nullable().optional(),
        final_path: z.string().nullable().optional(),
        final_mb: z.number().nullable().optional(),
        ai_check_path: z.string().nullable().optional(),
        ai_check_mb: z.number().nullable().optional(),
        render_quality: z.string().nullable().optional(),
        target_hq_quality: z.string().nullable().optional(),
        awaiting_hq_upgrade: z.boolean().optional(),
      })
    )
    .default([]),
  candidate_shorts: z
    .array(
      z.object({
        short_id: z.string(),
        title: z.string(),
        master_cut_version: z.number().optional(),
        is_active: z.boolean().default(false),
        composition_version: z.number(),
        rendered_proxy_url: z.string().nullable().optional(),
        final_path: z.string().nullable().optional(),
        final_mb: z.number().nullable().optional(),
        ai_check_path: z.string().nullable().optional(),
        ai_check_mb: z.number().nullable().optional(),
        render_quality: z.string().nullable().optional(),
        target_hq_quality: z.string().nullable().optional(),
        awaiting_hq_upgrade: z.boolean().optional(),
        latest_qa_score: z.number().nullable().optional(),
        latest_qa_issues_count: z.number().nullable().optional(),
      })
    )
    .default([]),
  viewed_short_id: z.string().nullable().optional(),
  viewed_short_title: z.string().nullable().optional(),
  export_folders: z
    .object({
      working_dir: z.string(),
      final_edited_folder: z.string(),
      ai_check_under_20mb_folder: z.string(),
      davinci_exports_folder: z.string(),
    })
    .nullable()
    .optional(),
});

export type QACritiqueReport = z.infer<typeof QACritiqueReportSchema>;
export type QAReportsResponse = z.infer<typeof QAReportsResponseSchema>;
export type PlannedShort = z.infer<typeof PlannedShortSchema>;
export type ShortsPlan = z.infer<typeof ShortsPlanSchema>;
export type StitchedShortStatus = z.infer<typeof StitchedShortStatusSchema>;
export type ShortsPlanResponse = z.infer<typeof ShortsPlanResponseSchema>;

export type MediaAsset = z.infer<typeof MediaAssetSchema>;
export type ArtifactVersion = z.infer<typeof ArtifactVersionSchema>;
export type Project = z.infer<typeof ProjectSchema>;
export type Job = z.infer<typeof JobSchema>;
export type HealthStatus = z.infer<typeof HealthSchema>;
export type TranscriptDocument = z.infer<typeof TranscriptDocumentSchema>;
export type TakeOption = z.infer<typeof TakeOptionSchema>;
export type ScriptSegment = z.infer<typeof ScriptSegmentSchema>;
export type ScriptProposal = z.infer<typeof ScriptProposalSchema>;
export type ApprovedScript = z.infer<typeof ApprovedScriptSchema>;
export type MasterCutEDL = z.infer<typeof MasterCutEDLSchema>;
export type ARollResponse = z.infer<typeof ARollResponseSchema>;
export type VisualAnalysis = z.infer<typeof VisualAnalysisSchema>;
export type EffectManifest = z.infer<typeof EffectManifestSchema>;
export type PlannedEffectSpec = z.infer<typeof PlannedEffectSpecSchema>;
export type StoryboardBeat = z.infer<typeof StoryboardBeatSchema>;
export type StoryboardDocument = z.infer<typeof StoryboardDocumentSchema>;
export type SelectedShortStoryboardItem = z.infer<typeof SelectedShortStoryboardItemSchema>;
export type CompositionEvent = z.infer<typeof CompositionEventSchema>;
export type CompositionDocument = z.infer<typeof CompositionDocumentSchema>;
export type CompositionResponse = z.infer<typeof CompositionResponseSchema>;
export type UsageSummary = z.infer<typeof UsageSummarySchema>;

export const ClipIntelligenceItemSchema = z.object({
  asset_id: z.string(),
  filename: z.string(),
  duration_sec: z.number(),
  total_frames_sampled: z.number().default(0),
  overall_lighting: z.string().default("balanced_studio"),
  overall_colors_hex: z.array(z.string()).default([]),
  primary_speaker_location: z.string().default("center"),
  average_eye_norm: z.array(z.number()).default([0.5, 0.34]),
  overall_visual_summary: z.string().default(""),
  report_txt_path: z.string().default(""),
  learned_facts: z
    .array(
      z.object({
        fact_id: z.string(),
        start_sec: z.number(),
        end_sec: z.number(),
        source_query: z.string(),
        finding: z.string(),
      })
    )
    .default([]),
});

export const ClipIntelligenceSummarySchema = z.object({
  project_id: z.string(),
  intel_folder: z.string(),
  master_index_txt_path: z.string(),
  clips: z.array(ClipIntelligenceItemSchema).default([]),
});
export type ClipIntelligenceSummary = z.infer<typeof ClipIntelligenceSummarySchema>;

export const ReferenceUploadResponseSchema = z.object({
  reference_id: z.string(),
  filename: z.string(),
  file_path: z.string(),
  mime_type: z.string(),
  preview_url: z.string().nullable().optional(),
});
export type ReferenceUploadResponse = z.infer<typeof ReferenceUploadResponseSchema>;

export const LearnedSkillsResponseSchema = z.object({
  auto_cleanup_idle_days: z.number().default(60),
  skills: z
    .array(
      z.object({
        effect_id: z.string(),
        name: z.string(),
        layout_archetype: z.string().optional(),
        accent_hex: z.string().optional(),
        idle_days: z.number().default(0),
        days_until_auto_remove: z.number().default(60),
        use_count: z.number().default(1),
      })
    )
    .default([]),
  preference_rules: z
    .array(
      z.object({
        id: z.string(),
        stage: z.string(),
        rule_text: z.string(),
      })
    )
    .default([]),
});
export type LearnedSkillsResponse = z.infer<typeof LearnedSkillsResponseSchema>;

export const StudioBillingSettingsSchema = z.object({
  service_tier: z.string().default("flex"),
  thinking_level: z.string().default("low"),
  allow_paid_ai_broll: z.boolean().default(false),
  project_spend_cap_inr: z.number().default(0),
  monthly_spend_cap_inr: z.number().default(0),
});
export type StudioBillingSettings = z.infer<typeof StudioBillingSettingsSchema>;

export const StageCostEstimateSchema = z.object({
  stage: z.string(),
  label: z.string(),
  model: z.string(),
  service_tier: z.string(),
  estimated_inr_with_gst: z.number(),
  is_free_local: z.boolean().default(false),
});
export type StageCostEstimate = z.infer<typeof StageCostEstimateSchema>;

export const BrandProfileSchema = z.object({
  brand_id: z.string(),
  name: z.string(),
  default_broll_folder: z.string().nullable().optional(),
  default_comedy_memes_folder: z.string().nullable().optional(),
  primary_hex: z.string().default("#6366f1"),
  accent_hex: z.string().default("#10b981"),
  font_style: z.string().default("modern_sans"),
  default_audio_preset: z.string().default("stage_mic_hall"),
  logo_path: z.string().nullable().optional(),
  rotation_window_videos: z.number().default(15),
});
export type BrandProfile = z.infer<typeof BrandProfileSchema>;

export const VaultClipItemSchema = z.object({
  clip_id: z.string(),
  filename: z.string(),
  file_path: z.string(),
  folder_category: z.string(),
  duration_sec: z.number().default(0),
  triage_bucket: z.string().default("dialogue_clip"),
  audio_profile: z.string().default("silent"),
  recommended_insert_mode: z.string().default("overlay_muted"),
  default_volume_db: z.number().default(-16),
  visual_summary: z.string().default(""),
  tags: z.array(z.string()).default([]),
  dialogue_text: z.string().default(""),
  english_meaning: z.string().default(""),
  media_url: z.string().nullable().optional(),
  thumbnail_url: z.string().nullable().optional(),
});
export type VaultClipItem = z.infer<typeof VaultClipItemSchema>;

export const FolderVaultSummarySchema = z.object({
  folder_path: z.string(),
  folder_category: z.string(),
  intel_dir: z.string(),
  total_clips: z.number().default(0),
  dialogue_count: z.number().default(0),
  pure_broll_count: z.number().default(0),
  comedy_meme_count: z.number().default(0),
  clips: z.array(VaultClipItemSchema).default([]),
});

export const FoldersCatalogResponseSchema = z.object({
  working: FolderVaultSummarySchema.nullable().optional(),
  broll: FolderVaultSummarySchema.nullable().optional(),
  comedy_memes: FolderVaultSummarySchema.nullable().optional(),
});
export type FoldersCatalogResponse = z.infer<typeof FoldersCatalogResponseSchema>;

export const EffectGalleryItemSchema = z.object({
  id: z.string(),
  name: z.string(),
  category: z.string(),
  track: z.string(),
  description: z.string().default(""),
  preview_gif_url: z.string(),
  is_blacklisted: z.boolean().default(false),
  is_cooling_down: z.boolean().default(false),
  usage_in_last_15: z.number().default(0),
  is_learned_skill: z.boolean().default(false),
});
export type EffectGalleryItem = z.infer<typeof EffectGalleryItemSchema>;

export const EffectGalleryResponseSchema = z.object({
  count: z.number().default(0),
  categories: z.array(z.string()).default([]),
  items: z.array(EffectGalleryItemSchema).default([]),
});
export type EffectGalleryResponse = z.infer<typeof EffectGalleryResponseSchema>;

export const FaceIdentityItemSchema = z.object({
  face_id: z.string(),
  filename: z.string(),
  file_path: z.string(),
  person_name: z.string().default(""),
  business_vertical: z.string().default(""),
  is_named: z.boolean().default(false),
  display_label: z.string().default(""),
  sample_source_clip: z.string().default(""),
  matched_clips_count: z.number().default(0),
  image_url: z.string(),
});
export type FaceIdentityItem = z.infer<typeof FaceIdentityItemSchema>;

export const ProjectFacesResponseSchema = z.object({
  faces_folder: z.string(),
  total_faces: z.number().default(0),
  named_faces: z.number().default(0),
  faces: z.array(FaceIdentityItemSchema).default([]),
});
export type ProjectFacesResponse = z.infer<typeof ProjectFacesResponseSchema>;
