import { z } from "zod";
import {
  ARollResponseSchema,
  ApiKeyStatusSchema,
  AutoForgeTrendResponseSchema,
  BrandProfileSchema,
  ClipIntelligenceSummarySchema,
  ColorPalettesResponseSchema,
  CompositionResponseSchema,
  EffectGalleryResponseSchema,
  EffectsCatalogResponseSchema,
  FoldersCatalogResponseSchema,
  HardwareAutoSetupResponseSchema,
  HealthSchema,
  JobSchema,
  LearnedSkillsResponseSchema,
  LocalLlmInstallStatusSchema,
  MediaAssetSchema,
  ProjectFacesResponseSchema,
  ProjectSchema,
  QAReportsResponseSchema,
  ReconnectDrivesResponseSchema,
  ReferenceUploadResponseSchema,
  SaveApiKeysResponseSchema,
  ScriptProposalResponseSchema,
  SelectedStoryboardsResponseSchema,
  ShortsPlanResponseSchema,
  StageCostEstimateSchema,
  StoryboardResponseSchema,
  StudioBillingSettingsSchema,
  TestApiKeysResponseSchema,
  TranscriptResponseSchema,
  TrendForgeOverviewSchema,
  UsageSummarySchema,
  VisionResponseSchema,
  VoiceoverBridgeResultSchema,
  VoiceProfileSchema,
  VoiceProfilesResponseSchema,
  type ApiKeyStatus,
  type ApprovedScript,
  type ARollResponse,
  type AudioEnhancePreset,
  type AutoForgeTrendResponse,
  type BrandProfile,
  type ClipIntelligenceSummary,
  type ColorPalettesResponse,
  type CompositionDocument,
  type CompositionResponse,
  type EditingIntensity,
  type EffectGalleryResponse,
  type FoldersCatalogResponse,
  type HardwareAutoSetupResponse,
  type HealthStatus,
  type Job,
  type LearnedSkillsResponse,
  type LocalLlmInstallStatus,
  type MediaAsset,
  type PlannedShort,
  type Project,
  type ProjectFacesResponse,
  type QAReportsResponse,
  type ReconnectDrivesResponse,
  type ReferenceUploadResponse,
  type SaveApiKeysResponse,
  type ShortsPlanResponse,
  type StageCostEstimate,
  type StoryboardDocument,
  type StudioBillingSettings,
  type SubtitleMode,
  type TestApiKeysResponse,
  type TrendForgeOverview,
  type UsageSummary,
  type VisualStyleMode,
  type VoiceoverBridgeResult,
  type VoiceProfile,
  type VoiceProfilesResponse,
} from "./schemas";

export const API_BASE = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";

async function requestJson<T>(
  path: string,
  init: RequestInit | undefined,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  const data = await res.json();
  return schema.parse(data);
}

export function mediaUrl(relUrl?: string | null): string | null {
  if (!relUrl) return null;
  if (relUrl.startsWith("http")) return relUrl;
  return `${API_BASE}${relUrl}`;
}

export const api = {
  getHealth: (): Promise<HealthStatus> => requestJson("/api/health", undefined, HealthSchema),

  getApiKeyStatus: (): Promise<ApiKeyStatus> =>
    requestJson("/api/health/api-keys", undefined, ApiKeyStatusSchema),

  getVoiceProfiles: (projectId: string): Promise<VoiceProfilesResponse> =>
    requestJson(`/api/projects/${projectId}/script/voice-profiles`, undefined, VoiceProfilesResponseSchema),

  registerClonedVoice: async (
    projectId: string,
    consentBlob: Blob,
    displayName: string,
    languageCode: string
  ): Promise<{ profile: VoiceProfile }> => {
    const fd = new FormData();
    fd.append("consent_audio", consentBlob, "consent.webm");
    fd.append("display_name", displayName);
    fd.append("language_code", languageCode);
    return requestJson(
      `/api/projects/${projectId}/script/voice-profiles/register`,
      { method: "POST", body: fd },
      z.object({ profile: VoiceProfileSchema })
    );
  },

  generateShortVoiceoverBridge: (
    projectId: string,
    shortId: string,
    payload: {
      script_spoken?: string;
      script_en?: string;
      language_code?: string;
      voice_profile_id?: string | null;
      prebuilt_voice_name?: string;
    }
  ): Promise<VoiceoverBridgeResult> =>
    requestJson(
      `/api/projects/${projectId}/script/shorts-plan/${encodeURIComponent(shortId)}/voiceover-bridge/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      VoiceoverBridgeResultSchema
    ),

  uploadShortVoiceoverBridge: async (
    projectId: string,
    shortId: string,
    audioBlob: Blob,
    scriptSpoken: string,
    scriptEn: string
  ): Promise<VoiceoverBridgeResult> => {
    const fd = new FormData();
    fd.append("audio", audioBlob, "intro_bridge.webm");
    fd.append("script_spoken", scriptSpoken);
    fd.append("script_en", scriptEn);
    return requestJson(
      `/api/projects/${projectId}/script/shorts-plan/${encodeURIComponent(shortId)}/voiceover-bridge/upload`,
      { method: "POST", body: fd },
      VoiceoverBridgeResultSchema
    );
  },

  deleteShortVoiceoverBridge: (
    projectId: string,
    shortId: string
  ): Promise<{ shorts_plan_version: number; short_id: string; removed: boolean }> =>
    requestJson(
      `/api/projects/${projectId}/script/shorts-plan/${encodeURIComponent(shortId)}/voiceover-bridge`,
      { method: "DELETE" },
      z.object({ shorts_plan_version: z.number(), short_id: z.string(), removed: z.boolean() })
    ),

  saveApiKeys: (payload: {
    gemini_api_key?: string | null;
    gemini_paid_api_key?: string | null;
    pexels_api_key?: string | null;
    pixabay_api_key?: string | null;
    ai_provider?: string | null;
    clear_gemini_paid_api_key?: boolean;
    clear_pexels_api_key?: boolean;
    clear_pixabay_api_key?: boolean;
    verify?: boolean;
    save_if_unverified?: boolean;
  }): Promise<SaveApiKeysResponse> =>
    requestJson(
      "/api/health/api-keys",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      SaveApiKeysResponseSchema
    ),

  testApiKeys: (): Promise<TestApiKeysResponse> =>
    requestJson("/api/health/api-keys/test", { method: "POST" }, TestApiKeysResponseSchema),

  dismissApiKeyAlert: (): Promise<ApiKeyStatus> =>
    requestJson("/api/health/api-keys/dismiss-alert", { method: "POST" }, ApiKeyStatusSchema),

  runHardwareAutoSetup: (startOllama = true, autoInstallLocalLlm = true): Promise<HardwareAutoSetupResponse> =>
    requestJson(
      "/api/health/auto-setup",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start_ollama: startOllama, auto_install_local_llm: autoInstallLocalLlm }),
      },
      HardwareAutoSetupResponseSchema
    ),

  getLocalLlmInstallStatus: (): Promise<LocalLlmInstallStatus> =>
    requestJson("/api/health/local-llm/status", undefined, LocalLlmInstallStatusSchema),

  installLocalLlm: (allowBinaryInstall = true): Promise<LocalLlmInstallStatus> =>
    requestJson(
      "/api/health/local-llm/install",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ allow_binary_install: allowBinaryInstall }),
      },
      LocalLlmInstallStatusSchema
    ),

  getUsage: (projectId?: string): Promise<UsageSummary> =>
    requestJson(
      `/api/usage${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,
      undefined,
      UsageSummarySchema
    ),

  usageEventsUrl: (projectId?: string): string =>
    `${API_BASE}/api/usage/stream${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`,

  listProjects: (): Promise<Project[]> => requestJson("/api/projects", undefined, z.array(ProjectSchema)),

  createProject: (
    name: string,
    audioMode: "embedded" | "external",
    originalFootageFolder?: string,
    extra?: {
      broll_folder_path?: string;
      comedy_memes_folder_path?: string;
      faces_folder_path?: string;
      brand_profile_id?: string;
      audio_enhance_preset?: AudioEnhancePreset;
    }
  ): Promise<Project> =>
    requestJson(
      "/api/projects",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          name,
          audio_mode: audioMode,
          ...(originalFootageFolder?.trim() ? { original_footage_folder: originalFootageFolder.trim() } : {}),
          ...(extra?.broll_folder_path?.trim() ? { broll_folder_path: extra.broll_folder_path.trim() } : {}),
          ...(extra?.comedy_memes_folder_path?.trim()
            ? { comedy_memes_folder_path: extra.comedy_memes_folder_path.trim() }
            : {}),
          ...(extra?.brand_profile_id ? { brand_profile_id: extra.brand_profile_id } : {}),
          ...(extra?.audio_enhance_preset ? { audio_enhance_preset: extra.audio_enhance_preset } : {}),
        }),
      },
      ProjectSchema
    ),

  pickLocalFolder: (
    purpose: "working" | "broll" | "comedy_memes" | "faces" = "working"
  ): Promise<{ folder_path: string }> =>
    requestJson(
      "/api/projects/pick-folder",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ purpose }),
      },
      z.object({ folder_path: z.string() })
    ),

  pickLocalFiles: (
    role: "raw_video" | "external_audio" | "user_b_roll" | "cutaway_library" = "raw_video"
  ): Promise<{ file_paths: string[]; folder_path: string }> =>
    requestJson(
      "/api/projects/pick-files",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role }),
      },
      z.object({ file_paths: z.array(z.string()), folder_path: z.string() })
    ),

  cleanupOrphanedStorage: (): Promise<{
    removed_project_dirs: string[];
    freed_mb: number;
    freed_gb: number;
    c_drive_free_gb: number | null;
  }> =>
    requestJson(
      "/api/projects/cleanup-orphans",
      { method: "POST" },
      z.object({
        removed_project_dirs: z.array(z.string()),
        freed_mb: z.number(),
        freed_gb: z.number(),
        c_drive_free_gb: z.number().nullable(),
      })
    ),

  reconnectExternalDrives: (scanDrives = true): Promise<ReconnectDrivesResponse> =>
    requestJson(
      "/api/projects/reconnect-drives",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ scan_drives: scanDrives }),
      },
      ReconnectDrivesResponseSchema
    ),

  relocateProjectStorage: (projectId: string, targetOriginalFolder: string): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/relocate-storage`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_original_folder: targetOriginalFolder }),
      },
      JobSchema
    ),

  getProject: (projectId: string): Promise<Project> =>
    requestJson(`/api/projects/${projectId}`, undefined, ProjectSchema),

  updateProject: (
    projectId: string,
    patch: {
      name?: string;
      audio_mode?: "embedded" | "external";
      style_profile?: "auto" | "bento_explainer" | "viral_retention" | "commercial_matting" | "lifestyle_vlog";
      subtitles_enabled?: boolean;
      subtitle_mode?: SubtitleMode;
      editing_intensity?: EditingIntensity;
      visual_style_mode?: VisualStyleMode;
      color_palette_id?: string;
      broll_folder_path?: string;
      comedy_memes_folder_path?: string;
      faces_folder_path?: string;
      brand_profile_id?: string;
      company_name?: string;
      speaker_name?: string;
      business_vertical?: string;
      social_handle?: string;
      key_terms?: string;
      audio_enhance_preset?: AudioEnhancePreset;
      allow_paid_ai_broll?: boolean;
      pause_trim_sec?: number;
      selected_short_ids?: string[];
      studio_options?: Partial<{
        master_quality: "720p" | "1080p" | "4k";
        auto_render_high_quality: boolean;
        force_vertical_9_16: boolean;
        pacing_speed: number;
        max_shorts_limit: string;
        enable_veo_broll: boolean;
        enable_split_screen_hook: boolean;
        enable_story_breather_pauses: boolean;
        enable_follow_cta: boolean;
        follow_handle: string;
        enable_visual_qa: boolean;
        export_davinci_package: boolean;
        subtitle_style_override: "auto" | "cinematic_dual_font" | "cinematic_two_line" | "cinematic_word_highlight";
        single_stitched_aroll: boolean;
      }>;
    }
  ): Promise<Project> =>
    requestJson(
      `/api/projects/${projectId}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      },
      ProjectSchema
    ),

  scanBrandReferences: (
    projectId: string
  ): Promise<{
    references_dirs: string[];
    total_images: number;
    newly_analyzed: number;
    references: Array<{
      image_file: string;
      asset_role?: string;
      entity_name?: string;
      visual_description?: string;
      full_path?: string;
    }>;
  }> =>
    requestJson(
      `/api/projects/${projectId}/scan-brand-references`,
      { method: "POST" },
      z.object({
        references_dirs: z.array(z.string()),
        total_images: z.number(),
        newly_analyzed: z.number(),
        references: z.array(
          z.object({
            image_file: z.string(),
            asset_role: z.string().optional(),
            entity_name: z.string().optional(),
            visual_description: z.string().optional(),
            full_path: z.string().optional(),
          })
        ),
      })
    ),

  deleteProject: async (projectId: string): Promise<void> => {
    const res = await fetch(`${API_BASE}/api/projects/${projectId}`, { method: "DELETE" });
    if (!res.ok) throw new Error(`Failed to delete project (${res.status})`);
  },

  uploadMedia: async (
    projectId: string,
    file: File,
    role: "raw_video" | "external_audio" | "user_b_roll" | "cutaway_library",
    onProgress?: (pct: number, phase: "uploading" | "processing") => void
  ): Promise<MediaAsset> => {
    // Stream files in idempotent 32MB offset-based binary chunks (supports 4GB-20GB+ videos reliably!)
    const CHUNK_SIZE = 32 * 1024 * 1024;
    const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
    const uploadId = `u_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;

    try {
      for (let idx = 0; idx < totalChunks; idx++) {
        const start = idx * CHUNK_SIZE;
        const end = Math.min(file.size, start + CHUNK_SIZE);
        const slice = file.slice(start, end);
        const url = `${API_BASE}/api/projects/${projectId}/media/upload-chunk?upload_id=${encodeURIComponent(
          uploadId
        )}&chunk_index=${idx}&offset=${start}&filename=${encodeURIComponent(file.name)}`;

        let lastErr: Error | null = null;
        for (let attempt = 1; attempt <= 5; attempt++) {
          try {
            const res = await fetch(url, {
              method: "POST",
              headers: { "Content-Type": "application/octet-stream" },
              body: slice,
            });
            if (!res.ok) {
              throw new Error(`Chunk ${idx + 1}/${totalChunks} failed (${res.status})`);
            }
            const pct = Math.min(95, Math.round((end / Math.max(1, file.size)) * 95));
            onProgress?.(pct, "uploading");
            lastErr = null;
            break;
          } catch (err) {
            lastErr = err instanceof Error ? err : new Error(`Network error on chunk ${idx + 1}/${totalChunks}`);
            if (attempt < 5) await new Promise((r) => setTimeout(r, 1000 * attempt));
          }
        }
        if (lastErr) throw lastErr;
      }

      onProgress?.(96, "processing");
      const asset = await requestJson(
        `/api/projects/${projectId}/media/upload-complete`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            upload_id: uploadId,
            filename: file.name,
            role,
            generate_proxy: false,
          }),
        },
        MediaAssetSchema
      );
      onProgress?.(100, "processing");
      return asset;
    } catch (err) {
      // Clean up orphaned .part file so disk space is never wasted
      fetch(
        `${API_BASE}/api/projects/${projectId}/media/upload-chunk?upload_id=${encodeURIComponent(
          uploadId
        )}&filename=${encodeURIComponent(file.name)}`,
        { method: "DELETE" }
      ).catch(() => {});
      throw err;
    }
  },

  importLocalPath: (
    projectId: string,
    filePath: string,
    role: "raw_video" | "external_audio" | "user_b_roll" | "cutaway_library" = "raw_video",
    splitOnSpeechGaps: boolean = false
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/media/import-local`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          file_path: filePath,
          role,
          split_on_speech_gaps: splitOnSpeechGaps,
          max_chunk_sec: 45.0,
          generate_proxy: false,
        }),
      },
      JobSchema
    ),

  importLocalFiles: (
    projectId: string,
    filePaths: string[],
    role: "raw_video" | "external_audio" | "user_b_roll" | "cutaway_library" = "raw_video",
    splitOnSpeechGaps: boolean = false
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/media/import-local`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          file_paths: filePaths,
          role,
          split_on_speech_gaps: splitOnSpeechGaps,
          max_chunk_sec: 45.0,
          generate_proxy: false,
        }),
      },
      JobSchema
    ),

  indexMediaPool: (projectId: string) =>
    requestJson(
      `/api/projects/${projectId}/media/index-pool`,
      { method: "POST" },
      z.object({ version: z.number(), artifact_id: z.string() })
    ),

  deleteMedia: async (projectId: string, assetId: string): Promise<void> => {
    const res = await fetch(`${API_BASE}/api/projects/${projectId}/media/${assetId}`, { method: "DELETE" });
    if (!res.ok) throw new Error(`Failed to delete asset (${res.status})`);
  },

  triggerAudioSync: (projectId: string, videoAssetId: string, audioAssetId: string): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/media/sync`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ video_asset_id: videoAssetId, audio_asset_id: audioAssetId }),
      },
      JobSchema
    ),

  // Stage 2 & Stage 3
  startTranscription: (projectId: string, mode: "auto" | "gemini" | "whisper" | "mock" = "auto"): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/transcribe`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      },
      JobSchema
    ),

  getTranscript: (projectId: string) =>
    requestJson(`/api/projects/${projectId}/script/transcript`, undefined, TranscriptResponseSchema),

  startScriptDirector: (projectId: string): Promise<Job> =>
    requestJson(`/api/projects/${projectId}/script/analyze`, { method: "POST" }, JobSchema),

  getScriptProposal: (projectId: string) =>
    requestJson(`/api/projects/${projectId}/script/proposal`, undefined, ScriptProposalResponseSchema),

  approveAndStitch: (projectId: string, payload: ApprovedScript): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/approve`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  getARoll: (projectId: string): Promise<ARollResponse> =>
    requestJson(`/api/projects/${projectId}/script/a-roll`, undefined, ARollResponseSchema),

  editARoll: (
    projectId: string,
    payload: {
      excluded_word_ids: string[];
      remove_pauses_over_sec: number | null;
      remove_filler_words: boolean;
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/a-roll/edit`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  aRollDownloadUrl: (projectId: string, version?: number): string =>
    `${API_BASE}/api/projects/${projectId}/script/a-roll/download${version ? `?version=${version}` : ""}`,

  finalDownloadUrl: (projectId: string, version?: number): string =>
    `${API_BASE}/api/projects/${projectId}/composition/download${version ? `?version=${version}` : ""}`,

  finalUnder20MbDownloadUrl: (projectId: string, version?: number): string =>
    `${API_BASE}/api/projects/${projectId}/composition/download-under-20mb${version ? `?version=${version}` : ""}`,

  generateBRoll: (
    projectId: string,
    payload: { prompt: string; duration_sec: number; layout: "fullscreen" | "top_card"; art_style?: string }
  ) =>
    requestJson(
      `/api/projects/${projectId}/composition/generate-broll`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      z.object({
        source: z.string(),
        title: z.string(),
        resolved_path: z.string(),
        media_url: z.string().nullable().optional(),
        image_url: z.string().nullable().optional(),
        duration_sec: z.number(),
        width: z.number(),
        height: z.number(),
        orientation: z.string(),
        layout: z.string(),
        prompt: z.string(),
      })
    ),

  planShorts: (
    projectId: string,
    numShorts: number | null,
    maxDurationSec: number,
    multiTierAuto?: boolean
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/plan-shorts`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          num_shorts: numShorts,
          max_duration_sec: maxDurationSec,
          multi_tier_auto: multiTierAuto,
        }),
      },
      JobSchema
    ),

  getShortsPlan: (projectId: string): Promise<ShortsPlanResponse> =>
    requestJson(`/api/projects/${projectId}/script/shorts-plan`, undefined, ShortsPlanResponseSchema),

  batchStitchShorts: (
    projectId: string,
    payload: {
      selected_short_ids: string[];
      shorts_override?: PlannedShort[];
      cut_padding_preset: "tight" | "natural" | "custom";
      cut_padding_ms: number;
      crossfade_ms: number;
      denoise_enabled: boolean;
      remove_pauses_over_sec: number | null;
      remove_filler_words: boolean;
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/shorts-plan/stitch-all`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  activatePlannedShort: (projectId: string, shortId: string) =>
    requestJson(
      `/api/projects/${projectId}/script/shorts-plan/${shortId}/activate`,
      { method: "POST" },
      z.object({
        active_short_id: z.string(),
        active_master_cut_version: z.number(),
        title: z.string(),
        stage_progress: z.string(),
      })
    ),

  loadPlannedShort: (projectId: string, shortId: string) =>
    requestJson(
      `/api/projects/${projectId}/script/shorts-plan/${shortId}/load`,
      { method: "POST" },
      z.object({ version: z.number(), loaded_short_title: z.string() })
    ),

  spawnShortProject: (projectId: string, shortId: string) =>
    requestJson(
      `/api/projects/${projectId}/script/shorts-plan/${shortId}/spawn-project`,
      { method: "POST" },
      z.object({ project_id: z.string(), name: z.string() })
    ),

  // Stage 3.5 Vision & Effects Catalog
  startVisualAnalysis: (projectId: string): Promise<Job> =>
    requestJson(`/api/projects/${projectId}/vision/analyze`, { method: "POST" }, JobSchema),

  startVisualAnalysisSelected: (projectId: string): Promise<Job> =>
    requestJson(`/api/projects/${projectId}/vision/analyze-selected`, { method: "POST" }, JobSchema),

  getVisualAnalysis: (projectId: string) =>
    requestJson(`/api/projects/${projectId}/vision/latest`, undefined, VisionResponseSchema),

  listEffects: () => requestJson("/api/effects", undefined, EffectsCatalogResponseSchema),

  // Stage 4A Storyboard
  generateStoryboard: (projectId: string): Promise<Job> =>
    requestJson(`/api/projects/${projectId}/storyboard/generate`, { method: "POST" }, JobSchema),

  generateStoryboardSelected: (projectId: string): Promise<Job> =>
    requestJson(`/api/projects/${projectId}/storyboard/generate-selected`, { method: "POST" }, JobSchema),

  getStoryboard: (projectId: string) =>
    requestJson(`/api/projects/${projectId}/storyboard`, undefined, StoryboardResponseSchema),

  getSelectedStoryboards: (projectId: string) =>
    requestJson(`/api/projects/${projectId}/storyboard/selected`, undefined, SelectedStoryboardsResponseSchema),

  saveStoryboard: (projectId: string, payload: StoryboardDocument) =>
    requestJson(
      `/api/projects/${projectId}/storyboard`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      StoryboardResponseSchema
    ),

  // Stage 4B Creative Director & Composition
  generateComposition: (
    projectId: string,
    payload?: {
      enable_veo_broll?: boolean;
      enable_story_breather_pauses?: boolean;
      enable_split_screen_hook?: boolean;
      enable_follow_cta?: boolean;
      follow_handle?: string;
      enable_visual_qa?: boolean;
      export_davinci_package?: boolean;
      subtitle_style_override?: "auto" | "cinematic_dual_font" | "cinematic_two_line" | "cinematic_word_highlight";
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/composition/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      },
      JobSchema
    ),

  composeAndRenderSelected: (
    projectId: string,
    renderFinal = true,
    payload?: {
      selected_short_ids?: string[];
      enable_veo_broll?: boolean;
      enable_story_breather_pauses?: boolean;
      enable_split_screen_hook?: boolean;
      enable_follow_cta?: boolean;
      follow_handle?: string;
      enable_visual_qa?: boolean;
      export_davinci_package?: boolean;
      subtitle_style_override?: "auto" | "cinematic_dual_font" | "cinematic_two_line" | "cinematic_word_highlight";
      max_ai_check_mb?: number;
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/composition/run-selected?render_final=${renderFinal ? "true" : "false"}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      },
      JobSchema
    ),

  getComposition: (projectId: string, version?: number): Promise<CompositionResponse> =>
    requestJson(
      `/api/projects/${projectId}/composition${version ? `?version=${version}` : ""}`,
      undefined,
      CompositionResponseSchema
    ),

  saveComposition: (projectId: string, payload: CompositionDocument) =>
    requestJson(
      `/api/projects/${projectId}/composition`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      z.object({ version: z.number(), artifact_id: z.string() })
    ),

  renderComposition: (projectId: string, version?: number): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/composition/render${version ? `?version=${version}` : ""}`,
      { method: "POST" },
      JobSchema
    ),

  renderStepByStepHQ: (
    projectId: string,
    payload: { selected_short_ids?: string[]; master_quality: "1080p" | "4k" }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/composition/render-hq`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  // Stage 5 Multimodal QA Critic & Self-Refinement
  startQAReview: (
    projectId: string,
    mode: "review" | "auto_refine",
    maxIterations = 2,
    compositionVersion?: number
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/qa/review`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          max_iterations: maxIterations,
          ...(compositionVersion !== undefined ? { composition_version: compositionVersion } : {}),
        }),
      },
      JobSchema
    ),

  startQAReviewSelected: (
    projectId: string,
    mode: "review" | "auto_refine",
    maxIterations = 2,
    targetShortIds?: string[]
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/qa/review-selected`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode,
          max_iterations: maxIterations,
          ...(targetShortIds && targetShortIds.length > 0 ? { target_short_ids: targetShortIds } : {}),
        }),
      },
      JobSchema
    ),

  getQAReports: (projectId: string): Promise<QAReportsResponse> =>
    requestJson(`/api/projects/${projectId}/qa/reports`, undefined, QAReportsResponseSchema),

  applyQAPatches: (
    projectId: string,
    qaReportVersion: number,
    selectedPatchIds: string[],
    autoRender = true
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/qa/apply-patches`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          qa_report_version: qaReportVersion,
          selected_patch_ids: selectedPatchIds,
          auto_render: autoRender,
        }),
      },
      JobSchema
    ),

  exportAllRenderedToFolders: (
    projectId: string
  ): Promise<{
    exported_count: number;
    final_edited_folder: string;
    ai_check_under_20mb_folder: string;
    items: Array<{
      short_id: string;
      title: string;
      composition_version: number;
      final_path: string;
      final_mb: number;
      ai_check_path: string;
      ai_check_mb: number;
    }>;
  }> =>
    requestJson(
      `/api/projects/${projectId}/qa/export-all-to-folders`,
      { method: "POST" },
      z.object({
        exported_count: z.number(),
        final_edited_folder: z.string(),
        ai_check_under_20mb_folder: z.string(),
        items: z.array(
          z.object({
            short_id: z.string(),
            title: z.string(),
            composition_version: z.number(),
            final_path: z.string(),
            final_mb: z.number(),
            ai_check_path: z.string(),
            ai_check_mb: z.number(),
          })
        ),
      })
    ),

  getJob: (jobId: string): Promise<Job> => requestJson(`/api/jobs/${jobId}`, undefined, JobSchema),

  jobEventsUrl: (jobId: string): string => `${API_BASE}/api/jobs/${jobId}/events`,

  // Per-Clip Deep Intelligence, Reference Uploads, AI Stage Co-Pilot & Self-Evolving Skills
  getClipIntelligence: (projectId: string): Promise<ClipIntelligenceSummary> =>
    requestJson(`/api/projects/${projectId}/intelligence`, undefined, ClipIntelligenceSummarySchema),

  scanClipIntelligence: (projectId: string, forceRefresh = false): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/intelligence/analyze`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force_refresh: forceRefresh }),
      },
      JobSchema
    ),

  uploadReferenceMedia: async (projectId: string, file: File): Promise<ReferenceUploadResponse> => {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API_BASE}/api/projects/${projectId}/references/upload`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) {
      throw new Error(`Reference upload failed (${res.status})`);
    }
    return ReferenceUploadResponseSchema.parse(await res.json());
  },

  aiEditScript: (
    projectId: string,
    payload: {
      prompt: string;
      target_short_id?: string | null;
      reference_paths?: string[];
      remember_preference?: boolean;
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/ai-edit`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  aiEditStoryboard: (
    projectId: string,
    payload: {
      prompt: string;
      target_beat_id?: string | null;
      reference_paths?: string[];
      create_reusable_skill?: boolean;
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/storyboard/ai-edit`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  getLearnedSkills: (): Promise<LearnedSkillsResponse> =>
    requestJson("/api/skills/learned", undefined, LearnedSkillsResponseSchema),

  getTrendSkillsCatalog: (): Promise<TrendForgeOverview> =>
    requestJson("/api/skills/trends/catalog", undefined, TrendForgeOverviewSchema),

  autoForgeTrendSkills: (payload: {
    niche?: string;
    count?: number;
    custom_trend_prompt?: string;
    use_local_llm?: boolean;
  }): Promise<AutoForgeTrendResponse> =>
    requestJson(
      "/api/skills/trends/auto-generate",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      AutoForgeTrendResponseSchema
    ),

  deleteLearnedSkill: async (effectId: string): Promise<void> => {
    const res = await fetch(`${API_BASE}/api/skills/learned/${encodeURIComponent(effectId)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(`Failed to remove skill (${res.status})`);
  },

  // Phase 1: Flex API Billing Settings & Upfront Cost Estimates
  getBillingSettings: (): Promise<StudioBillingSettings> =>
    requestJson("/api/usage/settings", undefined, StudioBillingSettingsSchema),

  updateBillingSettings: (patch: Partial<StudioBillingSettings>): Promise<StudioBillingSettings> =>
    requestJson(
      "/api/usage/settings",
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      },
      StudioBillingSettingsSchema
    ),

  getStageCostEstimates: (clipCount: number, shortCount: number): Promise<StageCostEstimate[]> =>
    requestJson(
      `/api/usage/estimates?clip_count=${Math.max(1, clipCount)}&short_count=${Math.max(1, shortCount)}`,
      undefined,
      z.array(StageCostEstimateSchema)
    ),

  // Phase 2: 3-Folder Intelligence Vault (Working, Shared B-Roll, Comedy Memes)
  scanFoldersVault: (projectId: string, forceRefresh = false): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/folders/scan`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force_refresh: forceRefresh, export_working_brolls: true }),
      },
      JobSchema
    ),

  getFoldersCatalog: (projectId: string): Promise<FoldersCatalogResponse> =>
    requestJson(`/api/projects/${projectId}/folders/catalog`, undefined, FoldersCatalogResponseSchema),

  // Phase 3: Brand Profiles, 15-Video Rotation, Preview GIF Gallery & ₹0 Swapper
  listBrands: (): Promise<BrandProfile[]> => requestJson("/api/brands", undefined, z.array(BrandProfileSchema)),

  upsertBrand: (payload: Partial<BrandProfile> & { name: string }): Promise<BrandProfile> =>
    requestJson(
      "/api/brands",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      BrandProfileSchema
    ),

  toggleEffectBlacklist: (effectId: string, blacklisted: boolean, brandId?: string | null) =>
    requestJson(
      "/api/brands/blacklist",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ effect_id: effectId, blacklisted, brand_id: brandId || null }),
      },
      z.object({ effect_id: z.string(), blacklisted: z.boolean(), all_blacklisted: z.array(z.string()) })
    ),

  getEffectsGallery: (brandId?: string | null): Promise<EffectGalleryResponse> =>
    requestJson(
      `/api/effects/gallery${brandId ? `?brand_id=${encodeURIComponent(brandId)}` : ""}`,
      undefined,
      EffectGalleryResponseSchema
    ),

  swapCompositionEventZeroApi: (
    projectId: string,
    payload: {
      event_id: string;
      composition_version?: number;
      delete_event?: boolean;
      new_effect_id?: string;
      media_path?: string;
      insert_mode?: "cutaway_insert_pause_aroll" | "overlay_ducked_sfx" | "overlay_muted";
      broll_volume_db?: number;
      source_start_sec?: number;
      parameters_patch?: Record<string, unknown>;
      blacklist_old_effect?: boolean;
    }
  ) =>
    requestJson(
      `/api/projects/${projectId}/composition/swap-event`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      z.object({ version: z.number(), api_cost_inr: z.number() })
    ),

  // Phase 4: Stage-Mic Dialogue A/B Preview, ₹0 Pause Trim Re-Stitch & FCPXML/SRT Exports
  previewAudioEnhance: (projectId: string, preset: AudioEnhancePreset) =>
    requestJson(
      `/api/projects/${projectId}/script/audio-preview`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset }),
      },
      z.object({
        preset: z.string(),
        before_url: z.string().nullable().optional(),
        after_url: z.string().nullable().optional(),
        duration_sec: z.number(),
      })
    ),

  restitchLocalZeroApi: (
    projectId: string,
    payload: { pause_trim_sec: number; remove_filler_words?: boolean; audio_enhance_preset?: AudioEnhancePreset }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/script/restitch-local`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  fcpxmlExportUrl: (projectId: string, version?: number): string =>
    `${API_BASE}/api/projects/${projectId}/composition/export/fcpxml${version ? `?version=${version}` : ""}`,

  srtExportUrl: (projectId: string, version?: number): string =>
    `${API_BASE}/api/projects/${projectId}/composition/export/srt${version ? `?version=${version}` : ""}`,

  exportDavinciPackage: (projectId: string, version?: number, buildZip = true) =>
    requestJson(
      `/api/projects/${projectId}/composition/export/davinci?build_zip=${buildZip ? "true" : "false"}${version ? `&version=${version}` : ""}`,
      { method: "POST" },
      z.object({
        project_name: z.string(),
        package_dir: z.string(),
        fcpxml_path: z.string(),
        srt_path: z.string().nullable().optional(),
        active_lut: z.string().optional(),
        luts_count: z.number().optional(),
        broll_clips_count: z.number().optional(),
        ai_images_count: z.number().optional(),
        alpha_overlay_clips_count: z.number().optional(),
        sfx_files_count: z.number().optional(),
        download_zip_url: z.string().nullable().optional(),
      })
    ),

  davinciDownloadUrl: (urlPath: string): string =>
    urlPath.startsWith("http") ? urlPath : `${API_BASE}${urlPath}`,

  // Face Detection & Speaker Identity Directory (`Person_Name__Business_Vertical.jpg`)
  listProjectFaces: (projectId: string): Promise<ProjectFacesResponse> =>
    requestJson(`/api/projects/${projectId}/faces`, undefined, ProjectFacesResponseSchema),

  scanProjectFaces: (projectId: string): Promise<Job> =>
    requestJson(`/api/projects/${projectId}/faces/scan`, { method: "POST" }, JobSchema),

  renameProjectFace: (projectId: string, faceId: string, personName: string, businessVertical: string) =>
    requestJson(
      `/api/projects/${projectId}/faces/${encodeURIComponent(faceId)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ person_name: personName, business_vertical: businessVertical }),
      },
      z.object({
        face_id: z.string(),
        filename: z.string(),
        display_label: z.string(),
        image_url: z.string(),
      })
    ),

  deleteProjectFace: async (projectId: string, faceId: string): Promise<void> => {
    const res = await fetch(`${API_BASE}/api/projects/${projectId}/faces/${encodeURIComponent(faceId)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(`Failed to remove face (${res.status})`);
  },

  generateAllEffectPreviews: (forceRefresh = false) =>
    requestJson(
      `/api/effects/previews/generate-all?force_refresh=${forceRefresh ? "true" : "false"}`,
      { method: "POST" },
      z.object({ generated: z.number(), failed: z.number().default(0) })
    ),

  getAutopilotStatus: (
    projectId: string
  ): Promise<{
    project_id: string;
    active_job: Job | null;
    checkpoint: {
      status?: string;
      current_stage?: string;
      current_progress?: number;
      completed_stages?: string[];
      total_shorts?: number;
      outputs?: { short_id: string; title: string }[];
      updated_at?: string;
    } | null;
    has_resumable_checkpoint: boolean;
    preview_manifest: {
      project_id: string;
      final_edited_folder: string;
      ai_check_under_20mb_folder: string;
      master_quality: "720p" | "1080p" | "4k";
      awaiting_hq_approval: boolean;
      items: {
        index: number;
        short_id: string;
        title: string;
        duration_sec: number;
        preview_path?: string;
        preview_url?: string | null;
        preview_mb?: number;
        ai_check_mb?: number;
        final_path?: string;
        final_mb?: number;
        hq_rendered?: boolean;
        hq_quality?: string | null;
        visual_qa?: {
          rounds_run: number;
          ai_critic_used: boolean;
          total_edits_checked: number;
          passed_count: number;
          fixed_count: number;
          dropped_count: number;
          overall_score: number;
          summary: string;
          before_sheet_url?: string | null;
          after_sheet_url?: string | null;
          tile_reports?: {
            tile_index: number;
            event_id: string;
            effect_id: string;
            timestamp_sec: number;
            status: string;
            code_flags?: string[];
            feedback: string;
            applied_fixes?: string[];
          }[];
        } | null;
      }[];
    } | null;
  }> =>
    requestJson(
      `/api/projects/${projectId}/autopilot/status`,
      undefined,
      z.object({
        project_id: z.string(),
        active_job: JobSchema.nullable(),
        checkpoint: z.record(z.unknown()).nullable(),
        has_resumable_checkpoint: z.boolean(),
        preview_manifest: z.record(z.unknown()).nullable().optional(),
      }) as z.ZodType<{
        project_id: string;
        active_job: Job | null;
        checkpoint: {
          status?: string;
          current_stage?: string;
          current_progress?: number;
          completed_stages?: string[];
          total_shorts?: number;
          outputs?: { short_id: string; title: string }[];
          updated_at?: string;
        } | null;
        has_resumable_checkpoint: boolean;
        preview_manifest: {
          project_id: string;
          final_edited_folder: string;
          ai_check_under_20mb_folder: string;
          master_quality: "720p" | "1080p" | "4k";
          awaiting_hq_approval: boolean;
          items: {
            index: number;
            short_id: string;
            title: string;
            duration_sec: number;
            preview_path?: string;
            preview_url?: string | null;
            preview_mb?: number;
            ai_check_mb?: number;
            final_path?: string;
            final_mb?: number;
            hq_rendered?: boolean;
            hq_quality?: string | null;
            visual_qa?: {
              rounds_run: number;
              ai_critic_used: boolean;
              total_edits_checked: number;
              passed_count: number;
              fixed_count: number;
              dropped_count: number;
              overall_score: number;
              summary: string;
              before_sheet_url?: string | null;
              after_sheet_url?: string | null;
              tile_reports?: {
                tile_index: number;
                event_id: string;
                effect_id: string;
                timestamp_sec: number;
                status: string;
                code_flags?: string[];
                feedback: string;
                applied_fixes?: string[];
              }[];
            } | null;
          }[];
        } | null;
      }>
    ),

  runFullAutopilot: (
    projectId: string,
    payload?: {
      max_shorts?: number | null;
      max_ai_check_mb?: number;
      pacing_speed?: number;
      force_replan?: boolean;
      auto_save?: boolean;
      resume_from_checkpoint?: boolean;
      reset_from_scratch?: boolean;
      master_quality?: "720p" | "1080p" | "4k";
      auto_render_high_quality?: boolean;
      single_stitched_aroll?: boolean;
      force_vertical_9_16?: boolean;
      enable_veo_broll?: boolean;
      enable_story_breather_pauses?: boolean;
      enable_split_screen_hook?: boolean;
      enable_follow_cta?: boolean;
      follow_handle?: string;
      enable_visual_qa?: boolean;
      export_davinci_package?: boolean;
      color_palette_id?: string;
      subtitle_style_override?: "auto" | "cinematic_dual_font" | "cinematic_two_line" | "cinematic_word_highlight";
    }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/autopilot/run`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload ?? {}),
      },
      JobSchema
    ),

  renderApprovedHQ: (
    projectId: string,
    payload: { selected_short_ids: string[]; master_quality: "1080p" | "4k" }
  ): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/autopilot/render-hq`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      JobSchema
    ),

  stopFullAutopilot: (
    projectId: string
  ): Promise<{
    project_id: string;
    stopped_job_ids: string[];
    cleanup: { deleted_files: number; freed_mb: number };
  }> =>
    requestJson(
      `/api/projects/${projectId}/autopilot/stop`,
      { method: "POST" },
      z.object({
        project_id: z.string(),
        stopped_job_ids: z.array(z.string()),
        cleanup: z.object({
          deleted_files: z.number(),
          freed_mb: z.number(),
        }),
      })
    ),

  getColorPalettes: (): Promise<ColorPalettesResponse> =>
    requestJson("/api/effects/color-palettes", undefined, ColorPalettesResponseSchema),

  cleanupUnusedCaches: (
    projectId: string
  ): Promise<{ removed_items: number; freed_mb: number; projects_scanned: number }> =>
    requestJson(
      `/api/projects/${projectId}/autopilot/cleanup-caches`,
      { method: "POST" },
      z.object({
        removed_items: z.number(),
        freed_mb: z.number(),
        projects_scanned: z.number(),
      })
    ),

  // Persistent Skill QA Issue Log & Health Diagnostics
  getSkillIssues: (includeResolved = true, limit = 200) =>
    requestJson(
      `/api/diagnostics/skill-issues?include_resolved=${includeResolved ? "true" : "false"}&limit=${limit}`,
      undefined,
      z.object({
        log_txt_path: z.string(),
        log_jsonl_path: z.string(),
        total_logged: z.number(),
        unresolved_total: z.number(),
        unique_skills_flagged: z.number(),
        skill_health_summary: z.array(
          z.object({
            effect_id: z.string(),
            total_failures: z.number(),
            unresolved_count: z.number(),
            replaced_and_passed_count: z.number(),
            dropped_after_4_count: z.number(),
            top_flags: z.array(z.string()),
            last_feedback: z.string(),
            last_seen_utc: z.string(),
          })
        ),
        issues: z.array(
          z.object({
            issue_id: z.string(),
            timestamp_utc: z.string(),
            project_id: z.string(),
            project_name: z.string(),
            video_title: z.string(),
            event_id: z.string(),
            event_timestamp_sec: z.number(),
            failed_effect_id: z.string(),
            attempt_number: z.number(),
            max_attempts: z.number(),
            replaced_with_effect_id: z.string().nullable().optional(),
            outcome: z.string(),
            code_flags: z.array(z.string()),
            ai_feedback: z.string(),
            resolution: z.string(),
            orientation: z.string(),
            resolved: z.boolean(),
            resolved_at: z.string().nullable().optional(),
            resolution_note: z.string(),
          })
        ),
      })
    ),

  resolveSkillIssue: (issueId: string, note = "") =>
    requestJson(
      `/api/diagnostics/skill-issues/${encodeURIComponent(issueId)}/resolve`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note }),
      },
      z.object({ resolved: z.boolean(), issue_id: z.string() })
    ),

  resolveAllForSkill: (effectId: string, note = "") =>
    requestJson(
      `/api/diagnostics/skill-issues/skill/${encodeURIComponent(effectId)}/resolve-all`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note }),
      },
      z.object({ resolved_count: z.number(), effect_id: z.string() })
    ),

  clearResolvedSkillIssues: () =>
    requestJson(
      "/api/diagnostics/skill-issues/resolved",
      { method: "DELETE" },
      z.object({ removed_count: z.number() })
    ),

  // B-Roll Library Manager (inspect, preview, delete file+metadata+cache, & index existing B-rolls for reuse)
  getBRollLibrary: (projectId: string) =>
    requestJson(
      `/api/projects/${projectId}/broll-library`,
      undefined,
      z.object({
        folders: z.object({
          broll_roots: z.array(z.string()),
          ai_image_dirs: z.array(z.string()),
          ai_video_dirs: z.array(z.string()),
        }),
        counts: z.object({
          total: z.number(),
          ai_images: z.number(),
          ai_videos: z.number(),
          vault_brolls: z.number(),
          missing_metadata: z.number(),
          unusable: z.number().default(0),
        }),
        items: z.array(
          z.object({
            item_id: z.string(),
            category: z.enum(["ai_image", "ai_video", "vault_broll"]),
            filename: z.string(),
            file_path: z.string(),
            folder_path: z.string(),
            media_url: z.string(),
            thumbnail_url: z.string().nullable().optional(),
            file_size_mb: z.number(),
            duration_sec: z.number(),
            width: z.number(),
            height: z.number(),
            aspect: z.string(),
            art_style: z.string(),
            model: z.string(),
            prompt: z.string(),
            spoken_transcript: z.string(),
            tags: z.array(z.string()),
            concept_tags: z.array(z.string()),
            reference_entity: z.string().nullable().optional(),
            reuse_count: z.number(),
            created_at: z.string(),
            last_used_at: z.string(),
            has_metadata: z.boolean(),
            domain_category: z.string().default("lifestyle_general"),
            framing_quality_score: z.number().default(7),
            is_unusable_broll: z.boolean().default(false),
            unusable_reason: z.string().default(""),
          })
        ),
      })
    ),

  deleteBRollLibraryItems: (projectId: string, filePaths: string[]) =>
    requestJson(
      `/api/projects/${projectId}/broll-library/delete`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ file_paths: filePaths }),
      },
      z.object({
        deleted_count: z.number(),
        deleted_files: z.array(z.string()),
        cleaned_metadata_entries: z.number(),
        cleaned_cache_files: z.number(),
        errors: z.array(z.string()),
      })
    ),

  indexExistingBRolls: (projectId: string, forceRefresh = false): Promise<Job> =>
    requestJson(
      `/api/projects/${projectId}/broll-library/index-existing`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ force_refresh: forceRefresh }),
      },
      JobSchema
    ),

  updateBRollLibraryItem: (
    projectId: string,
    payload: { file_path: string; prompt: string; spoken_transcript: string; tags: string[] }
  ) =>
    requestJson(
      `/api/projects/${projectId}/broll-library/item`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      z.object({ updated: z.boolean(), category: z.string(), filename: z.string() })
    ),

  getVectorVault: (category = "all") =>
    requestJson(
      `/api/vector-vault${category && category !== "all" ? `?category=${encodeURIComponent(category)}` : ""}`,
      undefined,
      z.object({
        total: z.number(),
        categories: z.array(z.string()),
        vectors: z.array(
          z.object({
            id: z.string(),
            name: z.string(),
            category: z.string(),
            default_motion: z.string(),
            broad_themes: z.array(z.string()),
            mood_vibes: z.array(z.string()).default([]),
            source: z.string(),
            usage_count: z.number().default(0),
          })
        ),
      })
    ),

  getVectorPreviewUrl: (
    vectorId: string,
    opts?: { primary?: string; secondary?: string; accent?: string; finish?: string; size?: number }
  ) => {
    const qs = new URLSearchParams();
    if (opts?.size) qs.set("size", String(opts.size));
    if (opts?.primary) qs.set("primary", opts.primary);
    if (opts?.secondary) qs.set("secondary", opts.secondary);
    if (opts?.accent) qs.set("accent", opts.accent);
    if (opts?.finish) qs.set("finish", opts.finish);
    const s = qs.toString();
    return `${API_BASE}/api/vector-vault/${encodeURIComponent(vectorId)}/preview.png${s ? `?${s}` : ""}`;
  },

  generateAiVector: (conceptPrompt: string, categoryHint = "idea_insight") =>
    requestJson(
      `/api/vector-vault/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ concept_prompt: conceptPrompt, category_hint: categoryHint }),
      },
      z.object({
        ok: z.boolean(),
        vector: z.object({
          id: z.string(),
          name: z.string(),
          category: z.string(),
          default_motion: z.string(),
          broad_themes: z.array(z.string()),
          source: z.string(),
        }),
      })
    ),

  deleteVaultVector: (vectorId: string) =>
    requestJson(
      `/api/vector-vault/${encodeURIComponent(vectorId)}`,
      { method: "DELETE" },
      z.object({ ok: z.boolean(), deleted_id: z.string() })
    ),
};
