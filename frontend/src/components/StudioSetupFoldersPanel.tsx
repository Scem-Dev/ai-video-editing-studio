"use client";

import { useCallback, useEffect, useState } from "react";
import {
  FolderOpen,
  Sparkles,
  Volume2,
  ShieldAlert,
  Building2,
  Plus,
  RefreshCw,
  CheckCircle2,
  Film,
  Laugh,
  Mic,
  IndianRupee,
  Zap,
  ArrowRight,
  Square,
  RotateCcw,
  Play,
  Trash2,
  Upload,
} from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type {
  AudioEnhancePreset,
  BrandProfile,
  EditingIntensity,
  FoldersCatalogResponse,
  Project,
  StageCostEstimate,
  StudioBillingSettings,
  SubtitleMode,
  VisualStyleMode,
} from "@/lib/schemas";
import { ColorPaletteSelector } from "./ColorPaletteSelector";
import { JobProgressBar } from "./JobProgressBar";

interface StudioSetupFoldersPanelProps {
  project: Project;
  onRefresh: () => Promise<void>;
  onContinueNext?: () => void;
}

const AUDIO_PRESET_OPTIONS: {
  id: AudioEnhancePreset;
  label: string;
  desc: string;
}[] = [
  {
    id: "expo_crowd_isolate",
    label: "Expo / Event Voice Isolate (Removes PA & Crowd, Keeps Light Ambience)",
    desc: "Local Silero VAD + close-mic proximity spectral isolation removes PA announcements & crowd chatter while keeping ~10% natural event feel",
  },
  {
    id: "agency_broadcast",
    label: "Commercial Agency Broadcast Voice (Ultra-Clear LRA 3.5 LU)",
    desc: "Tight ad-grade vocal compression + downward pause expander + warm 175Hz chest + crisp 3.4kHz presence",
  },
  {
    id: "stage_mic_hall",
    label: "Stage Mic / Hall Broadcast (Recommended)",
    desc: "Downward pause expander + 85Hz rumble cut + FFT noise reduction + 3.2kHz speech presence (no pause pumping)",
  },
  {
    id: "studio_light",
    label: "Studio Light Polish",
    desc: "Gentle rumble cut + light noise floor cleanup + broadcast leveling",
  },
  {
    id: "off",
    label: "Original Raw Audio",
    desc: "No speech noise reduction (loudness normalization only)",
  },
];

export function StudioSetupFoldersPanel({
  project,
  onRefresh,
  onContinueNext,
}: StudioSetupFoldersPanelProps) {
  const [brands, setBrands] = useState<BrandProfile[]>([]);
  const [catalog, setCatalog] = useState<FoldersCatalogResponse | null>(null);
  const [billing, setBilling] = useState<StudioBillingSettings | null>(null);
  const [estimates, setEstimates] = useState<StageCostEstimate[]>([]);

  // Local editable state synced from project
  const [workingFolder, setWorkingFolder] = useState(project.original_footage_folder || "");
  const [brollFolder, setBrollFolder] = useState(project.broll_folder_path || "");
  const [comedyFolder, setComedyFolder] = useState(project.comedy_memes_folder_path || "");
  const [brandId, setBrandId] = useState(project.brand_profile_id || "");
  const [companyName, setCompanyName] = useState(project.company_name || "");
  const [speakerName, setSpeakerName] = useState(project.speaker_name || "");
  const [businessVertical, setBusinessVertical] = useState(project.business_vertical || "");
  const [socialHandle, setSocialHandle] = useState(project.social_handle || "");
  const [keyTerms, setKeyTerms] = useState(project.key_terms || "");
  const [savingBrief, setSavingBrief] = useState(false);
  const [scanningRefs, setScanningRefs] = useState(false);
  const [briefNotice, setBriefNotice] = useState<string | null>(null);
  const [audioPreset, setAudioPreset] = useState<AudioEnhancePreset>(
    (project.audio_enhance_preset as AudioEnhancePreset) || "stage_mic_hall"
  );
  const [editingIntensity, setEditingIntensity] = useState<EditingIntensity>(
    (project.editing_intensity as EditingIntensity) || "medium"
  );
  const [subtitlesEnabled, setSubtitlesEnabled] = useState<boolean>(project.subtitles_enabled ?? true);
  const [subtitleMode, setSubtitleMode] = useState<SubtitleMode>(
    (project.subtitle_mode as SubtitleMode) || "english_clause"
  );
  const [pauseTrimSec, setPauseTrimSec] = useState<number>(project.pause_trim_sec ?? 0.55);
  const [allowPaidAiBroll, setAllowPaidAiBroll] = useState<boolean>(project.allow_paid_ai_broll ?? true);
  const initOpts = project.studio_options;
  const [pacingSpeed, setPacingSpeed] = useState<number>(initOpts?.pacing_speed ?? 1.06);
  const [maxShortsLimit, setMaxShortsLimit] = useState<string>(initOpts?.max_shorts_limit ?? "auto");

  // Quick Brand Creator
  const [showNewBrand, setShowNewBrand] = useState(false);
  const [newBrandName, setNewBrandName] = useState("");
  const [newBrandPrimary, setNewBrandPrimary] = useState("#6366f1");
  const [newBrandAccent, setNewBrandAccent] = useState("#10b981");

  // Audio A/B preview state
  const [auditioning, setAuditioning] = useState(false);
  const [abPreview, setAbPreview] = useState<{
    before_url?: string | null;
    after_url?: string | null;
    preset: string;
    duration_sec: number;
  } | null>(null);

  // Scan job & UI status
  const [scanJobId, setScanJobId] = useState<string | null>(null);
  const [autopilotJobId, setAutopilotJobId] = useState<string | null>(null);
  const [autopilotRunning, setAutopilotRunning] = useState(false);
  const [autopilotRunKind, setAutopilotRunKind] = useState<"full" | "hq">("full");
  const [autoSaveEnabled, setAutoSaveEnabled] = useState(true);
  const [masterQuality, setMasterQuality] = useState<"720p" | "1080p" | "4k">(initOpts?.master_quality ?? "1080p");
  const [autoRenderHQ, setAutoRenderHQ] = useState(initOpts?.auto_render_high_quality ?? false);
  const [singleStitchedARoll, setSingleStitchedARoll] = useState(initOpts?.single_stitched_aroll ?? false);
  const [forceVertical916, setForceVertical916] = useState(initOpts?.force_vertical_9_16 ?? true);
  const [uploadingSingleARoll, setUploadingSingleARoll] = useState(false);
  const [enableVeoBroll, setEnableVeoBroll] = useState<boolean>(() => {
    if (initOpts?.enable_veo_broll !== undefined) return initOpts.enable_veo_broll;
    if (typeof window === "undefined") return false;
    return window.localStorage.getItem("studio_enable_ai_video_broll") === "1";
  });
  const [enableSplitScreenHook, setEnableSplitScreenHook] = useState(initOpts?.enable_split_screen_hook ?? false);
  const [enableStoryBreatherPauses, setEnableStoryBreatherPauses] = useState(
    initOpts?.enable_story_breather_pauses ?? false
  );
  const [enableFollowCta, setEnableFollowCta] = useState(initOpts?.enable_follow_cta ?? true);
  const [followHandle, setFollowHandle] = useState(initOpts?.follow_handle || project.social_handle || "");
  const [enableVisualQa, setEnableVisualQa] = useState(initOpts?.enable_visual_qa ?? true);
  const [exportDavinciPackage, setExportDavinciPackage] = useState<boolean>(() => {
    if (initOpts?.export_davinci_package !== undefined) return initOpts.export_davinci_package;
    if (typeof window === "undefined") return false;
    return window.localStorage.getItem("studio_export_davinci_package") === "1";
  });
  const [exportingDavinciShortId, setExportingDavinciShortId] = useState<string | null>(null);
  const [inspectingQaShortId, setInspectingQaShortId] = useState<string | null>(null);
  const [subtitleStyleOverride, setSubtitleStyleOverride] = useState<
    "auto" | "cinematic_dual_font" | "cinematic_two_line" | "cinematic_word_highlight"
  >(initOpts?.subtitle_style_override ?? "auto");
  const [transcribeMode, setTranscribeMode] = useState<"auto" | "gemini" | "whisper">(
    initOpts?.transcribe_mode ?? "auto"
  );
  const [stoppingAutopilot, setStoppingAutopilot] = useState(false);
  const [cleaningCaches, setCleaningCaches] = useState(false);
  const [previewManifest, setPreviewManifest] = useState<{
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
      composition_version?: number;
      davinci_package_dir?: string;
      davinci_fcpxml_path?: string;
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
  } | null>(null);
  const [approvedHqIds, setApprovedHqIds] = useState<Record<string, boolean>>({});
  const [hqUpgradeQuality, setHqUpgradeQuality] = useState<"1080p" | "4k">("1080p");
  const [watchingShortId, setWatchingShortId] = useState<string | null>(null);
  const [resumableCheckpoint, setResumableCheckpoint] = useState<{
    status?: string;
    current_stage?: string;
    current_progress?: number;
    completed_stages?: string[];
    total_shorts?: number;
    outputs?: { short_id: string; title: string }[];
    updated_at?: string;
  } | null>(null);
  const [autopilotReport, setAutopilotReport] = useState<{
    final_edited_folder: string;
    ai_check_under_20mb_folder: string;
    davinci_exports_folder?: string | null;
    total_rendered: number;
    total_planned: number;
    outputs: {
      index: number;
      title: string;
      duration_sec: number;
      final_mb: number;
      ai_check_mb: number;
      final_path: string;
      ai_check_path: string;
      davinci_package_dir?: string;
      davinci_fcpxml_path?: string;
    }[];
    errors?: { short_id: string; title: string; error: string }[];
  } | null>(null);
  const [savingFolders, setSavingFolders] = useState(false);
  const [savingBilling, setSavingBilling] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const persistStudioOptions = useCallback(
    async (
      patch: Partial<{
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
        transcribe_mode: "auto" | "gemini" | "whisper";
      }>
    ) => {
      try {
        await api.updateProject(project.id, { studio_options: patch });
        await onRefresh();
      } catch {
        // non-blocking; local state already updated
      }
    },
    [project.id, onRefresh]
  );

  useEffect(() => {
    setWorkingFolder(project.original_footage_folder || "");
    setBrollFolder(project.broll_folder_path || "");
    setComedyFolder(project.comedy_memes_folder_path || "");
    setBrandId(project.brand_profile_id || "");
    setAudioPreset((project.audio_enhance_preset as AudioEnhancePreset) || "stage_mic_hall");
    setEditingIntensity((project.editing_intensity as EditingIntensity) || "medium");
    setSubtitlesEnabled(project.subtitles_enabled ?? true);
    setSubtitleMode((project.subtitle_mode as SubtitleMode) || "english_clause");
    setPauseTrimSec(project.pause_trim_sec ?? 0.55);
    setAllowPaidAiBroll(project.allow_paid_ai_broll ?? true);
    const o = project.studio_options;
    if (o) {
      setMasterQuality(o.master_quality);
      setAutoRenderHQ(o.auto_render_high_quality);
      setForceVertical916(o.force_vertical_9_16);
      setPacingSpeed(o.pacing_speed);
      setMaxShortsLimit(o.max_shorts_limit);
      setEnableVeoBroll(o.enable_veo_broll);
      setEnableSplitScreenHook(o.enable_split_screen_hook);
      setEnableStoryBreatherPauses(o.enable_story_breather_pauses);
      setEnableFollowCta(o.enable_follow_cta);
      setFollowHandle(o.follow_handle || project.social_handle || "");
      setEnableVisualQa(o.enable_visual_qa);
      setExportDavinciPackage(o.export_davinci_package);
      setSubtitleStyleOverride(o.subtitle_style_override);
      setSingleStitchedARoll(o.single_stitched_aroll);
      setTranscribeMode(o.transcribe_mode ?? "auto");
    }
  }, [
    project.original_footage_folder,
    project.broll_folder_path,
    project.comedy_memes_folder_path,
    project.brand_profile_id,
    project.audio_enhance_preset,
    project.editing_intensity,
    project.subtitles_enabled,
    project.subtitle_mode,
    project.pause_trim_sec,
    project.allow_paid_ai_broll,
    project.social_handle,
    project.studio_options,
  ]);

  const loadAll = useCallback(async () => {
    try {
      const [bList, cat, bill, est, apStatus] = await Promise.all([
        api.listBrands().catch(() => []),
        api.getFoldersCatalog(project.id).catch(() => null),
        api.getBillingSettings().catch(() => null),
        api.getStageCostEstimates(Math.max(1, project.assets.length), 3).catch(() => []),
        api.getAutopilotStatus(project.id).catch(() => null),
      ]);
      setBrands(bList);
      setCatalog(cat);
      setBilling(bill);
      setEstimates(est);
      if (apStatus) {
        if (apStatus.active_job && (apStatus.active_job.status === "running" || apStatus.active_job.status === "queued")) {
          setAutopilotJobId(apStatus.active_job.id);
          setAutopilotRunKind(apStatus.active_job.job_type === "autopilot_hq_render" ? "hq" : "full");
          setAutopilotRunning(true);
          setResumableCheckpoint(null);
        } else if (apStatus.has_resumable_checkpoint && apStatus.checkpoint) {
          setAutopilotRunning(false);
          setResumableCheckpoint(apStatus.checkpoint);
        } else {
          setResumableCheckpoint(null);
        }
        if (apStatus.preview_manifest && apStatus.preview_manifest.items?.length) {
          setPreviewManifest(apStatus.preview_manifest);
          const qPref = apStatus.preview_manifest.master_quality === "4k" ? "4k" : "1080p";
          setHqUpgradeQuality(qPref);
          setApprovedHqIds((prev) => {
            const next = { ...prev };
            for (const it of apStatus.preview_manifest!.items) {
              if (next[it.short_id] === undefined) next[it.short_id] = !it.hq_rendered;
            }
            return next;
          });
        } else {
          setPreviewManifest(null);
        }
      }
    } catch {
      // keep silent
    }
  }, [project.id, project.assets.length]);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  async function pickFolder(purpose: "working" | "broll" | "comedy_memes") {
    setError(null);
    try {
      const res = await api.pickLocalFolder(purpose);
      if (!res.folder_path) return;
      if (purpose === "working") {
        setWorkingFolder(res.folder_path);
        // Relocate storage off C: drive if user picked a working folder
        const job = await api.relocateProjectStorage(project.id, res.folder_path);
        setScanJobId(job.id);
        setNotice(`Workspace relocated inside ${res.folder_path}\\_ai_studio_data\\`);
      } else if (purpose === "broll") {
        setBrollFolder(res.folder_path);
        await api.updateProject(project.id, { broll_folder_path: res.folder_path });
        await onRefresh();
        await loadAll();
        setNotice("Shared B-Roll Folder linked (intel saves inside its own _ai_studio_intel\\ folder).");
      } else {
        setComedyFolder(res.folder_path);
        await api.updateProject(project.id, { comedy_memes_folder_path: res.folder_path });
        await onRefresh();
        await loadAll();
        setNotice("Comedy Memes Folder linked (intel saves inside its own _ai_studio_intel\\ folder).");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not select folder");
    }
  }

  async function handleSaveFolderPaths() {
    setSavingFolders(true);
    setError(null);
    try {
      await api.updateProject(project.id, {
        broll_folder_path: brollFolder.trim(),
        comedy_memes_folder_path: comedyFolder.trim(),
        brand_profile_id: brandId,
        audio_enhance_preset: audioPreset,
      });
      await onRefresh();
      await loadAll();
      setNotice("Folders, brand profile, and audio settings saved.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSavingFolders(false);
    }
  }

  async function handleBrandChange(nextBrandId: string) {
    setBrandId(nextBrandId);
    const chosen = brands.find((b) => b.brand_id === nextBrandId);
    const patch: {
      brand_profile_id: string;
      broll_folder_path?: string;
      comedy_memes_folder_path?: string;
      audio_enhance_preset?: AudioEnhancePreset;
    } = { brand_profile_id: nextBrandId };
    if (chosen?.default_broll_folder && !brollFolder) {
      setBrollFolder(chosen.default_broll_folder);
      patch.broll_folder_path = chosen.default_broll_folder;
    }
    if (chosen?.default_comedy_memes_folder && !comedyFolder) {
      setComedyFolder(chosen.default_comedy_memes_folder);
      patch.comedy_memes_folder_path = chosen.default_comedy_memes_folder;
    }
    if (chosen?.default_audio_preset) {
      const p = chosen.default_audio_preset as AudioEnhancePreset;
      setAudioPreset(p);
      patch.audio_enhance_preset = p;
    }
    await api.updateProject(project.id, patch);
    await onRefresh();
    setNotice(chosen ? `Switched to brand "${chosen.name}" (15-video graphic rotation active).` : "Brand cleared.");
  }

  async function handleCreateBrand(e: React.FormEvent) {
    e.preventDefault();
    if (!newBrandName.trim()) return;
    setError(null);
    try {
      const created = await api.upsertBrand({
        name: newBrandName.trim(),
        default_broll_folder: brollFolder.trim() || null,
        default_comedy_memes_folder: comedyFolder.trim() || null,
        primary_hex: newBrandPrimary,
        accent_hex: newBrandAccent,
        default_audio_preset: audioPreset,
        rotation_window_videos: 15,
      });
      setNewBrandName("");
      setShowNewBrand(false);
      await loadAll();
      await handleBrandChange(created.brand_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create brand profile");
    }
  }

  async function handleScanFolders() {
    setError(null);
    setNotice(null);
    try {
      const job = await api.scanFoldersVault(project.id, false);
      setScanJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to scan folders");
    }
  }

  async function handleRunFullAutopilot(opts?: { resume?: boolean; reset?: boolean }) {
    setError(null);
    setNotice(null);
    setAutopilotReport(null);
    setResumableCheckpoint(null);
    setAutopilotJobId(null);
    setAutopilotRunKind("full");
    setAutopilotRunning(true);
    try {
      // Save all pre-render settings & folder paths first so Autopilot uses the exact selections shown
      await api.updateProject(project.id, {
        broll_folder_path: brollFolder.trim() || undefined,
        comedy_memes_folder_path: comedyFolder.trim() || undefined,
        brand_profile_id: brandId || undefined,
        audio_enhance_preset: audioPreset,
        editing_intensity: editingIntensity,
        subtitles_enabled: subtitlesEnabled,
        subtitle_mode: subtitleMode,
        pause_trim_sec: pauseTrimSec,
        allow_paid_ai_broll: allowPaidAiBroll,
      });
      const parsedMaxShorts = maxShortsLimit === "auto" ? undefined : Number(maxShortsLimit);
      const job = await api.runFullAutopilot(project.id, {
        max_shorts: Number.isFinite(parsedMaxShorts) ? parsedMaxShorts : undefined,
        max_ai_check_mb: 18.0,
        pacing_speed: pacingSpeed,
        auto_save: autoSaveEnabled,
        resume_from_checkpoint: Boolean(opts?.resume),
        reset_from_scratch: Boolean(opts?.reset),
        master_quality: masterQuality,
        auto_render_high_quality: masterQuality === "720p" ? false : autoRenderHQ,
        single_stitched_aroll: singleStitchedARoll,
        force_vertical_9_16: forceVertical916,
        enable_veo_broll: enableVeoBroll,
        enable_story_breather_pauses: enableStoryBreatherPauses,
        enable_split_screen_hook: enableSplitScreenHook,
        enable_follow_cta: enableFollowCta,
        follow_handle: followHandle.trim(),
        enable_visual_qa: enableVisualQa,
        export_davinci_package: exportDavinciPackage,
        color_palette_id: project.color_palette_id || "auto",
        subtitle_style_override: subtitleStyleOverride,
      });
      setAutopilotJobId(job.id);
    } catch (err) {
      setAutopilotRunning(false);
      setError(err instanceof Error ? err.message : "Failed to start Full Autopilot");
    }
  }

  async function handlePickSingleStitchedARoll() {
    setError(null);
    setNotice(null);
    setUploadingSingleARoll(true);
    try {
      const picked = await api.pickLocalFiles("raw_video");
      if (!picked.file_paths || picked.file_paths.length === 0) return;
      const singlePath = picked.file_paths[0];
      const impJob = await api.importLocalFiles(project.id, [singlePath], "raw_video", false);
      setScanJobId(impJob.id);
      setSingleStitchedARoll(true);
      await persistStudioOptions({ single_stitched_aroll: true });
      await onRefresh();
      await loadAll();
      setNotice(
        `Linked stitched A-Roll (${singlePath.split(/[\\/]/).pop()}) & enabled Single Stitched A-Roll Mode! Click "Run Full Autopilot" to add Theme Subtitles, Moving B-Roll, Hook & CTA.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not link single stitched A-Roll file");
    } finally {
      setUploadingSingleARoll(false);
    }
  }

  async function handleUploadSingleStitchedFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setError(null);
    setNotice(null);
    setUploadingSingleARoll(true);
    try {
      await api.uploadMedia(project.id, file, "raw_video");
      setSingleStitchedARoll(true);
      await persistStudioOptions({ single_stitched_aroll: true });
      await onRefresh();
      await loadAll();
      setNotice(
        `Uploaded stitched A-Roll "${file.name}" & enabled Single Stitched A-Roll Mode! Click "Run Full Autopilot" to edit it as-is.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to upload stitched A-Roll video");
    } finally {
      setUploadingSingleARoll(false);
    }
  }

  async function handleRenderApprovedHQ() {
    if (!previewManifest) return;
    const chosen = previewManifest.items
      .filter((it) => approvedHqIds[it.short_id] !== false && !it.hq_rendered)
      .map((it) => it.short_id);
    const idsToRun =
      chosen.length > 0
        ? chosen
        : previewManifest.items.filter((it) => approvedHqIds[it.short_id]).map((it) => it.short_id);
    if (idsToRun.length === 0) {
      setError("Select at least one 720p video to render in High Quality.");
      return;
    }
    setError(null);
    setNotice(null);
    setAutopilotJobId(null);
    setAutopilotRunKind("hq");
    setAutopilotRunning(true);
    try {
      const job = await api.renderApprovedHQ(project.id, {
        selected_short_ids: idsToRun,
        master_quality: hqUpgradeQuality,
      });
      setAutopilotJobId(job.id);
    } catch (err) {
      setAutopilotRunning(false);
      setError(err instanceof Error ? err.message : "Failed to start High-Quality master render");
    }
  }

  async function handleStopAutopilot() {
    setStoppingAutopilot(true);
    setError(null);
    try {
      const res = await api.stopFullAutopilot(project.id);
      setAutopilotRunning(false);
      setResumableCheckpoint(null);
      setAutopilotReport(null);
      setNotice(
        `Stopped Autopilot & deleted ${res.cleanup.deleted_files} partial/temp file(s) (freed ${res.cleanup.freed_mb} MB).`
      );
      await onRefresh();
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to stop Autopilot");
    } finally {
      setStoppingAutopilot(false);
    }
  }

  async function handleCleanupUnusedCaches() {
    setCleaningCaches(true);
    setError(null);
    try {
      const res = await api.cleanupUnusedCaches(project.id);
      setNotice(
        `Cleaned ${res.removed_items} unused cache/temp item(s) across ${res.projects_scanned} project(s) — freed ${res.freed_mb} MB.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to clean unused caches");
    } finally {
      setCleaningCaches(false);
    }
  }

  async function handleAudioPresetChange(nextPreset: AudioEnhancePreset) {
    setAudioPreset(nextPreset);
    setAbPreview(null);
    await api.updateProject(project.id, { audio_enhance_preset: nextPreset });
    await onRefresh();
  }

  async function handleAuditionAudio() {
    setAuditioning(true);
    setError(null);
    try {
      const res = await api.previewAudioEnhance(project.id, audioPreset);
      setAbPreview(res);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Upload or import at least 1 video with speech first to audition 6s audio."
      );
    } finally {
      setAuditioning(false);
    }
  }

  async function updateBilling(patch: Partial<StudioBillingSettings>) {
    if (!billing) return;
    setSavingBilling(true);
    setError(null);
    try {
      const updated = await api.updateBillingSettings(patch);
      setBilling(updated);
      const est = await api.getStageCostEstimates(Math.max(1, project.assets.length), 3).catch(() => []);
      setEstimates(est);
      if (typeof patch.allow_paid_ai_broll === "boolean") {
        await api.updateProject(project.id, { allow_paid_ai_broll: patch.allow_paid_ai_broll });
        await onRefresh();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update billing safeguards");
    } finally {
      setSavingBilling(false);
    }
  }

  const totalWorking = catalog?.working?.total_clips ?? 0;
  const totalDialogue = catalog?.working?.dialogue_count ?? 0;
  const totalPureBroll = catalog?.working?.pure_broll_count ?? 0;
  const totalSharedBroll = catalog?.broll?.total_clips ?? 0;
  const totalComedyMemes = catalog?.comedy_memes?.total_clips ?? 0;

  async function handleSaveProjectBrief() {
    setSavingBrief(true);
    setBriefNotice(null);
    try {
      await api.updateProject(project.id, {
        company_name: companyName.trim(),
        speaker_name: speakerName.trim(),
        business_vertical: businessVertical.trim(),
        social_handle: socialHandle.trim(),
        key_terms: keyTerms.trim(),
      });
      if (socialHandle.trim()) {
        setFollowHandle(socialHandle.trim());
      }
      await onRefresh();
      setBriefNotice("Project Brief saved! Exact brand spelling & speaker context will guide transcription, hooks & B-roll.");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save Project Brief");
    } finally {
      setSavingBrief(false);
    }
  }

  async function handleScanBrandReferences() {
    setScanningRefs(true);
    setBriefNotice(null);
    try {
      await api.updateProject(project.id, {
        company_name: companyName.trim(),
        business_vertical: businessVertical.trim(),
      });
      const res = await api.scanBrandReferences(project.id);
      const dirHint = res.references_dirs[0] || "<working_folder>/_ai_brand_references";
      setBriefNotice(
        res.total_images > 0
          ? `Understood ${res.total_images} reference image(s) (${res.newly_analyzed} newly analyzed with AI Vision) in ${dirHint}`
          : `Reference folder ready at ${dirHint} — drop your vehicle & logo photos there and click Scan again!`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to scan brand reference photos");
    } finally {
      setScanningRefs(false);
    }
  }

  return (
    <div className="space-y-4">
      {/* PROJECT BRIEF: EXACT BRAND SPELLING, SPEAKER, VERTICAL & LOCAL VEHICLE/LOGO REFERENCES */}
      <div className="rounded-2xl border border-indigo-500/35 bg-slate-900/75 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-indigo-300 flex items-center gap-1.5">
              <Building2 className="h-3.5 w-3.5" />
              Project Brief (Company Name, Speaker &amp; Vehicle/Logo References)
            </h3>
            <p className="text-[11px] text-slate-400">
              Enter exact spellings beforehand (e.g. <strong className="text-slate-200">Skandaa</strong>) so AI never
              misspells your brand in subtitles/titles, and drop vehicle + logo images into{" "}
              <code className="rounded bg-slate-950 px-1 py-0.5 text-amber-300">_ai_brand_references\</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={scanningRefs}
              onClick={handleScanBrandReferences}
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-950/35 px-3 py-1.5 text-[11px] font-semibold text-amber-200 hover:bg-amber-500 hover:text-slate-950 disabled:opacity-50"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {scanningRefs ? "Analyzing Photos..." : "Scan Vehicle & Logo Refs"}
            </button>
            <button
              type="button"
              disabled={savingBrief}
              onClick={handleSaveProjectBrief}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-[11px] font-bold text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              {savingBrief ? "Saving..." : "Save Brief"}
            </button>
          </div>
        </div>
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          <input
            type="text"
            value={companyName}
            onChange={(e) => setCompanyName(e.target.value)}
            placeholder="Company / Brand (e.g. Skandaa)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
          <input
            type="text"
            value={speakerName}
            onChange={(e) => setSpeakerName(e.target.value)}
            placeholder="Speaker Name (optional)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
          <input
            type="text"
            value={businessVertical}
            onChange={(e) => setBusinessVertical(e.target.value)}
            placeholder="Business Vertical (e.g. Electric Two-Wheelers)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
          <input
            type="text"
            value={socialHandle}
            onChange={(e) => setSocialHandle(e.target.value)}
            placeholder="Social Handle (e.g. @skandaa_ev)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
          <input
            type="text"
            value={keyTerms}
            onChange={(e) => setKeyTerms(e.target.value)}
            placeholder="Exact Terms (e.g. Skandaa, EV, Coimbatore)"
            className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
          />
        </div>
        {briefNotice && (
          <div className="rounded-lg border border-emerald-500/35 bg-emerald-950/30 px-3 py-1.5 text-[11px] text-emerald-200">
            {briefNotice}
          </div>
        )}
      </div>

      {/* 1-CLICK FULL AUTOPILOT HERO BAR */}
      <div className="rounded-2xl border border-emerald-500/40 bg-gradient-to-r from-emerald-950/60 via-slate-900/90 to-indigo-950/60 p-4 shadow-lg space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-emerald-300">
                <Zap className="h-3 w-3" />
                Zero-Touch Busy Mode
              </span>
              <h3 className="text-sm font-bold text-white">
                Studio Production Settings &amp; 1-Click Full Autopilot
              </h3>
            </div>
            <p className="text-xs text-slate-300">
              <strong className="text-emerald-300">All settings below apply to BOTH 1-Click Autopilot AND Step-by-Step (Tabs 2 → 3 → 4):</strong>{" "}
              <strong className="text-white">
                Folder Scan &amp; AI B-Roll Cut → Transcribe → Extract Max 1m / 2m / 3m Stories → Stitch → Storyboard → Compose &amp; Render
              </strong>
              , saves reusable AI images into{" "}
              <code className="rounded bg-slate-950 px-1.5 py-0.5 text-amber-300">B-Roll\AI_Generated_Images\</code>,
              and exports finished videos into{" "}
              <code className="rounded bg-slate-950 px-1.5 py-0.5 text-emerald-300">Final_Edited_Videos\</code> and{" "}
              <code className="rounded bg-slate-950 px-1.5 py-0.5 text-sky-300">AI_Check_Under_20MB\</code>.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {autopilotRunning ? (
              <button
                type="button"
                disabled={stoppingAutopilot}
                onClick={handleStopAutopilot}
                className="inline-flex items-center gap-2 rounded-xl bg-rose-600 px-4 py-2.5 text-xs font-bold text-white shadow-lg shadow-rose-950/50 transition hover:bg-rose-500 disabled:opacity-50"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                {stoppingAutopilot ? "Stopping & Deleting Data..." : "Stop & Delete Process Data"}
              </button>
            ) : (
              <button
                type="button"
                disabled={!workingFolder.trim() && project.assets.length === 0}
                onClick={() => handleRunFullAutopilot({ resume: false, reset: false })}
                className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-emerald-500 via-teal-500 to-indigo-500 px-4 py-2.5 text-xs font-bold text-white shadow-lg shadow-emerald-950/50 transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Zap className="h-4 w-4" />
                {singleStitchedARoll ? "Edit Single Stitched A-Roll (1-Click)" : "Run Full Autopilot (1-Click)"}
              </button>
            )}
          </div>
        </div>

        {/* Quality Selector + 720p Draft-First Approval Toggle + Auto-Save + Unused Cache Cleanup */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/70 pt-2.5 text-[11px] text-slate-300">
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-1.5">
              <span className="font-semibold text-slate-200">Output Quality:</span>
              <select
                value={masterQuality}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.value as "720p" | "1080p" | "4k";
                  setMasterQuality(next);
                  void persistStudioOptions({ master_quality: next });
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] font-medium text-white disabled:opacity-50"
              >
                <option value="720p">720p Fast Preview Only</option>
                <option value="1080p">1080p Full HD Master</option>
                <option value="4k">4K Ultra HD Master</option>
              </select>
            </label>
            {masterQuality !== "720p" && (
              <label className="inline-flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={autoRenderHQ}
                  disabled={autopilotRunning}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setAutoRenderHQ(next);
                    void persistStudioOptions({ auto_render_high_quality: next });
                  }}
                  className="h-3.5 w-3.5 accent-indigo-500"
                />
                <span>
                  <strong className="text-indigo-300">
                    Auto-render {masterQuality.toUpperCase()} immediately
                  </strong>{" "}
                  <span className="text-slate-400">
                    ({autoRenderHQ ? "no approval pause" : "unchecked = fast 720p first, wait for approval"})
                  </span>
                </span>
              </label>
            )}
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={forceVertical916}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setForceVertical916(next);
                  void persistStudioOptions({ force_vertical_9_16: next });
                }}
                className="h-3.5 w-3.5 accent-emerald-500"
              />
              <span>
                <strong className="text-emerald-300">Vertical 9:16</strong>{" "}
                <span className="text-slate-400">(auto-centers face on horizontal videos)</span>
              </span>
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={autoSaveEnabled}
                disabled={autopilotRunning}
                onChange={(e) => setAutoSaveEnabled(e.target.checked)}
                className="h-3.5 w-3.5 accent-emerald-500"
              />
              <span>
                <strong className="text-emerald-300">Auto-Save</strong> (crash recovery)
              </span>
            </label>
          </div>
          <button
            type="button"
            disabled={cleaningCaches || autopilotRunning}
            onClick={handleCleanupUnusedCaches}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1 text-[11px] text-slate-300 hover:border-slate-500 hover:text-white disabled:opacity-40"
          >
            <Trash2 className="h-3 w-3" />
            {cleaningCaches ? "Cleaning..." : "Clean Unused Caches"}
          </button>
        </div>

        {/* Pre-Render Editing Cockpit: Intensity, Subtitles, Voice Clarity, Pacing, B-Roll, Hook/CTA & Skill Pools */}
        <div className="rounded-xl border border-slate-800/80 bg-slate-950/65 p-3 space-y-3 text-[11px] text-slate-300">
          {/* Row 1: Core Editing, Subtitles, Audio & Pacing Controls */}
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {/* Editing Intensity */}
            <div className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-2 space-y-1.5">
              <div className="text-[10px] font-semibold uppercase tracking-wide text-indigo-300">
                Editing Intensity
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: "low", label: "Low", sub: "~8s" },
                    { id: "medium", label: "Medium", sub: "~4s" },
                    { id: "high", label: "High", sub: "~2.5s" },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={autopilotRunning}
                    onClick={async () => {
                      setEditingIntensity(opt.id);
                      await api.updateProject(project.id, { editing_intensity: opt.id });
                      await onRefresh();
                    }}
                    className={`rounded-md border px-1.5 py-1 text-center transition disabled:opacity-50 ${
                      editingIntensity === opt.id
                        ? "border-indigo-400 bg-indigo-600/35 text-white font-semibold"
                        : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
                    }`}
                  >
                    <div>{opt.label}</div>
                    <div className="text-[9px] opacity-75">{opt.sub}</div>
                  </button>
                ))}
              </div>
            </div>

            {/* Subtitles Language & On/Off */}
            <div className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-2 space-y-1.5">
              <div className="text-[10px] font-semibold uppercase tracking-wide text-amber-300">
                Subtitles Mode
              </div>
              <div className="grid grid-cols-3 gap-1">
                <button
                  type="button"
                  disabled={autopilotRunning}
                  onClick={async () => {
                    setSubtitlesEnabled(true);
                    setSubtitleMode("english_clause");
                    await api.updateProject(project.id, {
                      subtitles_enabled: true,
                      subtitle_mode: "english_clause",
                    });
                    await onRefresh();
                  }}
                  className={`rounded-md border px-1.5 py-1 text-center transition disabled:opacity-50 ${
                    subtitlesEnabled && subtitleMode === "english_clause"
                      ? "border-amber-400 bg-amber-500/25 text-white font-semibold"
                      : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
                  }`}
                >
                  <div>English</div>
                  <div className="text-[9px] opacity-75">Clause</div>
                </button>
                <button
                  type="button"
                  disabled={autopilotRunning}
                  onClick={async () => {
                    setSubtitlesEnabled(true);
                    setSubtitleMode("spoken_phonetic");
                    await api.updateProject(project.id, {
                      subtitles_enabled: true,
                      subtitle_mode: "spoken_phonetic",
                    });
                    await onRefresh();
                  }}
                  className={`rounded-md border px-1.5 py-1 text-center transition disabled:opacity-50 ${
                    subtitlesEnabled && subtitleMode === "spoken_phonetic"
                      ? "border-amber-400 bg-amber-500/25 text-white font-semibold"
                      : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
                  }`}
                >
                  <div>Thanglish</div>
                  <div className="text-[9px] opacity-75">Spoken</div>
                </button>
                <button
                  type="button"
                  disabled={autopilotRunning}
                  onClick={async () => {
                    setSubtitlesEnabled(false);
                    await api.updateProject(project.id, { subtitles_enabled: false });
                    await onRefresh();
                  }}
                  className={`rounded-md border px-1.5 py-1 text-center transition disabled:opacity-50 ${
                    !subtitlesEnabled
                      ? "border-rose-400 bg-rose-600/25 text-white font-semibold"
                      : "border-slate-800 bg-slate-950 text-slate-400 hover:border-slate-600"
                  }`}
                >
                  <div>Off</div>
                  <div className="text-[9px] opacity-75">None</div>
                </button>
              </div>
            </div>

            {/* Voice Clarity, Pacing, Pause Trim & Max Videos */}
            <div className="rounded-lg border border-slate-800/80 bg-slate-900/60 p-2 grid grid-cols-2 gap-1.5">
              <label className="space-y-0.5">
                <span className="block text-[10px] font-semibold text-sky-300">Voice Clarity</span>
                <select
                  value={audioPreset}
                  disabled={autopilotRunning}
                  onChange={async (e) => {
                    const next = e.target.value as AudioEnhancePreset;
                    setAudioPreset(next);
                    await api.updateProject(project.id, { audio_enhance_preset: next });
                    await onRefresh();
                  }}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[11px] text-white disabled:opacity-50"
                >
                  {AUDIO_PRESET_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-0.5">
                <span className="block text-[10px] font-semibold text-emerald-300">Pacing Speed</span>
                <select
                  value={String(pacingSpeed)}
                  disabled={autopilotRunning}
                  onChange={(e) => {
                    const next = Number(e.target.value);
                    setPacingSpeed(next);
                    void persistStudioOptions({ pacing_speed: next });
                  }}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[11px] text-white disabled:opacity-50"
                >
                  <option value="1">1.00× Normal</option>
                  <option value="1.04">1.04× Crisp</option>
                  <option value="1.06">1.06× Viral</option>
                  <option value="1.1">1.10× Fast</option>
                </select>
              </label>

              <label className="space-y-0.5">
                <span className="block text-[10px] font-semibold text-slate-300">Pause Trim</span>
                <select
                  value={String(pauseTrimSec)}
                  disabled={autopilotRunning}
                  onChange={async (e) => {
                    const val = Number(e.target.value);
                    setPauseTrimSec(val);
                    await api.updateProject(project.id, { pause_trim_sec: val });
                    await onRefresh();
                  }}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[11px] text-white disabled:opacity-50"
                >
                  <option value="0.35">0.35s Tight</option>
                  <option value="0.55">0.55s Balanced</option>
                  <option value="0.85">0.85s Natural</option>
                  <option value="1.2">1.20s Relaxed</option>
                </select>
              </label>

              <label className="space-y-0.5">
                <span className="block text-[10px] font-semibold text-slate-300">Max Videos</span>
                <select
                  value={maxShortsLimit}
                  disabled={autopilotRunning || singleStitchedARoll}
                  onChange={(e) => {
                    const next = e.target.value;
                    setMaxShortsLimit(next);
                    void persistStudioOptions({ max_shorts_limit: next });
                  }}
                  className="w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[11px] text-white disabled:opacity-50"
                >
                  <option value="auto">Auto (Max Stories)</option>
                  <option value="1">1 Video</option>
                  <option value="3">Up to 3</option>
                  <option value="5">Up to 5</option>
                  <option value="10">Up to 10</option>
                </select>
              </label>
            </div>
          </div>

          {/* Row 2: Transcription Engine, Subtitle Style, AI B-Roll Fallbacks, Split-Screen Hook & Follow CTA */}
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-slate-800/70 pt-2.5">
            <label
              className="inline-flex items-center gap-1.5"
              title="Choose Gemini Cloud STT (Flex -50% with automatic Standard fallback for best multilingual accuracy) or Local Faster-Whisper (₹0 offline, zero API errors)"
            >
              <Mic className="h-3 w-3 text-sky-400" />
              <span className="font-semibold text-sky-200">Transcription:</span>
              <select
                value={transcribeMode}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.value as "auto" | "gemini" | "whisper";
                  setTranscribeMode(next);
                  void persistStudioOptions({ transcribe_mode: next });
                }}
                className="rounded-lg border border-sky-500/35 bg-slate-900 px-2 py-0.5 text-[11px] font-medium text-white disabled:opacity-50"
              >
                <option value="auto">Gemini Cloud (Flex → Std Fallback)</option>
                <option value="whisper">Local Whisper (₹0 Offline GPU/CPU)</option>
              </select>
            </label>

            {subtitlesEnabled && (
              <label className="inline-flex items-center gap-1.5">
                <Sparkles className="h-3 w-3 text-emerald-400" />
                <span className="font-semibold text-emerald-200">Subtitle Style:</span>
                <select
                  value={subtitleStyleOverride}
                  disabled={autopilotRunning}
                  onChange={(e) => {
                    const next = e.target.value as
                      | "auto"
                      | "cinematic_dual_font"
                      | "cinematic_two_line"
                      | "cinematic_word_highlight";
                    setSubtitleStyleOverride(next);
                    void persistStudioOptions({ subtitle_style_override: next });
                  }}
                  className="rounded-lg border border-emerald-500/35 bg-slate-900 px-2 py-0.5 text-[11px] font-medium text-white disabled:opacity-50"
                >
                  <option value="auto">Auto by Video Theme</option>
                  <option value="cinematic_dual_font">Serif + Cursive Script (Travel / Editorial)</option>
                  <option value="cinematic_two_line">White + Electric Gold (Finance / Business)</option>
                  <option value="cinematic_word_highlight">Inline Mixed-Font Word Highlight</option>
                </select>
              </label>
            )}

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="When no matching B-roll video exists in your folder, generate a photorealistic image via Gemini API and save it permanently inside B-Roll\AI_Generated_Images\ for ₹0 reuse"
            >
              <input
                type="checkbox"
                checked={allowPaidAiBroll}
                disabled={autopilotRunning}
                onChange={async (e) => {
                  const checked = e.target.checked;
                  setAllowPaidAiBroll(checked);
                  await api.updateProject(project.id, { allow_paid_ai_broll: checked });
                  await onRefresh();
                }}
                className="h-3.5 w-3.5 accent-emerald-500"
              />
              <span>
                <strong className="text-emerald-300">Paid AI Image B-Roll</strong>{" "}
                <span className="text-slate-400">(fallback if no clip matches)</span>
              </span>
            </label>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="Animates generated AI images into real moving MP4 B-roll via Gemini Omni 1.2 Flash (~$0.07/s at 720p) and permanently saves them in B-Roll\AI_Generated_Videos\ for ₹0 future reuse"
            >
              <input
                type="checkbox"
                checked={enableVeoBroll}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setEnableVeoBroll(next);
                  if (typeof window !== "undefined") {
                    window.localStorage.setItem("studio_enable_ai_video_broll", next ? "1" : "0");
                  }
                  void persistStudioOptions({ enable_veo_broll: next });
                }}
                className="h-3.5 w-3.5 accent-amber-500"
              />
              <span>
                <strong className="text-amber-300">AI Image → Moving Video (Omni 1.2 Flash)</strong>{" "}
                <span className="text-slate-400">(~₹6/s · saves in AI_Generated_Videos\)</span>
              </span>
            </label>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="Adds a 0-3s top moving B-roll hook banner with bold headline, racing red progress bar & light-leak transition"
            >
              <input
                type="checkbox"
                checked={enableSplitScreenHook}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setEnableSplitScreenHook(next);
                  void persistStudioOptions({ enable_split_screen_hook: next });
                }}
                className="h-3.5 w-3.5 accent-sky-500"
              />
              <span>
                <strong className="text-sky-300">0–3s Split-Screen Hook</strong>
              </span>
            </label>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="Pauses narration at 1–2 story moments (2–4 in 2–3m videos) to play REAL camera B-roll / montages (cake cutting, laughing, hugs, welcoming, demos) with natural sound & music swell. Strictly uses REAL B-roll clips only — NEVER AI images or AI videos."
            >
              <input
                type="checkbox"
                checked={enableStoryBreatherPauses}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setEnableStoryBreatherPauses(next);
                  void persistStudioOptions({ enable_story_breather_pauses: next });
                }}
                className="h-3.5 w-3.5 accent-emerald-400"
              />
              <span>
                <strong className="text-emerald-300">Story-Breathing B-Roll Pauses</strong>{" "}
                <span className="text-slate-400">(Real B-roll only · never AI)</span>
              </span>
            </label>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="Snapshots every edit frame BEFORE full render, runs pixel + Gemini Vision QA checks, auto-fixes placement/contrast/clipping, and saves a per-edit QA report"
            >
              <input
                type="checkbox"
                checked={enableVisualQa}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setEnableVisualQa(next);
                  void persistStudioOptions({ enable_visual_qa: next });
                }}
                className="h-3.5 w-3.5 accent-cyan-400"
              />
              <span>
                <strong className="text-cyan-300">Pre-Render AI Visual QA</strong>{" "}
                <span className="text-slate-400">(auto-check & fix edits before encode)</span>
              </span>
            </label>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="Saves a complete non-destructive DaVinci Resolve editable project (FCPXML 1.10 + transparent ProRes 4444 alpha MOVs for every graphic/object + B-roll/AI images/videos + individual SFX & music WAVs + editable titles/SRT + 3D .cube LUTs) inside DaVinci_Resolve_Exports\"
            >
              <input
                type="checkbox"
                checked={exportDavinciPackage}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setExportDavinciPackage(next);
                  if (typeof window !== "undefined") {
                    window.localStorage.setItem("studio_export_davinci_package", next ? "1" : "0");
                  }
                  void persistStudioOptions({ export_davinci_package: next });
                }}
                className="h-3.5 w-3.5 accent-violet-500"
              />
              <span>
                <strong className="text-violet-300">DaVinci Resolve Project</strong>{" "}
                <span className="text-slate-400">(editable layers, alpha MOVs, LUT, SFX, SRT · ₹0)</span>
              </span>
            </label>

            <label
              className="inline-flex cursor-pointer items-center gap-1.5"
              title="Adds a compact animated Follow -> Following social pill above captions in the final 2.4s"
            >
              <input
                type="checkbox"
                checked={enableFollowCta}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setEnableFollowCta(next);
                  void persistStudioOptions({ enable_follow_cta: next });
                }}
                className="h-3.5 w-3.5 accent-pink-500"
              />
              <span>
                <strong className="text-pink-300">Follow CTA Pill</strong>
              </span>
            </label>

            {enableFollowCta && (
              <input
                type="text"
                value={followHandle}
                disabled={autopilotRunning}
                onChange={(e) => setFollowHandle(e.target.value)}
                onBlur={() => void persistStudioOptions({ follow_handle: followHandle.trim() })}
                placeholder="@your_handle (optional)"
                className="w-40 rounded-lg border border-slate-700 bg-slate-900 px-2 py-0.5 text-[11px] text-white placeholder:text-slate-500 disabled:opacity-50"
              />
            )}
          </div>

          {/* Row 3: Skill Pool & Visual Look Selector (All 9 Pools) */}
          <div className="space-y-1.5 border-t border-slate-800/70 pt-2.5">
            <div className="text-[10px] font-semibold uppercase tracking-wide text-fuchsia-300">
              Skill Pool &amp; Visual Style
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(
                [
                  {
                    id: "ai_all_combined",
                    label: "✨ AI All-Combined (Default)",
                    hint: "All 166 skills + Auto-SFX + Face/BG depth",
                    active: "border-indigo-400 bg-gradient-to-r from-indigo-600/50 via-fuchsia-600/40 to-amber-500/40 text-white",
                  },
                  {
                    id: "simple_clean",
                    label: "Simple Clean",
                    hint: "Minimal pills & badges",
                    active: "border-emerald-400 bg-emerald-600/30 text-white",
                  },
                  {
                    id: "fancy_colorful",
                    label: "Fancy Colorful",
                    hint: "Glass & neon mixed",
                    active: "border-fuchsia-400 bg-fuchsia-600/35 text-white",
                  },
                  {
                    id: "agency_pro",
                    label: "Agency Pro",
                    hint: "Filmic grade + broadcast voice + behind-head FX",
                    active: "border-amber-400 bg-gradient-to-r from-red-600/50 to-amber-500/40 text-white",
                  },
                  {
                    id: "eclipse_poster",
                    label: "Eclipse (13)",
                    hint: "B&W + Red moving posters",
                    active: "border-red-500 bg-red-700/45 text-white",
                  },
                  {
                    id: "lightbox_editorial",
                    label: "Lightbox (7)",
                    hint: "Paper, glass, receipt & stopwatch",
                    active: "border-rose-400 bg-rose-600/40 text-white",
                  },
                  {
                    id: "vlog_cinematic",
                    label: "Vlog Edits (6)",
                    hint: "Warm LUT + gold titles + real SFX",
                    active: "border-yellow-400 bg-gradient-to-r from-violet-700/45 to-amber-500/40 text-white",
                  },
                  {
                    id: "amethyst_glass",
                    label: "Amethyst (8)",
                    hint: "Lavender 3D glass posters",
                    active: "border-purple-400 bg-gradient-to-r from-purple-600/50 to-fuchsia-500/40 text-white",
                  },
                  {
                    id: "gym_hype",
                    label: "Gym Edits (7)",
                    hint: "Teal LUT + B&W strobe + red Anton",
                    active: "border-teal-400 bg-gradient-to-r from-teal-700/50 to-red-700/45 text-white",
                  },
                ] as { id: VisualStyleMode; label: string; hint: string; active: string }[]
              ).map((pool) => {
                const isSelected = (project.visual_style_mode || "ai_all_combined") === pool.id;
                return (
                  <button
                    key={pool.id}
                    type="button"
                    disabled={autopilotRunning}
                    title={pool.hint}
                    onClick={async () => {
                      const patch: Parameters<typeof api.updateProject>[1] = { visual_style_mode: pool.id };
                      if (pool.id === "agency_pro") {
                        patch.audio_enhance_preset = "agency_broadcast";
                        setAudioPreset("agency_broadcast");
                      }
                      await api.updateProject(project.id, patch);
                      await onRefresh();
                    }}
                    className={`rounded-lg border px-2.5 py-1 text-[11px] font-semibold transition disabled:opacity-50 ${
                      isSelected
                        ? pool.active
                        : "border-slate-800 bg-slate-900/80 text-slate-300 hover:border-slate-600 hover:text-white"
                    }`}
                  >
                    {pool.label}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Unified Top-40 ColorHunt Palette Picker (Autopilot Tab) */}
          <div className="border-t border-slate-800/70 pt-2">
            <ColorPaletteSelector
              value={project.color_palette_id || "auto"}
              disabled={autopilotRunning}
              onChange={async (paletteId) => {
                await api.updateProject(project.id, { color_palette_id: paletteId });
                await onRefresh();
              }}
            />
          </div>

          {/* Already-Stitched Single A-Roll Direct Upload / Mode Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-2">
            <label className="inline-flex cursor-pointer items-center gap-1.5">
              <input
                type="checkbox"
                checked={singleStitchedARoll}
                disabled={autopilotRunning}
                onChange={(e) => {
                  const next = e.target.checked;
                  setSingleStitchedARoll(next);
                  void persistStudioOptions({ single_stitched_aroll: next });
                }}
                className="h-3.5 w-3.5 accent-indigo-500"
              />
              <span>
                <strong className="text-indigo-300">Single Stitched A-Roll Mode</strong>{" "}
                <span className="text-slate-400">
                  (Already cut/stitched video? Skip splitting — keep video uncut &amp; add Theme Subtitles, Moving B-Roll, Hook &amp; CTA)
                </span>
              </span>
            </label>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={autopilotRunning || uploadingSingleARoll}
                onClick={handlePickSingleStitchedARoll}
                className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-500/45 bg-indigo-950/60 px-2.5 py-1 text-[11px] font-semibold text-indigo-200 hover:bg-indigo-600 hover:text-white disabled:opacity-40"
              >
                <FolderOpen className="h-3 w-3" />
                {uploadingSingleARoll ? "Linking..." : "Pick Local Stitched A-Roll"}
              </button>
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:border-indigo-400 hover:text-white">
                <Upload className="h-3 w-3" />
                <span>Upload File</span>
                <input
                  type="file"
                  accept="video/*"
                  disabled={autopilotRunning || uploadingSingleARoll}
                  onChange={handleUploadSingleStitchedFile}
                  className="hidden"
                />
              </label>
            </div>
          </div>
        </div>

        {/* 720P DRAFT APPROVAL GATE -> APPROVE WINNERS FOR 1080P / 4K MASTER (₹0 AI COST!) */}
        {previewManifest && previewManifest.items.length > 0 && previewManifest.awaiting_hq_approval && !autopilotRunning && (
          <div className="rounded-xl border border-indigo-500/45 bg-indigo-950/30 p-3.5 space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-0.5">
                <p className="font-bold text-indigo-200">
                  🎬 720p Previews Ready for Approval ({previewManifest.items.length} video(s) saved in{" "}
                  <code className="text-sky-300">AI_Check_Under_20MB\</code>)
                </p>
                <p className="text-[11px] text-slate-300">
                  Preview the fast 720p drafts below, tick only the winners you want, and render High-Quality masters at{" "}
                  <strong className="text-emerald-300">₹0 extra AI cost</strong>!
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    const allChecked = previewManifest.items.every((it) => approvedHqIds[it.short_id]);
                    const next: Record<string, boolean> = {};
                    for (const it of previewManifest.items) next[it.short_id] = !allChecked;
                    setApprovedHqIds(next);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-[11px] text-slate-200 hover:border-slate-500"
                >
                  Toggle All
                </button>
                <select
                  value={hqUpgradeQuality}
                  onChange={(e) => setHqUpgradeQuality(e.target.value as "1080p" | "4k")}
                  className="rounded-lg border border-indigo-500/40 bg-slate-950 px-2 py-1.5 text-[11px] font-semibold text-white"
                >
                  <option value="1080p">1080p Full HD</option>
                  <option value="4k">4K Ultra HD</option>
                </select>
                <button
                  type="button"
                  onClick={handleRenderApprovedHQ}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-bold text-white shadow hover:bg-emerald-500"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Approve &amp; Render{" "}
                  {previewManifest.items.filter((it) => approvedHqIds[it.short_id]).length} {hqUpgradeQuality.toUpperCase()}{" "}
                  Master(s) (₹0 AI)
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
              {previewManifest.items.map((it) => {
                const checked = Boolean(approvedHqIds[it.short_id]);
                const isWatching = watchingShortId === it.short_id;
                const videoSrc = mediaUrl(it.preview_url || null);
                return (
                  <div
                    key={it.short_id}
                    className={`rounded-lg border p-2.5 space-y-2 transition ${
                      it.hq_rendered
                        ? "border-emerald-500/40 bg-emerald-950/20"
                        : checked
                          ? "border-indigo-500/45 bg-slate-950/85"
                          : "border-slate-800 bg-slate-950/45 opacity-65"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <label className="inline-flex cursor-pointer items-center gap-2 min-w-0">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) =>
                            setApprovedHqIds((prev) => ({ ...prev, [it.short_id]: e.target.checked }))
                          }
                          className="h-3.5 w-3.5 accent-emerald-500 shrink-0"
                        />
                        <span className="truncate font-semibold text-slate-100">
                          {String(it.index).padStart(2, "0")}. {it.title}
                        </span>
                      </label>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <span className="font-mono text-[10px] text-slate-400">
                          {it.duration_sec}s · {it.preview_mb ?? it.ai_check_mb ?? 0}MB
                        </span>
                        {it.hq_rendered ? (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-bold text-emerald-300">
                            ✓ {(it.hq_quality || "HQ").toUpperCase()} ({it.final_mb}MB)
                          </span>
                        ) : (
                          <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-sky-300">
                            720p Draft
                          </span>
                        )}
                        {it.visual_qa && it.visual_qa.total_edits_checked > 0 && (
                          <button
                            type="button"
                            onClick={() =>
                              setInspectingQaShortId(inspectingQaShortId === it.short_id ? null : it.short_id)
                            }
                            className="rounded border border-cyan-500/40 bg-cyan-950/40 px-1.5 py-0.5 text-[10px] font-semibold text-cyan-200 hover:border-cyan-400"
                            title={it.visual_qa.summary}
                          >
                            QA {it.visual_qa.overall_score.toFixed(1)} ·{" "}
                            {it.visual_qa.fixed_count + it.visual_qa.dropped_count > 0
                              ? `${it.visual_qa.fixed_count + it.visual_qa.dropped_count} fixed`
                              : "Clean"}
                          </button>
                        )}
                        {it.davinci_package_dir ? (
                          <span
                            className="rounded border border-violet-500/40 bg-violet-950/50 px-1.5 py-0.5 text-[10px] font-semibold text-violet-200"
                            title={`DaVinci Resolve project saved at: ${it.davinci_package_dir}`}
                          >
                            ✓ Resolve Ready
                          </span>
                        ) : (
                          <button
                            type="button"
                            disabled={exportingDavinciShortId === it.short_id}
                            onClick={async () => {
                              setError(null);
                              setExportingDavinciShortId(it.short_id);
                              try {
                                const res = await api.exportDavinciPackage(project.id, it.composition_version, true);
                                setNotice(
                                  `DaVinci Resolve package exported to: ${res.package_dir} (${res.alpha_overlay_clips_count ?? 0} alpha MOVs, ${res.broll_clips_count ?? 0} B-roll, ${res.sfx_files_count ?? 0} SFX, ${res.luts_count ?? 0} LUTs)`
                                );
                                if (res.download_zip_url) {
                                  window.open(api.davinciDownloadUrl(res.download_zip_url), "_blank");
                                }
                              } catch (err) {
                                setError(err instanceof Error ? err.message : "DaVinci Resolve export failed");
                              } finally {
                                setExportingDavinciShortId(null);
                              }
                            }}
                            className="rounded border border-violet-500/40 bg-violet-950/35 px-1.5 py-0.5 text-[10px] font-semibold text-violet-200 hover:bg-violet-600 hover:text-white disabled:opacity-50"
                            title="Export full DaVinci Resolve editable project (FCPXML + Alpha MOVs + LUT + SFX + SRT)"
                          >
                            {exportingDavinciShortId === it.short_id ? "Exporting..." : "DaVinci"}
                          </button>
                        )}
                        {videoSrc && (
                          <button
                            type="button"
                            onClick={() => setWatchingShortId(isWatching ? null : it.short_id)}
                            className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-[10px] text-indigo-300 hover:border-indigo-400"
                          >
                            {isWatching ? "Hide" : "Watch"}
                          </button>
                        )}
                      </div>
                    </div>
                    {inspectingQaShortId === it.short_id && it.visual_qa && (
                      <div className="rounded-lg border border-cyan-500/30 bg-slate-900/90 p-2.5 space-y-2 text-[10px]">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="font-semibold text-cyan-200">
                            Pre-Render AI Visual QA ({it.visual_qa.rounds_run} round
                            {it.visual_qa.rounds_run > 1 ? "s" : ""} ·{" "}
                            {it.visual_qa.ai_critic_used ? "Code + Gemini Vision" : "Code Guard"})
                          </span>
                          <span className="text-slate-300">
                            {it.visual_qa.passed_count} OK · {it.visual_qa.fixed_count} auto-fixed ·{" "}
                            {it.visual_qa.dropped_count} dropped
                          </span>
                        </div>
                        <p className="text-slate-300">{it.visual_qa.summary}</p>
                        {(it.visual_qa.before_sheet_url || it.visual_qa.after_sheet_url) && (
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                            {it.visual_qa.before_sheet_url && (
                              <a
                                href={mediaUrl(it.visual_qa.before_sheet_url) || "#"}
                                target="_blank"
                                rel="noreferrer"
                                className="block rounded border border-slate-700 bg-slate-950 p-1 hover:border-cyan-400"
                              >
                                <span className="block text-[9px] text-slate-400 mb-1">
                                  Before Auto-Fix (click to zoom)
                                </span>
                                <img
                                  src={mediaUrl(it.visual_qa.before_sheet_url) || ""}
                                  alt="Before QA contact sheet"
                                  className="w-full max-h-40 object-contain rounded"
                                />
                              </a>
                            )}
                            {it.visual_qa.after_sheet_url && (
                              <a
                                href={mediaUrl(it.visual_qa.after_sheet_url) || "#"}
                                target="_blank"
                                rel="noreferrer"
                                className="block rounded border border-emerald-500/40 bg-slate-950 p-1 hover:border-emerald-400"
                              >
                                <span className="block text-[9px] text-emerald-300 mb-1">
                                  After Auto-Fix (click to zoom)
                                </span>
                                <img
                                  src={mediaUrl(it.visual_qa.after_sheet_url) || ""}
                                  alt="After QA contact sheet"
                                  className="w-full max-h-40 object-contain rounded"
                                />
                              </a>
                            )}
                          </div>
                        )}
                        {it.visual_qa.tile_reports && it.visual_qa.tile_reports.length > 0 && (
                          <div className="max-h-40 overflow-y-auto space-y-1 border-t border-slate-800 pt-1.5">
                            {it.visual_qa.tile_reports.map((tr) => (
                              <div
                                key={`${tr.event_id}-${tr.tile_index}`}
                                className="flex items-start justify-between gap-2 rounded bg-slate-950/70 px-2 py-1"
                              >
                                <div className="min-w-0">
                                  <span className="font-mono text-slate-400">
                                    #{String(tr.tile_index).padStart(2, "0")} {tr.timestamp_sec}s{" "}
                                  </span>
                                  <span className="font-semibold text-slate-200">{tr.effect_id}</span>
                                  <p className="text-slate-400 truncate" title={tr.feedback}>
                                    {tr.feedback}
                                  </p>
                                </div>
                                <span
                                  className={`shrink-0 rounded px-1.5 py-0.5 text-[9px] font-bold uppercase ${
                                    tr.status === "pass"
                                      ? "bg-emerald-500/20 text-emerald-300"
                                      : tr.status === "fixed"
                                        ? "bg-amber-500/20 text-amber-300"
                                        : "bg-rose-500/20 text-rose-300"
                                  }`}
                                >
                                  {tr.status}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                    {isWatching && videoSrc && (
                      <video
                        src={videoSrc}
                        controls
                        className="w-full max-h-64 rounded-lg bg-black object-contain"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* CRASH / POWER-OUTAGE RESUME vs RESTART CHOICE PROMPT */}
        {resumableCheckpoint && !autopilotRunning && (
          <div className="rounded-xl border border-amber-500/50 bg-amber-950/35 p-3.5 space-y-2.5">
            <div className="space-y-1">
              <p className="text-xs font-bold text-amber-200">
                ⚡ Previous Autopilot Progress Found (Interrupted at Stage:{" "}
                <span className="uppercase">{resumableCheckpoint.current_stage || "in progress"}</span> ·{" "}
                {Math.round((resumableCheckpoint.current_progress || 0) * 100)}%)
              </p>
              <p className="text-[11px] text-amber-100/80">
                Saved {resumableCheckpoint.outputs?.length || 0}
                {resumableCheckpoint.total_shorts ? `/${resumableCheckpoint.total_shorts}` : ""} rendered video(s)
                {resumableCheckpoint.completed_stages?.length
                  ? ` · Completed stages: ${resumableCheckpoint.completed_stages.join(", ")}`
                  : ""}
                . Do you want to continue from where you left off or restart cleanly from scratch?
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => handleRunFullAutopilot({ resume: true, reset: false })}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-bold text-white hover:bg-emerald-500"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                Resume From Where Left Off
              </button>
              <button
                type="button"
                onClick={() => handleRunFullAutopilot({ resume: false, reset: true })}
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/50 bg-slate-950/80 px-3.5 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-950/60"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Restart From Scratch (Delete Partial Data)
              </button>
            </div>
          </div>
        )}

        <JobProgressBar
          jobId={autopilotJobId}
          projectId={project.id}
          variant="autopilot"
          isStarting={autopilotRunning && !autopilotJobId}
          startingTitle={
            autopilotRunKind === "hq" ? "Starting High-Quality Master Render" : "Starting 1-Click Full Autopilot"
          }
          startingMessage={
            autopilotRunKind === "hq"
              ? `Preparing approved videos for ${hqUpgradeQuality.toUpperCase()} master render (₹0 AI cost)...`
              : "Saving folder settings & launching Full Autopilot pipeline..."
          }
          modeBadge={
            autopilotRunKind === "hq"
              ? `${hqUpgradeQuality.toUpperCase()} HQ Master (₹0 AI)`
              : masterQuality === "720p"
                ? "720p Fast Preview"
                : autoRenderHQ
                  ? `Direct ${masterQuality.toUpperCase()} Master`
                  : `720p Draft-First → ${masterQuality.toUpperCase()} Approval`
          }
          onTerminal={async () => {
            setAutopilotRunning(false);
            await loadAll();
          }}
          onComplete={async (finishedJob) => {
            setAutopilotRunning(false);
            await onRefresh();
            await loadAll();
            const res = finishedJob.result as
              | {
                  final_edited_folder?: string;
                  ai_check_under_20mb_folder?: string;
                  davinci_exports_folder?: string | null;
                  awaiting_hq_approval?: boolean;
                  total_rendered?: number;
                  total_planned?: number;
                  outputs?: {
                    index: number;
                    title: string;
                    duration_sec: number;
                    final_mb: number;
                    ai_check_mb: number;
                    final_path: string;
                    ai_check_path: string;
                    davinci_package_dir?: string;
                    davinci_fcpxml_path?: string;
                  }[];
                  errors?: { short_id: string; title: string; error: string }[];
                }
              | undefined;
            if (res && res.final_edited_folder) {
              if (res.awaiting_hq_approval) {
                setAutopilotReport(null);
                setNotice(
                  `720p Previews ready! Review the ${res.total_rendered || 0} draft(s) above and approve winners to render High-Quality masters at ₹0 extra AI cost.`
                );
              } else {
                setAutopilotReport({
                  final_edited_folder: res.final_edited_folder,
                  ai_check_under_20mb_folder: res.ai_check_under_20mb_folder || "",
                  davinci_exports_folder: res.davinci_exports_folder || null,
                  total_rendered: res.total_rendered || 0,
                  total_planned: res.total_planned || 0,
                  outputs: res.outputs || [],
                  errors: res.errors || [],
                });
                setNotice(
                  `Autopilot finished! Saved ${res.total_rendered || 0} edited video(s) into Final_Edited_Videos and AI_Check_Under_20MB${res.davinci_exports_folder ? " + DaVinci_Resolve_Exports" : ""}.`
                );
              }
            }
          }}
        />

        {autopilotReport && (
          <div className="rounded-xl border border-emerald-500/30 bg-slate-950/80 p-3 space-y-2 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold text-emerald-300">
                ✓ {autopilotReport.total_rendered}/{autopilotReport.total_planned} Video(s) Exported Successfully
              </span>
              <div className="flex flex-wrap gap-2 text-[11px] font-mono">
                <span className="rounded bg-emerald-950/60 border border-emerald-500/30 px-2 py-0.5 text-emerald-200">
                  Full Masters: {autopilotReport.final_edited_folder}
                </span>
                <span className="rounded bg-sky-950/60 border border-sky-500/30 px-2 py-0.5 text-sky-200">
                  &lt;20MB AI Check: {autopilotReport.ai_check_under_20mb_folder}
                </span>
                {autopilotReport.davinci_exports_folder && (
                  <span className="rounded bg-violet-950/60 border border-violet-500/40 px-2 py-0.5 text-violet-200">
                    DaVinci Resolve: {autopilotReport.davinci_exports_folder}
                  </span>
                )}
              </div>
            </div>
            {autopilotReport.outputs.length > 0 && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-1.5 pt-1">
                {autopilotReport.outputs.map((item) => (
                  <div
                    key={item.index}
                    className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/80 px-2.5 py-1.5 text-[11px]"
                  >
                    <span className="truncate font-medium text-slate-200">
                      {String(item.index).padStart(2, "0")}. {item.title} ({item.duration_sec}s)
                    </span>
                    <span className="shrink-0 font-mono text-slate-400">
                      Full {item.final_mb}MB · AI {item.ai_check_mb}MB
                    </span>
                  </div>
                ))}
              </div>
            )}
            {autopilotReport.errors && autopilotReport.errors.length > 0 && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-950/30 p-2.5 space-y-1 text-[11px] text-amber-200">
                <p className="font-semibold text-amber-300">
                  {autopilotReport.errors.length} video(s) skipped due to render error:
                </p>
                {autopilotReport.errors.map((errItem) => (
                  <p key={errItem.short_id} className="font-mono text-[10px] text-amber-200/90 break-words">
                    • {errItem.title}: {errItem.error}
                  </p>
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {notice && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-4 py-3 text-xs text-emerald-200">
          <span className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            {notice}
          </span>
          <div className="flex items-center gap-2">
            {onContinueNext && (project.assets.length > 0 || totalWorking > 0) && (
              <button
                type="button"
                onClick={onContinueNext}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-bold text-white shadow hover:bg-emerald-500"
              >
                Continue to 2. Script &amp; Shorts
                <ArrowRight className="h-3.5 w-3.5" />
              </button>
            )}
            <button type="button" onClick={() => setNotice(null)} className="text-emerald-300/70 hover:text-white">
              Dismiss
            </button>
          </div>
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/35 px-4 py-2.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Row 1: Brand Profile + 3-Folder Self-Contained Intelligence Vault */}
      <div className="grid gap-4 lg:grid-cols-12">
        <section className="lg:col-span-7 rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <FolderOpen className="h-4 w-4 text-sky-400" />
                3-Folder Smart Media Vault &amp; Client Brand Profile
              </h2>
              <p className="text-xs text-slate-400">
                Each folder stores its own <code className="font-mono text-slate-300">_ai_studio_intel\</code> cache.
                Already-analyzed clips cost <strong className="text-emerald-300">₹0</strong> forever.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setShowNewBrand((v) => !v)}
              className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-950/40 px-2.5 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-600 hover:text-white"
            >
              <Plus className="h-3.5 w-3.5" />
              New Brand
            </button>
          </div>

          {/* Brand Profile Row */}
          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/70 p-3">
            <Building2 className="h-4 w-4 text-indigo-400 shrink-0" />
            <span className="text-xs font-medium text-slate-300">Client / Brand:</span>
            <select
              value={brandId}
              onChange={(e) => handleBrandChange(e.target.value)}
              className="min-w-[180px] flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
            >
              <option value="">Default Workspace (15-video rotation)</option>
              {brands.map((b) => (
                <option key={b.brand_id} value={b.brand_id}>
                  {b.name} (Rotates every {b.rotation_window_videos} videos)
                </option>
              ))}
            </select>
            <span className="text-[11px] text-slate-400">
              Auto-rotates graphics across last 15 videos for this client
            </span>
          </div>

          {showNewBrand && (
            <form
              onSubmit={handleCreateBrand}
              className="flex flex-wrap items-center gap-2 rounded-xl border border-indigo-500/40 bg-indigo-950/20 p-3 text-xs"
            >
              <input
                type="text"
                value={newBrandName}
                onChange={(e) => setNewBrandName(e.target.value)}
                placeholder="Brand Name (e.g., BNI Chapter, Hyundai Showroom)"
                className="min-w-[200px] flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-white"
              />
              <label className="flex items-center gap-1 text-slate-300">
                Primary
                <input
                  type="color"
                  value={newBrandPrimary}
                  onChange={(e) => setNewBrandPrimary(e.target.value)}
                  className="h-6 w-7 cursor-pointer rounded bg-transparent"
                />
              </label>
              <label className="flex items-center gap-1 text-slate-300">
                Accent
                <input
                  type="color"
                  value={newBrandAccent}
                  onChange={(e) => setNewBrandAccent(e.target.value)}
                  className="h-6 w-7 cursor-pointer rounded bg-transparent"
                />
              </label>
              <button
                type="submit"
                className="rounded-lg bg-indigo-600 px-3 py-1.5 font-semibold text-white hover:bg-indigo-500"
              >
                Save Brand
              </button>
            </form>
          )}

          {/* 3 Native Folder Pickers */}
          <div className="space-y-2.5 text-xs">
            {/* 1. Working Folder */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => pickFolder("working")}
                className="inline-flex w-44 shrink-0 items-center justify-center gap-1.5 rounded-xl border border-sky-500/40 bg-sky-950/40 px-3 py-2 font-semibold text-sky-200 hover:bg-sky-600 hover:text-white"
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Working Folder
              </button>
              <input
                type="text"
                value={workingFolder}
                onChange={(e) => setWorkingFolder(e.target.value)}
                placeholder="e.g. D:\BNI Hyundai Shoot (current project footage)"
                className="min-w-[200px] flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-200"
              />
            </div>

            {/* 2. Shared B-Roll Folder */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => pickFolder("broll")}
                className="inline-flex w-44 shrink-0 items-center justify-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-950/40 px-3 py-2 font-semibold text-emerald-200 hover:bg-emerald-600 hover:text-white"
              >
                <Film className="h-3.5 w-3.5" />
                Shared B-Roll Folder
              </button>
              <input
                type="text"
                value={brollFolder}
                onChange={(e) => setBrollFolder(e.target.value)}
                placeholder="e.g. D:\Shared_B_Rolls (reused across projects + auto-saves new B-rolls)"
                className="min-w-[200px] flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-200"
              />
            </div>

            {/* 3. Comedy Memes Folder */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => pickFolder("comedy_memes")}
                className="inline-flex w-44 shrink-0 items-center justify-center gap-1.5 rounded-xl border border-amber-500/40 bg-amber-950/40 px-3 py-2 font-semibold text-amber-200 hover:bg-amber-600 hover:text-white"
              >
                <Laugh className="h-3.5 w-3.5" />
                Comedy Memes Folder
              </button>
              <input
                type="text"
                value={comedyFolder}
                onChange={(e) => setComedyFolder(e.target.value)}
                placeholder="e.g. D:\Comedy_Memes (auto pauses A-roll & plays meme dialogue!)"
                className="min-w-[200px] flex-1 rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-200"
              />
            </div>
          </div>

          {/* Scan & Pre-Triage Action Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-300">
                <Mic className="mr-1 inline h-3 w-3 text-sky-400" />
                Dialogue: <strong className="text-white">{totalDialogue}</strong>
              </span>
              <span className="rounded-full border border-emerald-500/30 bg-emerald-950/30 px-2.5 py-1 text-emerald-200">
                <Film className="mr-1 inline h-3 w-3" />
                Shared B-Rolls: <strong className="text-white">{totalSharedBroll}</strong>
                {totalPureBroll > 0 ? ` (+${totalPureBroll} silent in working)` : ""}
              </span>
              <span className="rounded-full border border-amber-500/30 bg-amber-950/30 px-2.5 py-1 text-amber-200">
                <Laugh className="mr-1 inline h-3 w-3" />
                Comedy Memes: <strong className="text-white">{totalComedyMemes}</strong>
              </span>
              {totalWorking > 0 && (
                <span className="text-slate-500">({totalWorking} working indexed)</span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={savingFolders}
                onClick={handleSaveFolderPaths}
                className="rounded-xl border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
              >
                {savingFolders ? "Saving..." : "Save Paths"}
              </button>
              <button
                type="button"
                onClick={handleScanFolders}
                className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
              >
                <Sparkles className="h-3.5 w-3.5" />
                Scan &amp; AI Segregate B-Rolls (Cached = ₹0)
              </button>
              {onContinueNext && (project.assets.length > 0 || totalWorking > 0) && (
                <button
                  type="button"
                  onClick={onContinueNext}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-bold text-white shadow hover:bg-emerald-500"
                >
                  Next: 2. Script &amp; Shorts
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>

          <p className="rounded-lg border border-slate-800/80 bg-slate-950/60 px-3 py-2 text-[11px] text-slate-400">
            <strong className="text-indigo-300">Auto AI Video Segregator:</strong> Watches uploaded/scanned raw clips in
            75s chunks (video + audio via Gemini 3.8 Flash Flex) and automatically cuts ≥7/10 B-roll highlights into
            your Shared B-Roll Folder. Delete any unwanted cut directly in Windows Explorer — cached fingerprints ensure
            deleted clips are never recreated.
          </p>

          <JobProgressBar
            jobId={scanJobId}
            onComplete={async () => {
              await onRefresh();
              await loadAll();
              setNotice(
                "Folder scan complete! Working clips are linked, B-rolls extracted & indexed clip-by-clip — ready for Step 2: Script & Shorts."
              );
            }}
          />
        </section>

        {/* Column 2: Stage-Mic Audio Enhancer + Flex & Cost Safeguards */}
        <section className="lg:col-span-5 flex flex-col gap-4">
          {/* Stage-Mic & Hall Speech Enhancement Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <Volume2 className="h-4 w-4 text-emerald-400" />
                Stage-Mic &amp; Hall Dialogue Enhancer
              </h3>
              <span className="rounded-full bg-emerald-950/60 border border-emerald-500/40 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                ₹0 Local DSP
              </span>
            </div>

            <div className="space-y-1.5">
              {AUDIO_PRESET_OPTIONS.map((opt) => {
                const active = audioPreset === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => handleAudioPresetChange(opt.id)}
                    className={`w-full rounded-xl border px-3 py-2 text-left transition ${
                      active
                        ? "border-emerald-500/60 bg-emerald-950/35 text-white"
                        : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <div className="text-xs font-semibold">{opt.label}</div>
                    <div className="text-[11px] text-slate-400">{opt.desc}</div>
                  </button>
                );
              })}
            </div>

            <div className="flex items-center justify-between gap-2 pt-1">
              <button
                type="button"
                disabled={auditioning}
                onClick={handleAuditionAudio}
                className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/50 bg-emerald-950/40 px-3 py-1.5 text-xs font-semibold text-emerald-200 hover:bg-emerald-600 hover:text-white disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${auditioning ? "animate-spin" : ""}`} />
                {auditioning ? "Rendering 6s A/B..." : "Audition 6s Before / After Audio (₹0)"}
              </button>
            </div>

            {abPreview && (
              <div className="grid grid-cols-2 gap-2 rounded-xl border border-slate-800 bg-slate-950 p-2.5 text-[11px]">
                <div className="space-y-1">
                  <span className="font-semibold text-slate-400">Before (Raw Mic)</span>
                  {abPreview.before_url && (
                    <audio controls src={mediaUrl(abPreview.before_url) || undefined} className="h-8 w-full" />
                  )}
                </div>
                <div className="space-y-1">
                  <span className="font-semibold text-emerald-300">After ({abPreview.preset})</span>
                  {abPreview.after_url && (
                    <audio controls src={mediaUrl(abPreview.after_url) || undefined} className="h-8 w-full" />
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Flex API + Spend Cap Cost Guardrails */}
          {billing && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3 text-xs">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Zap className="h-4 w-4 text-amber-400" />
                  Gemini Flex Cost Controls
                </h3>
                <span className="rounded-full bg-amber-950/50 border border-amber-500/40 px-2 py-0.5 text-[10px] font-bold text-amber-300">
                  {billing.service_tier === "flex" ? "FLEX 50% OFF ON" : "STANDARD TIER"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <label className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 cursor-pointer">
                  <span className="text-slate-200 font-medium">Flex Tier (50% Off)</span>
                  <input
                    type="checkbox"
                    disabled={savingBilling}
                    checked={billing.service_tier === "flex"}
                    onChange={(e) => updateBilling({ service_tier: e.target.checked ? "flex" : "standard" })}
                    className="h-4 w-4 accent-amber-500"
                  />
                </label>

                <label className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-950 px-3 py-2 cursor-pointer">
                  <span className="text-slate-200 font-medium">Paid AI B-Roll Images</span>
                  <input
                    type="checkbox"
                    disabled={savingBilling}
                    checked={billing.allow_paid_ai_broll}
                    onChange={(e) => updateBilling({ allow_paid_ai_broll: e.target.checked })}
                    className="h-4 w-4 accent-indigo-500"
                  />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-[11px] text-slate-400 flex items-center gap-1">
                    <ShieldAlert className="h-3 w-3 text-amber-400" />
                    Project Cap (₹, 0=off)
                  </span>
                  <input
                    type="number"
                    min={0}
                    step={25}
                    defaultValue={billing.project_spend_cap_inr}
                    onBlur={(e) => updateBilling({ project_spend_cap_inr: Math.max(0, Number(e.target.value) || 0) })}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-white"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-[11px] text-slate-400 flex items-center gap-1">
                    <IndianRupee className="h-3 w-3 text-emerald-400" />
                    Monthly Cap (₹, 0=off)
                  </span>
                  <input
                    type="number"
                    min={0}
                    step={100}
                    defaultValue={billing.monthly_spend_cap_inr}
                    onBlur={(e) => updateBilling({ monthly_spend_cap_inr: Math.max(0, Number(e.target.value) || 0) })}
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-white"
                  />
                </label>
              </div>

              {estimates.length > 0 && (
                <div className="rounded-xl border border-slate-800/80 bg-slate-950/80 p-2.5 space-y-1">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                    Upfront Est. Pipeline Cost ({billing.service_tier.toUpperCase()}, incl. 18% GST)
                  </div>
                  <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                    {estimates.map((st) => (
                      <div key={st.stage} className="flex items-center justify-between">
                        <span className="truncate text-slate-300">{st.label}</span>
                        <span className="font-mono font-semibold text-emerald-300">
                          {st.is_free_local ? "₹0" : `~₹${st.estimated_inr_with_gst.toFixed(1)}`}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
