"use client";

import { useCallback, useEffect, useState } from "react";
import { ScanFace, FolderOpen, Save, Trash2, CheckCircle2, RefreshCw, Users } from "lucide-react";
import { api, mediaUrl } from "@/lib/api";
import type { FaceIdentityItem, Project, ProjectFacesResponse } from "@/lib/schemas";
import { JobProgressBar } from "./JobProgressBar";

interface FacesDirectoryPanelProps {
  project: Project;
  onRefresh: () => Promise<void>;
}

export function FacesDirectoryPanel({ project, onRefresh }: FacesDirectoryPanelProps) {
  const [data, setData] = useState<ProjectFacesResponse | null>(null);
  const [facesFolder, setFacesFolder] = useState(project.faces_folder_path || "");
  const [drafts, setDrafts] = useState<Record<string, { name: string; vertical: string }>>({});
  const [savingId, setSavingId] = useState<string | null>(null);
  const [scanJobId, setScanJobId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadFaces = useCallback(async () => {
    try {
      const res = await api.listProjectFaces(project.id);
      setData(res);
      setFacesFolder(res.faces_folder || project.faces_folder_path || "");
      const initDrafts: Record<string, { name: string; vertical: string }> = {};
      for (const f of res.faces) {
        initDrafts[f.face_id] = { name: f.person_name || "", vertical: f.business_vertical || "" };
      }
      setDrafts(initDrafts);
    } catch {
      // keep silent before backend loads
    }
  }, [project.id, project.faces_folder_path]);

  useEffect(() => {
    loadFaces();
  }, [loadFaces]);

  async function handlePickFacesFolder() {
    setError(null);
    try {
      const res = await api.pickLocalFolder("faces");
      if (!res.folder_path) return;
      setFacesFolder(res.folder_path);
      await api.updateProject(project.id, { faces_folder_path: res.folder_path });
      await onRefresh();
      await loadFaces();
      setNotice("Faces Directory linked — all existing portraits & filenames loaded!");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not link Faces Folder");
    }
  }

  async function handleScanFaces() {
    setError(null);
    setNotice(null);
    try {
      const job = await api.scanProjectFaces(project.id);
      setScanJobId(job.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start face detection scan");
    }
  }

  async function handleRename(face: FaceIdentityItem) {
    const d = drafts[face.face_id];
    if (!d || !d.name.trim()) {
      setError("Enter a Person Name before saving.");
      return;
    }
    setSavingId(face.face_id);
    setError(null);
    try {
      const updated = await api.renameProjectFace(project.id, face.face_id, d.name.trim(), d.vertical.trim());
      setNotice(`Renamed file to "${updated.filename}" & synced B-roll face tags!`);
      await loadFaces();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rename face file");
    } finally {
      setSavingId(null);
    }
  }

  async function handleDelete(faceId: string) {
    setError(null);
    try {
      await api.deleteProjectFace(project.id, faceId);
      await loadFaces();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove face");
    }
  }

  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <ScanFace className="h-4 w-4 text-fuchsia-400" />
            Speaker &amp; B-Roll Face Identity Directory
            <span className="rounded-full border border-emerald-500/40 bg-emerald-950/50 px-2 py-0.5 text-[10px] font-bold text-emerald-300">
              ₹0 Local Vision
            </span>
          </h2>
          <p className="text-xs text-slate-400">
            Detects faces across Working &amp; B-Roll clips, saves portraits near your Working Folder, renames files to{" "}
            <code className="font-mono text-slate-300">Person_Name__Business_Vertical.jpg</code>, and automatically
            links B-roll showing the on-screen speaker to their dialogue.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handlePickFacesFolder}
            className="inline-flex items-center gap-1.5 rounded-xl border border-fuchsia-500/40 bg-fuchsia-950/30 px-3 py-1.5 text-xs font-semibold text-fuchsia-200 hover:bg-fuchsia-600 hover:text-white"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            Link Faces Folder
          </button>
          <button
            type="button"
            onClick={handleScanFaces}
            className="inline-flex items-center gap-1.5 rounded-xl bg-fuchsia-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-fuchsia-500"
          >
            <ScanFace className="h-3.5 w-3.5" />
            Detect Faces &amp; Match B-Roll (₹0)
          </button>
        </div>
      </div>

      {/* Active Faces Folder Path Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs">
        <div className="flex items-center gap-2 min-w-0">
          <Users className="h-3.5 w-3.5 text-fuchsia-400 shrink-0" />
          <span className="text-slate-400 shrink-0">Faces Folder:</span>
          <code className="truncate font-mono text-[11px] text-slate-200">
            {facesFolder || "Auto-creates Faces_Directory beside Working Folder"}
          </code>
        </div>
        <div className="flex items-center gap-2 shrink-0 text-[11px] text-slate-400">
          <span>
            <strong className="text-white">{data?.named_faces ?? 0}</strong> named /{" "}
            <strong className="text-white">{data?.total_faces ?? 0}</strong> detected
          </span>
          <button
            type="button"
            onClick={loadFaces}
            className="rounded-lg border border-slate-800 bg-slate-900 p-1 text-slate-300 hover:text-white"
            title="Sync renames from Windows Explorer"
          >
            <RefreshCw className="h-3 w-3" />
          </button>
        </div>
      </div>

      {notice && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/30 px-3.5 py-2 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          {notice}
        </div>
      )}
      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 px-3.5 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      <JobProgressBar
        jobId={scanJobId}
        onComplete={async () => {
          await loadFaces();
          await onRefresh();
          setNotice(
            "Face scan complete! Rename any face below to Person Name + Business Vertical to auto-link B-roll clips."
          );
        }}
      />

      {/* Detected Face Cards Grid */}
      {data && data.faces.length > 0 ? (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
          {data.faces.map((face) => {
            const d = drafts[face.face_id] || { name: face.person_name, vertical: face.business_vertical };
            const imgSrc = mediaUrl(face.image_url);
            return (
              <div
                key={face.face_id}
                className={`flex flex-col justify-between rounded-xl border p-3 space-y-2.5 ${
                  face.is_named
                    ? "border-emerald-500/40 bg-emerald-950/15"
                    : "border-slate-800 bg-slate-950/75"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <div className="h-16 w-16 shrink-0 overflow-hidden rounded-xl border border-slate-700 bg-slate-900">
                    {imgSrc && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={imgSrc} alt={face.display_label} className="h-full w-full object-cover" />
                    )}
                  </div>
                  <div className="min-w-0 flex-1 space-y-0.5">
                    <div className="flex items-center justify-between gap-1">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                          face.is_named
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {face.is_named ? "NAMED" : "UNLABELED"}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleDelete(face.face_id)}
                        className="rounded p-1 text-slate-500 hover:bg-slate-800 hover:text-rose-400"
                        title="Remove false face crop"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                    <p className="truncate font-mono text-[10px] text-slate-300" title={face.filename}>
                      {face.filename}
                    </p>
                    <p className="text-[10px] text-slate-400">
                      Found in <strong className="text-white">{face.matched_clips_count}</strong> clip(s)
                    </p>
                  </div>
                </div>

                <div className="space-y-1.5 text-xs">
                  <input
                    type="text"
                    value={d.name}
                    onChange={(e) =>
                      setDrafts((prev) => ({ ...prev, [face.face_id]: { ...d, name: e.target.value } }))
                    }
                    placeholder="Person Name (e.g. Dr Kavin Karthik)"
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
                  />
                  <input
                    type="text"
                    value={d.vertical}
                    onChange={(e) =>
                      setDrafts((prev) => ({ ...prev, [face.face_id]: { ...d, vertical: e.target.value } }))
                    }
                    placeholder="Business Vertical (e.g. Dentist / Hyundai)"
                    className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500"
                  />
                  <button
                    type="button"
                    disabled={savingId === face.face_id || !d.name.trim()}
                    onClick={() => handleRename(face)}
                    className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-indigo-500 disabled:opacity-40"
                  >
                    <Save className="h-3 w-3" />
                    {savingId === face.face_id ? "Renaming File..." : "Save & Rename File"}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-800 px-4 py-6 text-center text-xs text-slate-400">
          Click <strong className="text-white">Detect Faces &amp; Match B-Roll (₹0)</strong> after scanning your Working
          &amp; B-Roll folders to extract unique speaker portraits and rename them by Person Name &amp; Business Vertical.
        </div>
      )}
    </section>
  );
}
