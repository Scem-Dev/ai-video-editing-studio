"""Stage 3.5 Computer Vision Analyzer: face/subject tracking, Kalman smoothing, safe zones & foreground matting."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.ffmpeg_utils import probe_media
from app.schemas.visual_analysis import FrameVisualTelemetry, SafeZoneScore, VisualAnalysisDocument

ProgressFn = Callable[[float, str], None]


class _Kalman2D:
    """Lightweight constant-velocity 2D Kalman filter for jitter-free subject tracking."""

    def __init__(self, init_x: float = 0.5, init_y: float = 0.45) -> None:
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.015
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.08
        self.kf.statePost = np.array([[init_x], [init_y], [0.0], [0.0]], np.float32)
        self._initialized = False

    def update(self, x: float, y: float) -> tuple[float, float]:
        if not self._initialized:
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], np.float32)
            self._initialized = True
            return x, y
        self.kf.predict()
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        est = self.kf.correct(meas)
        return float(np.clip(est[0, 0], 0.05, 0.95)), float(np.clip(est[1, 0], 0.05, 0.95))


_YUNET_MODEL_PATH = Path(__file__).resolve().parent.parent / "assets" / "eclipse" / "face_detection_yunet_2023mar.onnx"


def _load_yunet_detector(input_w: int, input_h: int) -> Any | None:
    """Load bundled MIT-licensed YuNet ONNX face detector (works natively on OpenCV 4.8+ and 5.x)."""
    if not hasattr(cv2, "FaceDetectorYN") or not _YUNET_MODEL_PATH.is_file():
        return None
    try:
        return cv2.FaceDetectorYN.create(str(_YUNET_MODEL_PATH), "", (input_w, input_h), 0.58, 0.3, 50)
    except Exception:  # noqa: BLE001
        try:
            buf = np.fromfile(str(_YUNET_MODEL_PATH), np.uint8)
            return cv2.FaceDetectorYN.create("onnx", buf, np.zeros(0, np.uint8), (input_w, input_h), 0.58, 0.3, 50)
        except Exception:  # noqa: BLE001
            return None


def _detect_faces_yunet(
    detector: Any,
    frame_bgr: np.ndarray,
    det_w: int,
    det_h: int,
) -> list[tuple[int, int, int, int]]:
    """Run YuNet on a resized copy of `frame_bgr` and return `(x, y, w, h)` boxes in original pixel space."""
    return [item["box"] for item in _detect_faces_yunet_with_landmarks(detector, frame_bgr, det_w, det_h)]


def _detect_faces_yunet_with_landmarks(
    detector: Any,
    frame_bgr: np.ndarray,
    det_w: int,
    det_h: int,
) -> list[dict[str, Any]]:
    """Run YuNet ONNX and return boxes + exact neural eye-center landmarks in original pixel space."""
    h, w = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
    _, raw = detector.detect(small)
    if raw is None or len(raw) == 0:
        return []
    sx = w / float(max(1, det_w))
    sy = h / float(max(1, det_h))
    results: list[dict[str, Any]] = []
    for row in raw:
        fx = max(0, int(round(float(row[0]) * sx)))
        fy = max(0, int(round(float(row[1]) * sy)))
        fw = max(1, int(round(float(row[2]) * sx)))
        fh = max(1, int(round(float(row[3]) * sy)))
        # YuNet landmark layout: row[4:6] = right eye, row[6:8] = left eye, row[-1] = confidence
        if len(row) >= 8:
            ex = float(0.5 * (float(row[4]) + float(row[6])) * sx)
            ey = float(0.5 * (float(row[5]) + float(row[7])) * sy)
        else:
            ex = float(fx + 0.5 * fw)
            ey = float(fy + 0.36 * fh)
        score = float(row[-1]) if len(row) >= 15 else 0.9
        results.append({"box": (fx, fy, fw, fh), "eye_center": (ex, ey), "score": score})
    return results


_SHARED_YUNET_CACHE: dict[tuple[int, int], Any] = {}


def detect_faces_and_eyes_yunet(
    frame_bgr: np.ndarray,
    *,
    max_det_dim: int = 480,
    min_face_px: int = 24,
) -> list[dict[str, Any]]:
    """Unified, cached `face_detection_yunet_2023mar.onnx` detector returning face boxes + eye landmarks."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, float(max_det_dim) / float(max(1, w, h)))
    dw, dh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))
    key = (dw, dh)
    det = _SHARED_YUNET_CACHE.get(key)
    if det is None and key not in _SHARED_YUNET_CACHE:
        det = _load_yunet_detector(dw, dh)
        _SHARED_YUNET_CACHE[key] = det
    if det is None:
        return []
    try:
        hits = _detect_faces_yunet_with_landmarks(det, frame_bgr, dw, dh)
    except Exception:  # noqa: BLE001
        return []
    return [h_item for h_item in hits if h_item["box"][2] >= min_face_px and h_item["box"][3] >= min_face_px]


def _load_face_cascade() -> Any | None:
    if not hasattr(cv2, "CascadeClassifier"):
        return None
    try:
        xml_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not xml_path.is_file():
            return None
        clf = cv2.CascadeClassifier(str(xml_path))
        return clf if not clf.empty() else None
    except Exception:  # noqa: BLE001
        return None


def detect_speaker_face_center_norm(
    video_path: Path,
    *,
    num_samples: int = 18,
) -> tuple[float, float, list[float] | None]:
    """Detect the speaking person's normalized `(cx_norm, cy_norm, face_box_norm)` robustly on OpenCV 4 & 5.

    Prioritizes the bundled MIT-licensed YuNet ONNX neural face detector (`cv2.FaceDetectorYN`), falling back to
    Haar cascade or YCrCb skin-tone persistence × temporal talking motion energy.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.5, 0.40, None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        frames: list[np.ndarray] = []
        while len(frames) < num_samples:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
    else:
        idxs = np.linspace(max(0, int(total_frames * 0.05)), max(0, int(total_frames * 0.95)), num_samples).astype(int)
        frames = []
        for fi in sorted(set(int(i) for i in idxs)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
    cap.release()

    if not frames:
        return 0.5, 0.40, None

    h, w = frames[0].shape[:2]

    # 1. Bundled MIT YuNet ONNX neural face detector (fast, ultra-accurate, native on OpenCV 5.x)
    det_scale = min(1.0, 640.0 / float(max(1, w, h)))
    det_w = max(64, int(round(w * det_scale)))
    det_h = max(64, int(round(h * det_scale)))
    yunet = _load_yunet_detector(det_w, det_h)
    if yunet is not None:
        yn_boxes: list[tuple[float, float, float, float]] = []
        for fr in frames:
            faces = _detect_faces_yunet(yunet, fr, det_w, det_h)
            picked = _pick_primary_speaker_face(faces, w, h)
            if picked is not None:
                fx, fy, fw, fh = picked
                yn_boxes.append((fx / w, fy / h, fw / w, fh / h))
        if len(yn_boxes) >= max(2, len(frames) // 5):
            med_x = float(np.median([b[0] for b in yn_boxes]))
            med_y = float(np.median([b[1] for b in yn_boxes]))
            med_w = float(np.median([b[2] for b in yn_boxes]))
            med_h = float(np.median([b[3] for b in yn_boxes]))
            cx = float(np.clip(med_x + 0.5 * med_w, 0.12, 0.88))
            cy = float(np.clip(med_y + 0.45 * med_h, 0.12, 0.68))
            return cx, cy, [round(med_x, 4), round(med_y, 4), round(med_w, 4), round(med_h, 4)]

    # 2. Fallback: OpenCV Haar cascade if available on this OpenCV build
    clf = _load_face_cascade()
    if clf is not None:
        haar_boxes: list[tuple[float, float, float, float]] = []
        for fr in frames:
            gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            picked = _pick_primary_speaker_face(faces, w, h)
            if picked is not None:
                fx, fy, fw, fh = picked
                haar_boxes.append((fx / w, fy / h, fw / w, fh / h))
        if len(haar_boxes) >= max(2, len(frames) // 5):
            med_x = float(np.median([b[0] for b in haar_boxes]))
            med_y = float(np.median([b[1] for b in haar_boxes]))
            med_w = float(np.median([b[2] for b in haar_boxes]))
            med_h = float(np.median([b[3] for b in haar_boxes]))
            cx = float(np.clip(med_x + 0.5 * med_w, 0.12, 0.88))
            cy = float(np.clip(med_y + 0.45 * med_h, 0.12, 0.68))
            return cx, cy, [round(med_x, 4), round(med_y, 4), round(med_w, 4), round(med_h, 4)]

    # 2. Universal OpenCV 5.x-safe detector: YCrCb skin-tone persistence × temporal talking motion energy!
    # Downscale to fast analysis resolution (~384px wide) so 18 frames finish in <0.15s even on 4K/8K!
    scale_f = min(1.0, 384.0 / float(max(1, w)))
    aw = max(64, int(round(w * scale_f)))
    ah = max(64, int(round(h * scale_f)))
    small_frames = [cv2.resize(fr, (aw, ah), interpolation=cv2.INTER_AREA) for fr in frames]

    skin_acc = np.zeros((ah, aw), dtype=np.float32)
    motion_acc = np.zeros((ah, aw), dtype=np.float32)
    kernel = np.ones((5, 5), np.uint8)
    for i, sfr in enumerate(small_frames):
        ycrcb = cv2.cvtColor(sfr, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, np.array([35, 133, 77]), np.array([245, 178, 128]))
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
        skin_acc += (skin > 0).astype(np.float32)
        if i > 0:
            g1 = cv2.cvtColor(small_frames[i - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
            g2 = cv2.cvtColor(sfr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            motion_acc += np.clip(np.abs(g2 - g1), 0.0, 50.0)

    skin_prob = skin_acc / float(max(1, len(small_frames)))
    motion_norm = motion_acc / float(motion_acc.max() + 1e-6)
    face_heat = skin_prob * (0.45 + 1.80 * motion_norm)
    face_heat[: int(ah * 0.06), :] = 0.0
    face_heat[int(ah * 0.68) :, :] = 0.0
    k_blur = max(9, (int(min(aw, ah) * 0.09) | 1))
    face_heat = cv2.GaussianBlur(face_heat, (k_blur, k_blur), 0)

    peak_val = float(face_heat.max())
    if peak_val <= 0.03:
        return 0.5, 0.40, None

    mask_peak = face_heat >= (peak_val * 0.55)
    ys, xs = np.where(mask_peak)
    if len(xs) == 0:
        return 0.5, 0.40, None

    wts = face_heat[ys, xs]
    cx_norm = float(np.clip(np.average(xs, weights=wts) / float(aw), 0.12, 0.88))
    cy_norm = float(np.clip(np.average(ys, weights=wts) / float(ah), 0.12, 0.68))
    bx1 = float(np.min(xs)) / float(aw)
    by1 = float(np.min(ys)) / float(ah)
    bw = max(0.08, (float(np.max(xs) - np.min(xs)) + 1.0) / float(aw))
    bh = max(0.10, (float(np.max(ys) - np.min(ys)) + 1.0) / float(ah))
    return cx_norm, cy_norm, [round(bx1, 4), round(by1, 4), round(bw, 4), round(bh, 4)]


def _detect_subject_salience(frame_bgr: np.ndarray, prev_gray: np.ndarray | None) -> tuple[list[float], float]:
    """Detect primary foreground subject box using color contrast from borders + motion salience."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # Border color median estimates studio backdrop; deviation highlights foreground subject
    border = np.concatenate(
        [
            frame_bgr[0:8, :, :].reshape(-1, 3),
            frame_bgr[-8:, :, :].reshape(-1, 3),
            frame_bgr[:, 0:8, :].reshape(-1, 3),
            frame_bgr[:, -8:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(border, axis=0).astype(np.float32)
    diff = np.linalg.norm(frame_bgr.astype(np.float32) - bg_color, axis=2)
    salience = (diff > max(28.0, float(np.percentile(diff, 75)))).astype(np.uint8) * 255

    motion_energy = 0.0
    if prev_gray is not None and prev_gray.shape == gray.shape:
        mdiff = cv2.absdiff(gray, prev_gray)
        motion_energy = float(np.clip(np.mean(mdiff) / 40.0, 0.0, 1.0))
        motion_mask = (mdiff > 18).astype(np.uint8) * 255
        salience = cv2.bitwise_or(salience, motion_mask)

    kernel = np.ones((7, 7), np.uint8)
    salience = cv2.morphologyEx(salience, cv2.MORPH_OPEN, kernel)
    salience = cv2.morphologyEx(salience, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(salience, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area > 0.008 * w * h:
            x, y, bw, bh = cv2.boundingRect(largest)
            return [round(x / w, 4), round(y / h, 4), round(bw / w, 4), round(bh / h, 4)], round(motion_energy, 4)

    return [0.32, 0.15, 0.36, 0.78], round(motion_energy, 4)


def _compute_safe_zones(
    frame_gray: np.ndarray,
    face_box: list[float] | None,
    subject_box: list[float] | None,
) -> list[SafeZoneScore]:
    """Score 6 canonical overlay zones, adapting geometry for vertical 9:16 Reels/Shorts vs 16:9 landscape."""
    h, w = frame_gray.shape[:2]
    is_portrait = h > w
    edges = cv2.Canny(frame_gray, 60, 150)

    if is_portrait:
        # Vertical 9:16 Reels/Shorts layout: prioritize top_band & UI-safe lower_third (above IG/Shorts bottom bar)
        candidates: list[tuple[str, tuple[float, float, float, float], tuple[float, float], float]] = [
            ("top_band", (0.08, 0.08, 0.84, 0.16), (0.50, 0.16), 0.12),
            ("lower_third", (0.08, 0.64, 0.84, 0.15), (0.50, 0.72), 0.08),
            ("top_left", (0.06, 0.08, 0.42, 0.18), (0.27, 0.17), 0.04),
            ("top_right", (0.52, 0.08, 0.42, 0.18), (0.73, 0.17), 0.02),
            ("left_third", (0.04, 0.24, 0.30, 0.40), (0.19, 0.44), -0.22),
            ("right_third", (0.64, 0.24, 0.30, 0.40), (0.79, 0.44), -0.25),
        ]
    else:
        candidates = [
            ("left_third", (0.04, 0.14, 0.28, 0.70), (0.18, 0.45), 0.0),
            ("right_third", (0.68, 0.14, 0.28, 0.70), (0.82, 0.45), 0.0),
            ("top_band", (0.15, 0.04, 0.70, 0.18), (0.50, 0.12), 0.0),
            ("lower_third", (0.08, 0.74, 0.84, 0.20), (0.50, 0.84), 0.0),
            ("top_left", (0.04, 0.06, 0.30, 0.28), (0.19, 0.20), 0.0),
            ("top_right", (0.66, 0.06, 0.30, 0.28), (0.81, 0.20), 0.0),
        ]

    def _iou_overlap(box_a: tuple[float, float, float, float], box_b: list[float] | None) -> float:
        if not box_b:
            return 0.0
        ax1, ay1, aw, ah = box_a
        bx1, by1, bw, bh = box_b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax1 + aw, bx1 + bw)
        iy2 = min(ay1 + ah, by1 + bh)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        return inter / max(aw * ah, 1e-6)

    scores: list[SafeZoneScore] = []
    for zone_name, rect, (ax, ay), bias in candidates:
        rx, ry, rw, rh = rect
        roi = edges[int(ry * h) : max(1, int((ry + rh) * h)), int(rx * w) : max(1, int((rx + rw) * w))]
        clutter = float(np.mean(roi) / 255.0) if roi.size > 0 else 0.0
        face_ov = _iou_overlap(rect, face_box)
        subj_ov = _iou_overlap(rect, subject_box)
        # Heavily penalize any overlap with the speaker's face!
        score = max(0.0, min(1.0, 1.0 + bias - 1.35 * face_ov - 0.55 * subj_ov - 0.4 * clutter))
        scores.append(
            SafeZoneScore(
                zone=zone_name,  # type: ignore[arg-type]
                score=round(score, 4),
                anchor_x_norm=ax,
                anchor_y_norm=ay,
            )
        )

    return sorted(scores, key=lambda s: s.score, reverse=True)


def _extract_dominant_hex_colors(frame_bgr: np.ndarray, k: int = 3) -> list[str]:
    h, w = frame_bgr.shape[:2]
    size = (27, 48) if h > w else (48, 27)
    small = cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, _, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    hexes = []
    for bgr in centers:
        b, g, r = (int(np.clip(c, 0, 255)) for c in bgr)
        hexes.append(f"#{r:02x}{g:02x}{b:02x}")
    return hexes


def _classify_framing(face_box: list[float] | None, subject_box: list[float] | None) -> str:
    if face_box:
        fh = face_box[3]
        if fh >= 0.34:
            return "closeup"
        if fh >= 0.20:
            return "medium_closeup"
        if fh >= 0.11:
            return "medium"
        return "wide"
    if subject_box:
        sh = subject_box[3]
        if sh >= 0.72:
            return "medium_closeup"
        if sh >= 0.45:
            return "medium"
        return "wide"
    return "unknown"


_ONNX_MATTE_SESS: tuple[str, Any] | None = None
_ONNX_MATTE_CHECKED = False


def _release_onnx_matte_session() -> None:
    """Release ONNX matting session when VRAM scheduler switches GPU stages on 8 GB GPUs."""
    global _ONNX_MATTE_SESS, _ONNX_MATTE_CHECKED
    _ONNX_MATTE_SESS = None
    _ONNX_MATTE_CHECKED = False


def _get_onnx_matte_session() -> tuple[str, Any] | None:
    """Load local ONNX person-matting model (BiRefNet / IS-Net) with automatic CUDA/DirectML GPU acceleration."""
    global _ONNX_MATTE_SESS, _ONNX_MATTE_CHECKED
    if _ONNX_MATTE_CHECKED:
        return _ONNX_MATTE_SESS
    _ONNX_MATTE_CHECKED = True
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
        from app.core.hardware_profile import register_venv_nvidia_dll_dirs
        from app.core.vram_scheduler import vram_scheduler

        register_venv_nvidia_dll_dirs()
    except Exception:  # noqa: BLE001
        return None
    candidates = [
        ("birefnet", Path(__file__).resolve().parent.parent / "assets" / "matting" / "birefnet-lite.onnx"),
        ("birefnet", Path(__file__).resolve().parent.parent / "assets" / "matting" / "birefnet.onnx"),
        ("isnet", Path(__file__).resolve().parent.parent / "assets" / "matting" / "isnet.onnx"),
        ("isnet", Path(__file__).resolve().parent.parent / "assets" / "eclipse" / "isnet.onnx"),
        ("birefnet", Path.home() / ".eclipse" / "models" / "birefnet-lite.onnx"),
        ("isnet", Path.home() / ".eclipse" / "models" / "isnet.onnx"),
    ]
    avail_providers = list(ort.get_available_providers())
    preferred_providers: list[str] = []
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
        if p in avail_providers:
            preferred_providers.append(p)
    if not preferred_providers:
        preferred_providers = ["CPUExecutionProvider"]

    for kind, path in candidates:
        if path.is_file():
            try:
                if "CUDAExecutionProvider" in preferred_providers or "DmlExecutionProvider" in preferred_providers:
                    vram_scheduler.acquire_stage("matting")
                    vram_scheduler.register_release_hook("matting", _release_onnx_matte_session)
                so = ort.SessionOptions()
                so.log_severity_level = 3
                sess = ort.InferenceSession(str(path), so, providers=preferred_providers)
                _ONNX_MATTE_SESS = (kind, sess)
                return _ONNX_MATTE_SESS
            except Exception:  # noqa: BLE001
                continue
    return None


def _detect_face_box_norm_fast(frame_bgr: np.ndarray) -> list[float] | None:
    """Fast cached YuNet ONNX face box lookup when telemetry lacks a face box for this frame."""
    h, w = frame_bgr.shape[:2]
    hits = detect_faces_and_eyes_yunet(frame_bgr, max_det_dim=320, min_face_px=18)
    if not hits:
        return None
    picked = _pick_primary_speaker_face([item["box"] for item in hits], w, h)
    if picked is not None:
        fx, fy, fw, fh = picked
        return [fx / float(w), fy / float(h), fw / float(w), fh / float(h)]
    return None


def _compute_yunet_grabcut_matte(
    frame_bgr: np.ndarray,
    face_box_norm: list[float],
) -> np.ndarray | None:
    """YuNet-anchored anatomical trimap + fast multi-GMM GrabCut matte that cleanly strips office chairs behind head."""
    h, w = frame_bgr.shape[:2]
    fx, fy, fw, fh = face_box_norm
    if fw <= 0.03 or fh <= 0.03:
        return None
    try:
        # Run GrabCut at fast working resolution (~140px short edge -> ~28-38ms/frame, still crisp after feathering)
        scale = min(1.0, 140.0 / float(max(1, min(w, h))))
        sw, sh = max(48, int(round(w * scale))), max(48, int(round(h * scale)))
        sm = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        sfx, sfy, sfw, sfh = fx * sw, fy * sh, fw * sw, fh * sh
        fcx, fcy = int(round(sfx + 0.5 * sfw)), int(round(sfy + 0.48 * sfh))

        gc = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
        # 1. Definite background: top wall strip & outer left/right wall margins
        top_wall = max(3, int(sfy - 0.36 * sfh))
        gc[:top_wall, :] = cv2.GC_BGD
        gc[: int(sh * 0.72), : max(2, int(sw * 0.03))] = cv2.GC_BGD
        gc[: int(sh * 0.72), min(sw - 1, int(sw * 0.97)) :] = cv2.GC_BGD

        # 2. Definite background: chair-headrest wings flanking head/neck above the sloping shoulder line
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        head_ell = ((xx - fcx) / max(4.0, 0.66 * sfw)) ** 2 + ((yy - (fcy - 0.06 * sfh)) / max(4.0, 0.76 * sfh)) ** 2
        neck_band = (np.abs(xx - fcx) <= 0.44 * sfw) & (yy >= fcy) & (yy <= sfy + 1.24 * sfh)
        dx_abs = np.abs(xx - fcx)
        shoulder_y = (sfy + 1.10 * sfh) + np.clip((dx_abs - 0.42 * sfw) / max(1.0, 1.08 * sfw), 0.0, 1.2) * (0.44 * sfh)
        above_shoulders = yy < shoulder_y

        # Protect raised skin-colored hands beside the head from ever being marked definite background
        ycrcb = cv2.cvtColor(sm, cv2.COLOR_BGR2YCrCb)
        is_skin = (
            (ycrcb[:, :, 1] >= 133)
            & (ycrcb[:, :, 1] <= 178)
            & (ycrcb[:, :, 2] >= 77)
            & (ycrcb[:, :, 2] <= 128)
            & (ycrcb[:, :, 0] >= 40)
        )
        chair_wing_bg = above_shoulders & (head_ell > 1.12) & (~neck_band) & (~is_skin)
        gc[chair_wing_bg] = cv2.GC_BGD

        # 3. Probable foreground: outer hair margin + neck + full sloping shoulders/torso down to bottom
        torso_poly = np.array(
            [
                [int(fcx - 0.48 * sfw), int(sfy + 1.06 * sfh)],
                [int(fcx + 0.48 * sfw), int(sfy + 1.06 * sfh)],
                [int(fcx + 1.65 * sfw), int(sfy + 1.50 * sfh)],
                [int(fcx + 1.95 * sfw), sh - 1],
                [int(fcx - 1.95 * sfw), sh - 1],
                [int(fcx - 1.65 * sfw), int(sfy + 1.50 * sfh)],
            ],
            np.int32,
        )
        torso_m = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillPoly(torso_m, [torso_poly], 255)
        gc[(torso_m > 0) & (gc != cv2.GC_BGD)] = cv2.GC_PR_FGD
        gc[head_ell <= 1.08] = cv2.GC_PR_FGD
        gc[neck_band] = cv2.GC_PR_FGD

        # 4. Definite foreground: inner face/hair + upper chest + lower shoulder core so dark shirts stay 100% solid
        cv2.ellipse(
            gc,
            (fcx, int(fcy - 0.04 * sfh)),
            (max(4, int(0.42 * sfw)), max(5, int(0.52 * sfh))),
            0,
            0,
            360,
            int(cv2.GC_FGD),
            -1,
        )
        cv2.rectangle(
            gc,
            (max(0, int(fcx - 0.42 * sfw)), min(sh - 1, int(sfy + 1.20 * sfh))),
            (min(sw - 1, int(fcx + 0.42 * sfw)), min(sh - 1, int(sfy + 2.20 * sfh))),
            int(cv2.GC_FGD),
            -1,
        )
        # Wide lower-chest/shoulder anchor below the chair backrest level
        y_low_sh = min(sh - 1, int(sfy + 1.58 * sfh))
        if y_low_sh < sh - 2:
            cv2.rectangle(
                gc,
                (max(0, int(fcx - 0.92 * sfw)), y_low_sh),
                (min(sw - 1, int(fcx + 0.92 * sfw)), sh - 1),
                int(cv2.GC_FGD),
                -1,
            )

        if not np.any(gc == cv2.GC_BGD) or not np.any(gc == cv2.GC_FGD):
            return None

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        cv2.grabCut(sm, gc, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)

        fg_sm = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), np.uint8(255), np.uint8(0))
        # Strictly zero out the definite chair-wing pockets above shoulders so chair edges never sneak back in
        fg_sm[chair_wing_bg] = 0
        # Keep only the connected speaker component overlapping the face center
        _, lbls = cv2.connectedComponents(fg_sm)
        seed = int(lbls[min(sh - 1, max(0, fcy)), min(sw - 1, max(0, fcx))])
        if seed > 0:
            fg_sm = np.where(lbls == seed, np.uint8(255), np.uint8(0))
        fg_sm = cv2.morphologyEx(fg_sm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # Fill any small interior pinholes inside face/shirt
        ext_c, _ = cv2.findContours(fg_sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if ext_c:
            filled = np.zeros_like(fg_sm)
            cv2.drawContours(filled, ext_c, -1, 255, thickness=cv2.FILLED)
            fg_sm = np.maximum(fg_sm, filled)
        # Subtle 1px erosion + soft feather eliminates bright background fringe halos around dark hair!
        fg_sm = cv2.erode(fg_sm, np.ones((2, 2), np.uint8), iterations=1)
        fg_sm = cv2.GaussianBlur(fg_sm, (5, 5), 0.9)
        return cv2.resize(fg_sm, (w, h), interpolation=cv2.INTER_CUBIC)
    except Exception:  # noqa: BLE001
        return None


_MEDIAPIPE_CHECKED = False
_MEDIAPIPE_MODULE: Any = None
_MATTE_CACHE_LOCK = threading.Lock()
_MATTE_CACHE_STATE: dict[str, Any] = {"shape": None, "thumb": None, "mask": None, "reuse": 0}


def has_neural_matting_backend() -> bool:
    """Return True ONLY when a real neural matting model (ISNet/BiRefNet ONNX or MediaPipe) is available.

    Returns False when only coarse 140px OpenCV GrabCut is available, so behind-subject cutouts never
    clip curly hair, shoulders, or moving subjects.
    """
    global _MEDIAPIPE_CHECKED, _MEDIAPIPE_MODULE  # noqa: PLW0603
    if _get_onnx_matte_session() is not None:
        return True
    if not _MEDIAPIPE_CHECKED:
        _MEDIAPIPE_CHECKED = True
        try:
            import mediapipe as mp  # type: ignore[import-not-found]

            _MEDIAPIPE_MODULE = mp
        except Exception:  # noqa: BLE001
            _MEDIAPIPE_MODULE = None
    return _MEDIAPIPE_MODULE is not None


def compute_foreground_mask(
    frame_bgr: np.ndarray,
    face_box_norm: list[float] | None = None,
) -> np.ndarray:
    """Compute soft 0..255 foreground speaker matte with temporal stride caching (3-4x faster renders!)."""
    global _MEDIAPIPE_CHECKED, _MEDIAPIPE_MODULE  # noqa: PLW0603
    h, w = frame_bgr.shape[:2]

    # Fast temporal cache: reuse matte across up to 2 adjacent frames (~33ms apart) when frame barely changed!
    thumb = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
    with _MATTE_CACHE_LOCK:
        prev_shape = _MATTE_CACHE_STATE["shape"]
        prev_thumb = _MATTE_CACHE_STATE["thumb"]
        prev_mask = _MATTE_CACHE_STATE["mask"]
        prev_reuse = int(_MATTE_CACHE_STATE["reuse"])
        if prev_shape == (h, w) and prev_thumb is not None and prev_mask is not None and prev_reuse < 2:
            mad = float(np.mean(np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16))))
            if mad < 4.5:
                _MATTE_CACHE_STATE["reuse"] = prev_reuse + 1
                return prev_mask

    def _store_and_return(mask_out: np.ndarray) -> np.ndarray:
        with _MATTE_CACHE_LOCK:
            _MATTE_CACHE_STATE["shape"] = (h, w)
            _MATTE_CACHE_STATE["thumb"] = thumb
            _MATTE_CACHE_STATE["mask"] = mask_out
            _MATTE_CACHE_STATE["reuse"] = 0
        return mask_out

    onnx_pair = _get_onnx_matte_session()
    if onnx_pair is not None:
        try:
            kind, sess = onnx_pair
            inp_sz = 512 if kind == "isnet" else 512
            rgb = cv2.cvtColor(cv2.resize(frame_bgr, (inp_sz, inp_sz), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            x = rgb.astype(np.float32)
            if kind == "birefnet":
                x = (x / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                    [0.229, 0.224, 0.225], dtype=np.float32
                )
            else:
                x = x / max(float(x.max()), 1e-6) - 0.5
            y = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0].squeeze()
            if kind == "birefnet":
                y = 1.0 / (1.0 + np.exp(-np.clip(y, -20.0, 20.0)))
            y = (y - float(y.min())) / max(float(y.max() - y.min()), 1e-6)
            y = cv2.resize(y.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            return _store_and_return(np.clip((y - 0.14) / 0.74 * 255.0, 0, 255).astype(np.uint8))
        except Exception:  # noqa: BLE001
            pass

    if face_box_norm is None:
        face_box_norm = _detect_face_box_norm_fast(frame_bgr)

    if not _MEDIAPIPE_CHECKED:
        _MEDIAPIPE_CHECKED = True
        try:
            import mediapipe as mp  # type: ignore[import-not-found]

            _MEDIAPIPE_MODULE = mp
        except Exception:  # noqa: BLE001
            _MEDIAPIPE_MODULE = None

    if _MEDIAPIPE_MODULE is not None:
        try:
            with _MEDIAPIPE_MODULE.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1) as seg:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                res = seg.process(rgb)
                if res.segmentation_mask is not None:
                    return _store_and_return(np.clip(res.segmentation_mask * 255.0, 0, 255).astype(np.uint8))
        except Exception:  # noqa: BLE001
            pass

    if face_box_norm and len(face_box_norm) == 4:
        gc_mask = _compute_yunet_grabcut_matte(frame_bgr, face_box_norm)
        if gc_mask is not None and int(gc_mask.max()) > 160:
            return _store_and_return(gc_mask)

    # Upgraded deterministic studio matte: perceptual CIELAB backdrop deviation + face/torso prior + soft feathering
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    top_strip = lab[0 : max(6, h // 22), :, :].reshape(-1, 3)
    left_strip = lab[: int(h * 0.65), 0 : max(6, w // 22), :].reshape(-1, 3)
    right_strip = lab[: int(h * 0.65), w - max(6, w // 22) :, :].reshape(-1, 3)
    border = np.concatenate([top_strip, left_strip, right_strip], axis=0)
    bg_lab = np.median(border, axis=0).astype(np.float32)
    # Weight chroma (a, b) slightly higher than luma so studio shadows on walls don't leak into foreground
    delta = lab - bg_lab[None, None, :]
    dist = np.sqrt((delta[:, :, 0] * 0.85) ** 2 + (delta[:, :, 1] * 1.25) ** 2 + (delta[:, :, 2] * 1.25) ** 2)
    thresh = max(18.0, min(42.0, float(np.percentile(dist, 56))))
    mask = np.clip((dist - thresh * 0.72) / max(8.0, thresh * 0.65) * 255.0, 0, 255).astype(np.uint8)

    # Protect detected speaker head & YuNet-anchored upper torso so bright clothes/skin near wall color never pinhole
    if face_box_norm and len(face_box_norm) == 4:
        fx, fy, fw, fh = face_box_norm
        fcx = int(round((fx + 0.5 * fw) * w))
        fcy = int(round((fy + 0.48 * fh) * h))
        frx = max(8, int(round(fw * w * 0.56)))
        fry = max(10, int(round(fh * h * 0.64)))
        cv2.ellipse(mask, (fcx, fcy), (frx, fry), 0, 0, 360, 255, -1)
        # Soft shoulder/core-torso anchor directly beneath the YuNet face box for stable body separation
        torso_cy = min(h - 1, int(round((fy + 1.85 * fh) * h)))
        torso_rx = max(frx + 8, int(round(fw * w * 1.05)))
        torso_ry = max(fry, int(round(fh * h * 1.10)))
        body_prior = np.zeros_like(mask)
        cv2.ellipse(body_prior, (fcx, torso_cy), (torso_rx, torso_ry), 0, 0, 360, 255, -1)
        # Only reinforce torso pixels that aren't identical to the wall backdrop (dist >= 42% of threshold)
        body_keep = np.where((body_prior > 0) & (dist >= thresh * 0.42), np.uint8(255), np.uint8(0))
        mask = np.maximum(mask, body_keep)
        # Keep connected components overlapping the center/face region, discard isolated wall noise
        _, labels = cv2.connectedComponents((mask > 110).astype(np.uint8))
        seed_lbl = int(labels[min(h - 1, max(0, fcy)), min(w - 1, max(0, fcx))])
        if seed_lbl > 0:
            keep = (labels == seed_lbl).astype(np.uint8) * 255
            keep = cv2.dilate(keep, np.ones((7, 7), np.uint8))
            mask = cv2.bitwise_and(mask, keep)

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # Fill any small interior pinholes (e.g. bright skin highlights / white shirt near wall tone)
    ext_contours, _ = cv2.findContours((mask > 110).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if ext_contours:
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, ext_contours, -1, 255, thickness=cv2.FILLED)
        mask = np.maximum(mask, filled)
    k_blur = max(5, int(min(w, h) * 0.012) | 1)
    return cv2.GaussianBlur(mask, (k_blur, k_blur), 0)


def _pick_primary_speaker_face(
    faces: Any,
    w: int,
    h: int,
    prev_cx: float | None = None,
    prev_cy: float | None = None,
) -> tuple[int, int, int, int] | None:
    """Pick the active speaker's face, ignoring foreground bottom-audience heads in wide hall shots."""
    if len(faces) == 0:
        return None
    best_box = None
    best_score = -1e9
    for fx, fy, fw, fh in faces:
        cx = (fx + 0.5 * fw) / max(1, w)
        cy = (fy + 0.5 * fh) / max(1, h)
        rel_w = fw / max(1, w)
        area = (fw * fh) / float(max(1, w * h))
        if rel_w < 0.032:
            continue
        score = area * 12.0
        # Standing/seated presenter sits in upper-middle band (0.14..0.58); foreground audience heads sit > 0.66
        if 0.14 <= cy <= 0.58:
            score += 0.35
        elif cy > 0.66:
            score -= 0.75
        if prev_cx is not None and prev_cy is not None:
            dist = ((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2) ** 0.5
            score -= dist * 0.40
        if score > best_score:
            best_score = score
            best_box = (int(fx), int(fy), int(fw), int(fh))
    return best_box


def analyze_video_visuals(
    video_path: Path,
    project_id: str,
    a_roll_version: int = 1,
    *,
    sample_fps: float = 2.0,
    on_progress: ProgressFn | None = None,
) -> VisualAnalysisDocument:
    """Analyze A-roll video for Kalman-smoothed subject tracking, face boxes, framing, and safe zones."""
    probe = probe_media(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or probe.fps or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max(1, int(probe.duration_sec * src_fps)))
    step = max(1, int(round(src_fps / max(0.25, sample_fps))))

    face_cascade = _load_face_cascade()
    yunet_det: Any | None = None
    yunet_dims: tuple[int, int] | None = None
    kalman = _Kalman2D()
    frames_out: list[FrameVisualTelemetry] = []
    prev_gray: np.ndarray | None = None
    last_speaker_xy: tuple[float, float] | None = None

    decoded_w = probe.width or 1920
    decoded_h = probe.height or 1080
    try:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx == 0:
                decoded_h, decoded_w = frame.shape[:2]
                ds = min(1.0, 640.0 / float(max(1, decoded_w, decoded_h)))
                dw = max(64, int(round(decoded_w * ds)))
                dh = max(64, int(round(decoded_h * ds)))
                yunet_det = _load_yunet_detector(dw, dh)
                if yunet_det is not None:
                    yunet_dims = (dw, dh)
            if frame_idx % step == 0:
                ts = round(frame_idx / float(src_fps), 3)
                h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                face_box: list[float] | None = None
                eye_line: float | None = None
                detected_faces: Any = []
                if yunet_det is not None and yunet_dims is not None:
                    detected_faces = _detect_faces_yunet(yunet_det, frame, yunet_dims[0], yunet_dims[1])
                elif face_cascade is not None:
                    detected_faces = face_cascade.detectMultiScale(
                        gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36)
                    )
                if len(detected_faces) > 0:
                    picked = _pick_primary_speaker_face(
                        detected_faces,
                        w,
                        h,
                        prev_cx=last_speaker_xy[0] if last_speaker_xy else None,
                        prev_cy=last_speaker_xy[1] if last_speaker_xy else None,
                    )
                    if picked is not None:
                        fx, fy, fw, fh = picked
                        face_box = [round(fx / w, 4), round(fy / h, 4), round(fw / w, 4), round(fh / h, 4)]
                        eye_line = round((fy + 0.38 * fh) / h, 4)
                        last_speaker_xy = ((fx + 0.5 * fw) / w, (fy + 0.5 * fh) / h)

                subj_box, motion_energy = _detect_subject_salience(frame, prev_gray)
                if face_box:
                    raw_cx = face_box[0] + face_box[2] * 0.5
                    raw_cy = face_box[1] + face_box[3] * 0.5
                else:
                    raw_cx = subj_box[0] + subj_box[2] * 0.5
                    raw_cy = subj_box[1] + subj_box[3] * 0.5

                smooth_cx, smooth_cy = kalman.update(raw_cx, raw_cy)
                safe_zones = _compute_safe_zones(gray, face_box, subj_box)
                colors = _extract_dominant_hex_colors(frame, k=3)
                framing = _classify_framing(face_box, subj_box)

                frames_out.append(
                    FrameVisualTelemetry(
                        timestamp_sec=ts,
                        face_box_norm=face_box,
                        eye_line_y_norm=eye_line,
                        subject_box_norm=subj_box,
                        subject_center_norm=[round(smooth_cx, 4), round(smooth_cy, 4)],
                        framing=framing,  # type: ignore[arg-type]
                        motion_energy=motion_energy,
                        dominant_colors=colors,
                        safe_zones=safe_zones,
                    )
                )
                prev_gray = gray
                if on_progress and total_frames > 0:
                    on_progress(min(0.95, frame_idx / float(total_frames)), f"Analyzing visual frame at {ts:.1f}s...")
            frame_idx += 1
    finally:
        cap.release()

    return VisualAnalysisDocument(
        project_id=project_id,
        a_roll_version=a_roll_version,
        sample_fps=sample_fps,
        width=decoded_w,
        height=decoded_h,
        duration_sec=max(0.1, probe.duration_sec),
        has_subject_mask=True,
        frames=frames_out,
    )
