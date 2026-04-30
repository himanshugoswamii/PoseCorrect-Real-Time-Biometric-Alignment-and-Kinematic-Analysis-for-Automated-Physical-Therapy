"""
Real-time Pose Estimation with Hybrid Pose Matching
Uses OpenCV + MediaPipe Tasks API to extract 33 3D pose landmarks,
validate poses via k-NN classifier + cosine similarity gate + per-angle
grading, and overlay colour-coded feedback.
"""

import argparse
import os
import cv2
import math
import numpy as np
import mediapipe as mp

from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

from pose_utils import (
    normalize_landmarks,
    cosine_similarity,
    PoseReference,
    landmarks_to_array,
)
from signal_filters import LandmarkOneEuroFilter
from rep_state_machine import (
    RepetitionCounter,
    RepExerciseProfile,
    SQUAT_PROFILE,
    PUSHUP_PROFILE,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "pose_landmarker.task")
CLASSIFIER_PATH = os.path.join(SCRIPT_DIR, "pose_classifier.pkl")
REFERENCE_PATH = os.path.join(SCRIPT_DIR, "pose_references.json")

# ---------------------------------------------------------------------------
# Landmark indices (MediaPipe Pose – 33 landmarks)
# ---------------------------------------------------------------------------
class LM:
    LEFT_SHOULDER  = 11
    LEFT_ELBOW     = 13
    LEFT_WRIST     = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW    = 14
    RIGHT_WRIST    = 16
    LEFT_HIP       = 23
    LEFT_KNEE      = 25
    LEFT_ANKLE     = 27
    RIGHT_HIP      = 24
    RIGHT_KNEE     = 26
    RIGHT_ANKLE    = 28

# ---------------------------------------------------------------------------
# Angle definitions  (joint_a -> vertex_b -> joint_c)
# ---------------------------------------------------------------------------
ANGLE_DEFS: dict[str, tuple[int, int, int]] = {
    "L Elbow":    (LM.LEFT_SHOULDER,   LM.LEFT_ELBOW,     LM.LEFT_WRIST),
    "R Elbow":    (LM.RIGHT_SHOULDER,  LM.RIGHT_ELBOW,    LM.RIGHT_WRIST),
    "L Knee":     (LM.LEFT_HIP,        LM.LEFT_KNEE,      LM.LEFT_ANKLE),
    "R Knee":     (LM.RIGHT_HIP,       LM.RIGHT_KNEE,     LM.RIGHT_ANKLE),
    "L Shoulder": (LM.LEFT_HIP,        LM.LEFT_SHOULDER,   LM.LEFT_ELBOW),
    "R Shoulder": (LM.RIGHT_HIP,       LM.RIGHT_SHOULDER,  LM.RIGHT_ELBOW),
    "L Hip":      (LM.LEFT_SHOULDER,   LM.LEFT_HIP,       LM.LEFT_KNEE),
    "R Hip":      (LM.RIGHT_SHOULDER,  LM.RIGHT_HIP,      LM.RIGHT_KNEE),
}

# ---------------------------------------------------------------------------
# Target Poses  (angle_label -> {target, tol, weight})
# ---------------------------------------------------------------------------
TARGET_POSES: dict[str, dict[str, dict]] = {
    "Warrior II": {
        "L Knee":  {"target": 90,  "tol": 30.0, "weight": 1.5},
        "R Knee":  {"target": 155, "tol": 35.0, "weight": 1.0},
        "L Elbow": {"target": 170, "tol": 40.0, "weight": 0.7},
        "R Elbow": {"target": 170, "tol": 40.0, "weight": 0.7},
    },
    "Plank": {
        "L Hip":  {"target": 175, "tol": 45.0, "weight": 1.0},
        "R Hip":  {"target": 175, "tol": 45.0, "weight": 1.0},
        "L Knee": {"target": 175, "tol": 45.0, "weight": 0.8},
        "R Knee": {"target": 175, "tol": 45.0, "weight": 0.8},
    },
    "Cobra Pose": {
        "L Elbow": {"target": 155, "tol": 45.0, "weight": 0.8},
        "R Elbow": {"target": 155, "tol": 45.0, "weight": 0.8},
        "L Hip":   {"target": 140, "tol": 40.0, "weight": 1.5},
        "R Hip":   {"target": 140, "tol": 40.0, "weight": 1.5},
        "L Knee":  {"target": 175, "tol": 40.0, "weight": 0.6},
        "R Knee":  {"target": 175, "tol": 40.0, "weight": 0.6},
    },
}

POSE_NAMES = list(TARGET_POSES.keys())
VISIBILITY_THRESHOLD = 0.15
SIMILARITY_THRESHOLD = 0.65
KNN_CONFIDENCE_THRESHOLD = 0.70
# Warn when fewer than this fraction of *weighted* joints are gradable (not occluded).
COVERAGE_WARN_THRESHOLD = 0.30
# Side-view fallback: if one side is occluded, reuse opposite-side angle generously.
MIRROR_PROXY_FACTOR = 0.90

# ---------------------------------------------------------------------------
# Skeletal connections
# ---------------------------------------------------------------------------
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# ---------------------------------------------------------------------------
# Display colours (BGR)
# ---------------------------------------------------------------------------
COL_GREEN   = (0, 220, 0)
COL_RED     = (0, 0, 220)
COL_YELLOW  = (0, 255, 255)
COL_WHITE   = (255, 255, 255)
COL_GREY    = (130, 130, 130)
COL_BG      = (40, 40, 40)
COL_JOINT   = (0, 0, 255)
COL_CYAN    = (255, 200, 0)

# ---------------------------------------------------------------------------
# k-NN classifier (optional — loaded if available)
# ---------------------------------------------------------------------------
_knn_model = None

def load_knn_classifier():
    global _knn_model
    if not os.path.isfile(CLASSIFIER_PATH):
        return
    try:
        import joblib
        _knn_model = joblib.load(CLASSIFIER_PATH)
        print(f"[INFO] k-NN classifier loaded from {CLASSIFIER_PATH}")
    except Exception as e:
        print(f"[WARN] Could not load classifier: {e}")
        _knn_model = None


def knn_predict(world_lms) -> tuple[str | None, float]:
    """Classify the current pose via k-NN.
    Returns (predicted_class, confidence) or (None, 0.0) if unavailable."""
    if _knn_model is None:
        return None, 0.0
    vec = normalize_landmarks(world_lms).reshape(1, -1)
    proba = _knn_model.predict_proba(vec)[0]
    best_idx = int(np.argmax(proba))
    return _knn_model.classes_[best_idx], float(proba[best_idx])


# ===================================================================
#  Core helpers
# ===================================================================

class AngleSmoother:
    """Per-joint Exponential Moving Average (EMA) filter."""

    def __init__(self, alpha: float = 0.2):
        self._prev: dict[str, float] = {}
        self._alpha = alpha

    def reset(self) -> None:
        """Clear history — call on mode change to avoid stale state bleed."""
        self._prev.clear()

    def smooth(self, label: str, raw_angle: float) -> float:
        if label not in self._prev:
            self._prev[label] = raw_angle
            return raw_angle
        smoothed = self._alpha * raw_angle + (1.0 - self._alpha) * self._prev[label]
        self._prev[label] = smoothed
        return smoothed


def calculate_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle (degrees) at vertex **b** via dot-product on 3-D vectors."""
    u = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    v = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    cosine = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return math.degrees(math.acos(cosine))


def get_landmark_coords(landmarks, idx):
    lm = landmarks[idx]
    return np.array([lm.x, lm.y, lm.z])


def _landmark_px(landmarks, idx, w, h):
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)


def _get_visibility(lms, idx) -> float:
    return getattr(lms[idx], "visibility", 1.0)


def is_angle_occluded(world_lms, label: str) -> bool:
    ia, ib, ic = ANGLE_DEFS[label]
    return any(
        _get_visibility(world_lms, i) < VISIBILITY_THRESHOLD
        for i in (ia, ib, ic)
    )


# ===================================================================
#  Per-frame angle computation
# ===================================================================

def compute_smoothed_angles(world_lms, smoother: AngleSmoother) -> dict[str, float]:
    pts = landmarks_to_array(world_lms)
    return compute_smoothed_angles_from_pts(pts, smoother)


def compute_smoothed_angles_from_pts(
    pts: np.ndarray, smoother: AngleSmoother, *, use_ema: bool = True
) -> dict[str, float]:
    """Compute angles from 3D points, optionally applying EMA smoothing.

    When the One Euro filter is active on the landmark coordinates, set
    *use_ema=False* to avoid double-smoothing (Euro already handles jitter).
    """
    angles: dict[str, float] = {}
    for label, (ia, ib, ic) in ANGLE_DEFS.items():
        raw = calculate_angle(pts[ia], pts[ib], pts[ic])
        angles[label] = smoother.smooth(label, raw) if use_ema else raw
    return angles


def enhance_low_light(frame_bgr: np.ndarray) -> np.ndarray:
    """CLAHE on L channel — improves landmark stability in dim scenes."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l2 = clahe.apply(l_ch)
    merged = cv2.merge([l2, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def angle_min_visibility(world_lms, label: str) -> float:
    ia, ib, ic = ANGLE_DEFS[label]
    return min(_get_visibility(world_lms, i) for i in (ia, ib, ic))


def mirror_label(label: str) -> str | None:
    if label.startswith("L "):
        return "R " + label[2:]
    if label.startswith("R "):
        return "L " + label[2:]
    return None


def angle_accuracy(current: float, target: float, tol: float) -> float:
    return max(0.0, 1.0 - abs(current - target) / tol) if tol > 0 else float(current == target)


def _standing_pose_alignment(
    pose_name: str | None, screen_lms
) -> tuple[float, str]:
    """Warrior II must be standing: hips clearly below shoulders on screen (image y down)."""
    if pose_name != "Warrior II" or screen_lms is None or len(screen_lms) < 25:
        return 1.0, ""
    sy = (screen_lms[LM.LEFT_SHOULDER].y + screen_lms[LM.RIGHT_SHOULDER].y) / 2.0
    hy = (screen_lms[LM.LEFT_HIP].y + screen_lms[LM.RIGHT_HIP].y) / 2.0
    if (hy - sy) > 0.06:
        return 1.0, ""
    return 0.2, "Not standing — Warrior II is an upright pose"


def _confidence_weighted_form_score(
    angles: dict[str, float],
    world_lms,
    pose_name: str,
    screen_lms=None,
) -> float:
    """Visibility-weighted match; denominator is full pose weight so occluded joints hurt.

    Internal helper — called from evaluate_pose() to keep the two scores in sync.
    """
    targets = TARGET_POSES[pose_name]
    full_w = sum(float(s["weight"]) for s in targets.values())
    if full_w < 1e-9:
        return 0.0
    num = 0.0
    for label, spec in targets.items():
        w = float(spec["weight"])
        tol = float(spec["tol"])
        target = float(spec["target"])

        if not is_angle_occluded(world_lms, label):
            v = angle_min_visibility(world_lms, label)
            match_factor = angle_accuracy(float(angles[label]), target, tol)
            num += w * match_factor * v
            continue

        mirror = mirror_label(label)
        if mirror and mirror in targets and not is_angle_occluded(world_lms, mirror):
            mirror_v = angle_min_visibility(world_lms, mirror)
            mirror_acc = angle_accuracy(float(angles.get(mirror, 0.0)), target, tol)
            num += w * mirror_acc * mirror_v * MIRROR_PROXY_FACTOR
    base = (num / full_w) * 100.0
    mult, _ = _standing_pose_alignment(pose_name, screen_lms)
    return base * mult


# Keep backward-compatible public name
def confidence_weighted_form_score(
    angles: dict[str, float],
    world_lms,
    pose_name: str | None,
    screen_lms=None,
) -> float:
    """Public wrapper — returns 0.0 for non-target poses."""
    if pose_name is None or pose_name not in TARGET_POSES:
        return 0.0
    return _confidence_weighted_form_score(angles, world_lms, pose_name, screen_lms)


# ===================================================================
#  Three-layer pose evaluation
# ===================================================================

GRADE_GOOD = "good"
GRADE_FAIR = "fair"
GRADE_MISS = "miss"


def evaluate_pose(
    angles: dict[str, float],
    world_lms,
    pose_name: str | None,
    reference: PoseReference,
    screen_lms=None,
) -> tuple[dict[str, str | None], float, str, float]:
    """Three-layer evaluation:  k-NN -> cosine similarity -> per-angle.

    Returns (joint_grade, match_score, status_msg, confidence_weighted_score).
    """
    joint_grade: dict[str, str | None] = {}
    if pose_name is None or pose_name not in TARGET_POSES:
        return joint_grade, 0.0, "", 0.0

    targets = TARGET_POSES[pose_name]

    # --- Layer 1: k-NN classifier gate ---
    knn_class, knn_conf = knn_predict(world_lms)
    if knn_class is not None:
        if knn_class != pose_name or knn_conf < KNN_CONFIDENCE_THRESHOLD:
            for label in targets:
                joint_grade[label] = GRADE_MISS
            detected = knn_class if knn_conf >= 0.4 else "Unknown"
            msg = f"Wrong pose (saw: {detected} {knn_conf:.0%})"
            return joint_grade, knn_conf * 20, msg, 0.0

    # --- Layer 2: cosine similarity gate ---
    sim = 0.0
    if reference.has_reference(pose_name):
        sim = reference.similarity(pose_name, world_lms)
        if sim < SIMILARITY_THRESHOLD:
            for label in targets:
                joint_grade[label] = GRADE_MISS
            return joint_grade, sim * 100, f"Shape mismatch (sim: {sim:.0%})", 0.0

    # --- Layer 3: per-angle grading ---
    # Divide by the *full* target weight so occluded / missing joints count as zero
    # contribution (otherwise averaging only visible joints inflates the score).
    full_weight = sum(float(spec["weight"]) for spec in targets.values())
    weighted_sum = 0.0
    visible_weight = 0.0

    for label, spec in targets.items():
        target_deg = spec["target"]
        tol = spec["tol"]
        w_factor = float(spec["weight"])

        if is_angle_occluded(world_lms, label):
            joint_grade[label] = None
            mirror = mirror_label(label)
            if mirror and mirror in targets and not is_angle_occluded(world_lms, mirror):
                mirror_acc = angle_accuracy(float(angles.get(mirror, 0.0)), target_deg, tol)
                weighted_sum += w_factor * mirror_acc * MIRROR_PROXY_FACTOR
                visible_weight += w_factor * MIRROR_PROXY_FACTOR
            continue

        visible_weight += w_factor

        current = angles.get(label, 0.0)
        error = abs(current - target_deg)

        if error <= tol * 0.75:
            joint_grade[label] = GRADE_GOOD
        elif error <= tol:
            joint_grade[label] = GRADE_FAIR
        else:
            joint_grade[label] = GRADE_MISS

        accuracy = angle_accuracy(current, target_deg, tol)
        weighted_sum += w_factor * accuracy

    score = (weighted_sum / full_weight * 100.0) if full_weight > 0 else 0.0

    align_mult, align_msg = _standing_pose_alignment(pose_name, screen_lms)
    score *= align_mult

    coverage = visible_weight / full_weight if full_weight > 0 else 0.0
    parts: list[str] = []
    if reference.has_reference(pose_name):
        parts.append(f"sim: {sim:.0%}")
    if coverage < COVERAGE_WARN_THRESHOLD:
        parts.append(f"Low coverage ({coverage:.0%} of pose scored)")
    if align_msg:
        parts.append(align_msg)

    status_extra = "  ".join(parts)
    cw_score = _confidence_weighted_form_score(angles, world_lms, pose_name, screen_lms)
    return joint_grade, score, status_extra, cw_score


# ===================================================================
#  Bone-colour map
# ===================================================================

_GRADE_COLOR = {
    GRADE_GOOD: COL_GREEN,
    GRADE_FAIR: COL_YELLOW,
    GRADE_MISS: COL_RED,
    None:       COL_WHITE,
}

_GRADE_PRIORITY = {COL_RED: 3, COL_YELLOW: 2, COL_GREEN: 1, COL_WHITE: 0}


def build_bone_colors(
    joint_grade: dict[str, str | None],
) -> dict[frozenset, tuple[int, int, int]]:
    colors: dict[frozenset, tuple[int, int, int]] = {}
    for label, grade in joint_grade.items():
        ia, ib, ic = ANGLE_DEFS[label]
        color = _GRADE_COLOR.get(grade, COL_GREY)
        for edge in (frozenset((ia, ib)), frozenset((ib, ic))):
            prev = colors.get(edge)
            if prev is None or _GRADE_PRIORITY.get(color, 0) > _GRADE_PRIORITY.get(prev, 0):
                colors[edge] = color
    return colors


# ===================================================================
#  Drawing functions
# ===================================================================

def draw_skeleton(frame, screen_lms, world_lms, bone_colors=None):
    h, w, _ = frame.shape
    for (i, j) in POSE_CONNECTIONS:
        if i >= len(screen_lms) or j >= len(screen_lms):
            continue
        key = frozenset((i, j))
        if bone_colors and key in bone_colors:
            col = bone_colors[key]
        elif (_get_visibility(world_lms, i) < VISIBILITY_THRESHOLD
              or _get_visibility(world_lms, j) < VISIBILITY_THRESHOLD):
            col = COL_WHITE
        else:
            col = COL_GREY
        pt1 = _landmark_px(screen_lms, i, w, h)
        pt2 = _landmark_px(screen_lms, j, w, h)
        cv2.line(frame, pt1, pt2, col, 2, cv2.LINE_AA)

    for idx in range(len(screen_lms)):
        px, py = _landmark_px(screen_lms, idx, w, h)
        cv2.circle(frame, (px, py), 4, COL_JOINT, -1, cv2.LINE_AA)


def draw_angle_labels(frame, screen_lms, world_lms, angles, joint_grade=None):
    h, w, _ = frame.shape
    for label, (_, ib, _) in ANGLE_DEFS.items():
        if label not in angles:
            continue
        px, py = _landmark_px(screen_lms, ib, w, h)

        if is_angle_occluded(world_lms, label):
            col, text = COL_WHITE, f"{label}: OCCLUDED"
        elif joint_grade and label in joint_grade:
            grade = joint_grade[label]
            if grade is None:
                col, text = COL_WHITE, f"{label}: OCCLUDED"
            else:
                col = _GRADE_COLOR.get(grade, COL_YELLOW)
                text = f"{label}: {angles[label]:.1f}"
        else:
            col, text = COL_YELLOW, f"{label}: {angles[label]:.1f}"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        overlay = frame.copy()
        cv2.rectangle(overlay, (px + 10, py - th - 6),
                      (px + tw + 16, py + 6), COL_BG, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, text, (px + 13, py),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 2, cv2.LINE_AA)


def draw_hud(frame, angles, world_lms, pose_name):
    labels = (
        list(TARGET_POSES[pose_name].keys())
        if pose_name and pose_name in TARGET_POSES
        else ["L Elbow", "R Elbow", "L Knee", "R Knee"]
    )
    y = 30
    for label in labels:
        if label not in angles:
            continue
        if is_angle_occluded(world_lms, label):
            text, col = f"{label}: OCCLUDED", COL_WHITE
        else:
            target_txt = ""
            if pose_name and pose_name in TARGET_POSES:
                spec = TARGET_POSES[pose_name].get(label)
                if spec is not None:
                    target_txt = f"  (target {spec['target']:.0f})"
            text, col = f"{label}: {angles[label]:.1f} deg{target_txt}", COL_WHITE
        cv2.putText(frame, text, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, col, 2, cv2.LINE_AA)
        y += 28


def draw_rep_panel(
    frame,
    profile_name: str,
    reps: int,
    state: str,
    primary_angle: float | None,
    primary_label: str | None,
):
    h, w, _ = frame.shape
    bx, bw = w // 2 - 160, 320
    by = 24
    overlay = frame.copy()
    cv2.rectangle(overlay, (bx, by), (bx + bw, by + 110), COL_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(
        frame,
        f"Rep mode: {profile_name}",
        (bx + 12, by + 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        COL_YELLOW,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Reps: {reps}",
        (bx + 12, by + 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        COL_GREEN,
        2,
        cv2.LINE_AA,
    )
    phase_txt = f"Phase: {state.replace('_', ' ')}"
    cv2.putText(
        frame,
        phase_txt,
        (bx + 12, by + 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        COL_WHITE,
        1,
        cv2.LINE_AA,
    )
    if primary_angle is not None and primary_label:
        cv2.putText(
            frame,
            f"{primary_label}: {primary_angle:.0f} deg",
            (bx + 12, by + 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COL_CYAN,
            1,
            cv2.LINE_AA,
        )


def draw_match_score(
    frame,
    score,
    pose_name,
    status_msg,
    reference,
    confidence_score: float = 0.0,
    dynamic_profile: RepExerciseProfile | None = None,
):
    h, w, _ = frame.shape
    if dynamic_profile is not None:
        cv2.putText(
            frame,
            "Static pose: off (rep mode)",
            (w - 320, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            COL_YELLOW,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Press 0 for free / static",
            (w - 300, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COL_GREY,
            1,
            cv2.LINE_AA,
        )
        return

    title = pose_name if pose_name else "Free Mode"
    cv2.putText(frame, title, (w - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, COL_YELLOW, 2, cv2.LINE_AA)

    if not pose_name:
        cv2.putText(frame, "Press 1/2/3 to pick a pose", (w - 310, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, COL_GREY, 1, cv2.LINE_AA)
        return

    bar_x, bar_y, bar_w, bar_h = w - 260, 45, 220, 20
    fill = int(bar_w * min(score, 100) / 100)

    if score >= 80:
        bar_col = COL_GREEN
    elif score >= 50:
        bar_col = COL_YELLOW
    else:
        bar_col = COL_RED

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), COL_GREY, 1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), bar_col, -1)
    cv2.putText(frame, f"Match: {score:.0f}%", (bar_x, bar_y + bar_h + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COL_WHITE, 2, cv2.LINE_AA)

    if pose_name:
        cv2.putText(
            frame,
            f"Vis-weighted: {confidence_score:.0f}%",
            (bar_x, bar_y + bar_h + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COL_CYAN,
            1,
            cv2.LINE_AA,
        )

    info_y = bar_y + bar_h + 68

    if status_msg:
        if "Wrong" in status_msg or "mismatch" in status_msg:
            msg_col = COL_RED
        elif "Low coverage" in status_msg or "Not standing" in status_msg:
            msg_col = COL_YELLOW
        else:
            msg_col = COL_CYAN
        cv2.putText(frame, status_msg, (bar_x, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, msg_col, 1, cv2.LINE_AA)
        info_y += 22

    if reference.has_reference(pose_name):
        cv2.putText(frame, "Ref: calibrated", (bar_x, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_GREEN, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Press R to calibrate", (bar_x, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_CYAN, 1, cv2.LINE_AA)

    knn_tag = "k-NN: loaded" if _knn_model is not None else "k-NN: not found"
    cv2.putText(frame, knn_tag, (bar_x, info_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, COL_GREY, 1, cv2.LINE_AA)


def draw_instructions(frame, low_light: bool, euro_on: bool):
    h, _, _ = frame.shape
    ll = "ON" if low_light else "OFF"
    eu = "ON" if euro_on else "OFF"
    lines = [
        "0: Free Mode",
        "1: Warrior II",
        "2: Plank",
        "3: Cobra Pose",
        "4: Squat reps",
        "5: Push-up reps",
        f"l: Low-light ({ll})",
        "r: Record reference (pose 1–3, body seen)",
        "q: Quit",
        f"Euro smooth: {eu}",
    ]
    y = h - 20 * len(lines) - 10
    for line in lines:
        cv2.putText(frame, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, COL_GREY, 1, cv2.LINE_AA)
        y += 20


# ===================================================================
#  Main loop
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="PoseCorrect — real-time pose feedback")
    parser.add_argument(
        "--low-light",
        action="store_true",
        help="Enable CLAHE enhancement by default (toggle with L in the window).",
    )
    parser.add_argument(
        "--no-euro",
        action="store_true",
        help="Disable One Euro landmark smoothing.",
    )
    args = parser.parse_args()

    if not os.path.isfile(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}")
        print("Download from: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models")
        return

    load_knn_classifier()

    reference = PoseReference()
    reference.load(REFERENCE_PATH)
    if any(reference.has_reference(p) for p in POSE_NAMES):
        print(f"[INFO] Loaded saved references from {REFERENCE_PATH}")

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = None
    for idx in range(4):
        test = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if test.isOpened():
            print(f"[INFO] Webcam found at index {idx}")
            cap = test
            break
        test.release()

    if cap is None:
        print("[ERROR] Cannot open webcam on any index (0-3).")
        print("        Check Settings > Privacy & Security > Camera on Windows.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    smoother = AngleSmoother(alpha=0.2)
    euro_filter = None if args.no_euro else LandmarkOneEuroFilter()
    use_low_light = bool(args.low_light)
    active_pose: str | None = None
    dynamic_profile: RepExerciseProfile | None = None
    rep_counter = RepetitionCounter(SQUAT_PROFILE)
    last_world_lms = None
    rep_reps = 0
    rep_state = "top"
    rep_angle: float | None = None
    rep_label: str | None = None

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        print(
            "[INFO] Keys: 1-3=poses  4=Squat reps  5=Push-up reps  0=Free  "
            "l=low-light  r=Record  q=Quit"
        )
        frame_ts = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            proc = enhance_low_light(frame) if use_low_light else frame
            rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            frame_ts += 33
            result = landmarker.detect_for_video(mp_image, frame_ts)

            joint_grade: dict[str, str | None] = {}
            match_score = 0.0
            status_msg = ""
            confidence_score = 0.0
            bone_colors = None

            if result.pose_landmarks:
                screen_lms = result.pose_landmarks[0]
                world_lms  = result.pose_world_landmarks[0]
                last_world_lms = world_lms

                pts = landmarks_to_array(world_lms)
                t_sec = frame_ts / 1000.0
                if euro_filter is not None:
                    pts = euro_filter.apply(pts, t_sec)
                angles = compute_smoothed_angles_from_pts(
                    pts, smoother, use_ema=(euro_filter is None)
                )

                if dynamic_profile is not None:
                    rep_reps, rep_state, rep_angle, rep_label = rep_counter.update(
                        angles,
                        lambda k: angle_min_visibility(world_lms, k),
                    )
                    bone_colors = None
                else:
                    joint_grade, match_score, status_msg, confidence_score = evaluate_pose(
                        angles, world_lms, active_pose, reference, screen_lms
                    )
                    bone_colors = build_bone_colors(joint_grade) if joint_grade else None

                draw_skeleton(frame, screen_lms, world_lms, bone_colors)
                draw_angle_labels(frame, screen_lms, world_lms, angles, joint_grade)
                draw_hud(frame, angles, world_lms, active_pose)

                if dynamic_profile is not None:
                    draw_rep_panel(
                        frame,
                        dynamic_profile.name,
                        rep_reps,
                        rep_state,
                        rep_angle,
                        rep_label,
                    )

            draw_match_score(
                frame,
                match_score,
                active_pose,
                status_msg,
                reference,
                confidence_score=confidence_score,
                dynamic_profile=dynamic_profile,
            )
            draw_instructions(frame, use_low_light, euro_filter is not None)
            cv2.imshow("PoseCorrect — Pose Estimation", frame)

            key = cv2.waitKey(5) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("l"):
                use_low_light = not use_low_light
                print(f"[INFO] Low-light enhancement: {'ON' if use_low_light else 'OFF'}")
            elif key == ord("0"):
                active_pose = None
                dynamic_profile = None
                smoother.reset()
                print("[INFO] Free Mode")
            elif key == ord("1"):
                active_pose = POSE_NAMES[0]
                dynamic_profile = None
                smoother.reset()
                print(f"[INFO] Target: {active_pose}")
            elif key == ord("2"):
                active_pose = POSE_NAMES[1]
                dynamic_profile = None
                smoother.reset()
                print(f"[INFO] Target: {active_pose}")
            elif key == ord("3"):
                active_pose = POSE_NAMES[2]
                dynamic_profile = None
                smoother.reset()
                print(f"[INFO] Target: {active_pose}")
            elif key == ord("4"):
                active_pose = None
                dynamic_profile = SQUAT_PROFILE
                rep_counter = RepetitionCounter(SQUAT_PROFILE)
                rep_reps, rep_state, rep_angle, rep_label = 0, "top", None, None
                smoother.reset()
                print("[INFO] Rep mode: Squat (knee flexion)")
            elif key == ord("5"):
                active_pose = None
                dynamic_profile = PUSHUP_PROFILE
                rep_counter = RepetitionCounter(PUSHUP_PROFILE)
                rep_reps, rep_state, rep_angle, rep_label = 0, "top", None, None
                smoother.reset()
                print("[INFO] Rep mode: Push-up (elbow flexion)")
            elif key in (ord("r"), ord("R")):
                if dynamic_profile is not None:
                    print(
                        "[WARN] Reference only works for Warrior II, Plank, or Cobra — "
                        "press 1/2/3 first (not Squat/Push-up rep mode)."
                    )
                elif not active_pose:
                    print(
                        "[WARN] Select a yoga pose with keys 1, 2, or 3 before recording "
                        "(not Free mode)."
                    )
                elif last_world_lms is None:
                    print(
                        "[WARN] No pose detected — click the video window for focus, "
                        "then stay in frame and try again."
                    )
                else:
                    reference.record(active_pose, last_world_lms)
                    reference.save(REFERENCE_PATH)
                    sim = reference.similarity(active_pose, last_world_lms)
                    print(
                        f"[INFO] Reference recorded for '{active_pose}' "
                        f"(self-sim: {sim:.2%})"
                    )
                    print(f"       Saved to {REFERENCE_PATH}")

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()
