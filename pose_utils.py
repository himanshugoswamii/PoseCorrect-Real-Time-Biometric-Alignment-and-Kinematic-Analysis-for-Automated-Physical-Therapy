"""
Shared utilities for pose normalization and comparison.
Used by both the live estimator and the offline classifier builder.
"""

import json
import numpy as np

NUM_LANDMARKS = 33
VECTOR_DIM = NUM_LANDMARKS * 3  # 99

LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12


def landmarks_to_array(world_lms) -> np.ndarray:
    """Convert a MediaPipe landmark list to a (33, 3) numpy array."""
    return np.array([[lm.x, lm.y, lm.z] for lm in world_lms], dtype=np.float64)


def normalize_landmarks(world_lms) -> np.ndarray:
    """Normalize landmarks to a camera/scale-invariant 99-dim vector.

    1. Convert to (33, 3) array
    2. Translate so mid-hip is the origin
    3. Scale by average torso length (hip-to-shoulder)
    4. Flatten to 99-dim
    """
    if isinstance(world_lms, np.ndarray) and world_lms.shape == (NUM_LANDMARKS, 3):
        pts = world_lms.copy()
    else:
        if hasattr(world_lms, '__len__') and len(world_lms) < NUM_LANDMARKS:
            raise ValueError(
                f"Expected {NUM_LANDMARKS} landmarks, got {len(world_lms)}. "
                "Partial detections cannot be normalized."
            )
        pts = landmarks_to_array(world_lms)

    mid_hip = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2.0
    pts -= mid_hip

    torso_l = np.linalg.norm(pts[LEFT_SHOULDER] - pts[LEFT_HIP])
    torso_r = np.linalg.norm(pts[RIGHT_SHOULDER] - pts[RIGHT_HIP])
    torso_len = (torso_l + torso_r) / 2.0

    if torso_len > 1e-6:
        pts /= torso_len

    return pts.flatten()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two flat vectors."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class PoseReference:
    """Stores and compares normalized reference pose vectors.
    Supports JSON persistence so calibrations survive across sessions."""

    def __init__(self):
        self._refs: dict[str, list[float]] = {}

    def record(self, pose_name: str, world_lms) -> None:
        vec = normalize_landmarks(world_lms)
        self._refs[pose_name] = vec.tolist()

    def has_reference(self, pose_name: str) -> bool:
        return pose_name in self._refs

    def similarity(self, pose_name: str, world_lms) -> float:
        if pose_name not in self._refs:
            return 0.0
        ref = np.array(self._refs[pose_name], dtype=np.float64)
        if ref.shape != (VECTOR_DIM,):
            return 0.0  # corrupted / truncated reference
        try:
            cur = normalize_landmarks(world_lms)
        except ValueError:
            return 0.0
        return cosine_similarity(ref, cur)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self._refs, f, indent=2)

    def load(self, path: str) -> None:
        try:
            with open(path, "r") as f:
                self._refs = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
