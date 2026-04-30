"""
Shared pose processing for CLI and web dashboard.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

import pose_estimation as pe
from pose_utils import PoseReference, landmarks_to_array
from rep_state_machine import (
    RepetitionCounter,
    RepExerciseProfile,
    SQUAT_PROFILE,
    PUSHUP_PROFILE,
)
from signal_filters import LandmarkOneEuroFilter


def _make_landmarker(model_path: str) -> vision.PoseLandmarker:
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


class PoseRuntime:
    """One instance owns a PoseLandmarker and all session state."""

    def __init__(
        self,
        model_path: str,
        reference_path: str,
        *,
        use_euro: bool = True,
    ):
        pe.load_knn_classifier()
        self._lm = _make_landmarker(model_path)
        self.reference = PoseReference()
        self.reference.load(reference_path)
        self.smoother = pe.AngleSmoother(alpha=0.2)
        self.euro = LandmarkOneEuroFilter() if use_euro else None
        self.frame_ts = 0
        self.active_pose: str | None = None
        self.dynamic_profile: RepExerciseProfile | None = None
        self.rep_counter = RepetitionCounter(SQUAT_PROFILE)
        self.use_low_light = False
        self._last_fps_t = time.perf_counter()
        self._fps_ema = 30.0
        self._reference_path = reference_path
        self._last_world_lms = None

    def close(self) -> None:
        if self._lm is not None:
            closer = getattr(self._lm, "close", None)
            if callable(closer):
                closer()
            self._lm = None

    def set_mode(self, mode: str) -> None:
        mode = (mode or "free").lower().strip()
        self.dynamic_profile = None
        self.active_pose = None
        # Reset smoother to avoid stale state from previous pose mode
        self.smoother.reset()
        if mode in ("free", "0"):
            return
        if mode in ("warrior", "warrior_ii", "1"):
            self.active_pose = pe.POSE_NAMES[0]
        elif mode in ("plank", "2"):
            self.active_pose = pe.POSE_NAMES[1]
        elif mode in ("cobra", "3"):
            self.active_pose = pe.POSE_NAMES[2]
        elif mode in ("squat", "4"):
            self.dynamic_profile = SQUAT_PROFILE
            self.rep_counter = RepetitionCounter(SQUAT_PROFILE)
        elif mode in ("pushup", "push-up", "5"):
            self.dynamic_profile = PUSHUP_PROFILE
            self.rep_counter = RepetitionCounter(PUSHUP_PROFILE)

    def toggle_euro(self) -> bool:
        """Toggle One Euro smoothing on/off.  Returns new state."""
        if self.euro is not None:
            self.euro = None
            return False
        self.euro = LandmarkOneEuroFilter()
        return True

    def record_reference(self) -> tuple[bool, str]:
        """Save current skeleton as the gold-standard reference for the active static pose."""
        if self.dynamic_profile is not None:
            return False, "Switch to a yoga pose (Warrior II, Plank, or Cobra), not rep mode."
        if self.active_pose is None:
            return (
                False,
                "Select a pose first (Warrior II, Plank, or Cobra — not Free mode).",
            )
        if self._last_world_lms is None:
            return (
                False,
                "No pose in frame — step back so your full body is visible, then try again.",
            )
        self.reference.record(self.active_pose, self._last_world_lms)
        self.reference.save(self._reference_path)
        sim = self.reference.similarity(self.active_pose, self._last_world_lms)
        return True, f"Saved reference for {self.active_pose} (self-check {sim:.0%})."

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        mirror: bool = True,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """
        frame_bgr: BGR uint8, unprocessed webcam frame.

        Returns (annotated_bgr, metrics) where metrics is JSON-friendly.
        """
        t0 = time.perf_counter()
        frame = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()
        proc = pe.enhance_low_light(frame) if self.use_low_light else frame
        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self.frame_ts += 33
        result = self._lm.detect_for_video(mp_image, self.frame_ts)

        self._last_world_lms = None
        joint_grade: dict[str, str | None] = {}
        match_score = 0.0
        status_msg = ""
        confidence_score = 0.0
        angles: dict[str, float] = {}
        rep_reps = 0
        rep_state = "top"
        rep_angle: float | None = None
        rep_label: str | None = None
        bone_colors = None

        if result.pose_landmarks:
            screen_lms = result.pose_landmarks[0]
            world_lms = result.pose_world_landmarks[0]
            self._last_world_lms = world_lms

            pts = landmarks_to_array(world_lms)
            t_sec = self.frame_ts / 1000.0
            if self.euro is not None:
                pts = self.euro.apply(pts, t_sec)
            # Bypass EMA when Euro is active to avoid double-smoothing
            angles = pe.compute_smoothed_angles_from_pts(
                pts, self.smoother, use_ema=(self.euro is None)
            )

            if self.dynamic_profile is not None:
                rep_reps, rep_state, rep_angle, rep_label = self.rep_counter.update(
                    angles,
                    lambda k: pe.angle_min_visibility(world_lms, k),
                )
                bone_colors = None
            else:
                joint_grade, match_score, status_msg, confidence_score = pe.evaluate_pose(
                    angles, world_lms, self.active_pose, self.reference, screen_lms
                )
                bone_colors = (
                    pe.build_bone_colors(joint_grade) if joint_grade else None
                )

            pe.draw_skeleton(frame, screen_lms, world_lms, bone_colors)
            pe.draw_angle_labels(frame, screen_lms, world_lms, angles, joint_grade)
            pe.draw_hud(frame, angles, world_lms, self.active_pose)

            if self.dynamic_profile is not None:
                pe.draw_rep_panel(
                    frame,
                    self.dynamic_profile.name,
                    rep_reps,
                    rep_state,
                    rep_angle,
                    rep_label,
                )

        dt = max(time.perf_counter() - t0, 1e-6)
        self._fps_ema = 0.92 * self._fps_ema + 0.08 * (1.0 / dt)

        pe.draw_match_score(
            frame,
            match_score,
            self.active_pose,
            status_msg,
            self.reference,
            confidence_score=confidence_score,
            dynamic_profile=self.dynamic_profile,
        )
        pe.draw_instructions(frame, self.use_low_light, self.euro is not None)

        grades_out = {
            k: (v if v is not None else "occluded") for k, v in joint_grade.items()
        }

        ref_ok = self.active_pose is not None and self.reference.has_reference(
            self.active_pose
        )

        metrics: dict[str, Any] = {
            "fps": round(self._fps_ema, 1),
            "active_pose": self.active_pose,
            "reference_saved_for_pose": ref_ok,
            "dynamic_mode": self.dynamic_profile.name if self.dynamic_profile else None,
            "angles": {k: round(v, 1) for k, v in angles.items()},
            "match_score": round(match_score, 1),
            "confidence_weighted_score": round(confidence_score, 1),
            "status_msg": status_msg,
            "joint_grades": grades_out,
            "reps": rep_reps,
            "rep_state": rep_state,
            "rep_angle": None if rep_angle is None else round(rep_angle, 1),
            "rep_label": rep_label,
            "low_light": self.use_low_light,
            "euro_on": self.euro is not None,
        }

        return frame, metrics
