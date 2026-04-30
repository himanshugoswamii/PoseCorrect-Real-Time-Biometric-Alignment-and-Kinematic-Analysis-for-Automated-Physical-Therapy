"""
Temporal finite-state machine for counting strength / PT repetitions.
Tracks flexion–extension cycles from a primary joint angle (degrees).

Debounce: each transition requires the threshold to hold for `hold_frames`
consecutive calls, preventing overcounting under sensor noise or occlusion.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RepExerciseProfile:
    name: str
    angle_keys: tuple[str, ...]
    top_deg: float
    bottom_deg: float
    min_visibility: float = 0.35


SQUAT_PROFILE = RepExerciseProfile(
    name="Squat",
    angle_keys=("L Knee", "R Knee"),
    top_deg=150.0,
    bottom_deg=100.0,
)

PUSHUP_PROFILE = RepExerciseProfile(
    name="Push-up",
    angle_keys=("L Elbow", "R Elbow"),
    top_deg=160.0,
    bottom_deg=95.0,
)


class RepetitionCounter:
    """
    States: top → going_down → at_bottom → going_up → (rep++) → top

    Debounce: a threshold must be sustained for `hold_frames` consecutive
    frames before the FSM advances, eliminating jitter-induced false reps.
    """

    def __init__(self, profile: RepExerciseProfile, hold_frames: int = 3):
        self.profile = profile
        self.hold_frames = hold_frames
        self.state = "top"
        self.reps = 0
        self._pending_state: str | None = None
        self._hold_count = 0

    def reset(self) -> None:
        self.state = "top"
        self.reps = 0
        self._pending_state = None
        self._hold_count = 0

    def _pick_angle(
        self,
        angles: dict[str, float],
        vis_fn,
    ) -> tuple[float | None, str | None]:
        """Select primary angle: average both sides when visible, else best side."""
        visible: list[tuple[float, float, str]] = []
        for key in self.profile.angle_keys:
            if key not in angles:
                continue
            v = vis_fn(key)
            if v < self.profile.min_visibility:
                continue
            visible.append((angles[key], v, key))

        if not visible:
            return None, None

        if len(visible) >= 2:
            # Average both sides for bilateral stability
            avg_angle = sum(a for a, _, _ in visible) / len(visible)
            # Report the label of the higher-visibility side
            best = max(visible, key=lambda t: t[1])
            return avg_angle, best[2]

        return visible[0][0], visible[0][2]

    def _try_transition(self, next_state: str) -> bool:
        """Return True if the transition is confirmed after debounce hold."""
        if self._pending_state == next_state:
            self._hold_count += 1
        else:
            self._pending_state = next_state
            self._hold_count = 1

        if self._hold_count >= self.hold_frames:
            self._pending_state = None
            self._hold_count = 0
            return True
        return False

    def update(
        self,
        angles: dict[str, float],
        vis_fn,
    ) -> tuple[int, str, float | None, str | None]:
        """Returns (reps, state, primary_angle, primary_label)."""
        ang, label = self._pick_angle(angles, vis_fn)
        if ang is None:
            # No visible angle — clear pending transition to avoid stale holds
            self._pending_state = None
            self._hold_count = 0
            return self.reps, self.state, None, None

        top = self.profile.top_deg
        bottom = self.profile.bottom_deg

        if self.state == "top":
            if ang < top - 15.0:
                if self._try_transition("going_down"):
                    self.state = "going_down"
        elif self.state == "going_down":
            if ang <= bottom:
                if self._try_transition("at_bottom"):
                    self.state = "at_bottom"
            elif ang >= top + 3.0:
                if self._try_transition("top"):
                    self.state = "top"
        elif self.state == "at_bottom":
            if ang > bottom + 12.0:
                if self._try_transition("going_up"):
                    self.state = "going_up"
        elif self.state == "going_up":
            if ang >= top - 5.0:
                if self._try_transition("top"):
                    self.reps += 1
                    self.state = "top"
            elif ang <= bottom:
                if self._try_transition("at_bottom"):
                    self.state = "at_bottom"

        return self.reps, self.state, ang, label
