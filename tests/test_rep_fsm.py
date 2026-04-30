"""Unit tests for the RepetitionCounter FSM with debounce."""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rep_state_machine import RepetitionCounter, SQUAT_PROFILE, PUSHUP_PROFILE


def _vis_always_good(key: str) -> float:
    """Visibility function that always returns high visibility."""
    return 1.0


def _vis_occluded(key: str) -> float:
    """Visibility function that always returns low visibility."""
    return 0.1


def _run_squat_cycle(counter: RepetitionCounter, hold: int = 3) -> int:
    """Simulate one complete squat: standing → bottom → standing."""
    angles = {"L Knee": 160.0, "R Knee": 160.0}
    # Start at top
    for _ in range(hold + 1):
        counter.update(angles, _vis_always_good)

    # Go down gradually
    for deg in [130.0, 110.0, 95.0, 90.0]:
        angles = {"L Knee": deg, "R Knee": deg}
        for _ in range(hold + 1):
            counter.update(angles, _vis_always_good)

    # Come back up
    for deg in [115.0, 130.0, 145.0, 150.0]:
        angles = {"L Knee": deg, "R Knee": deg}
        for _ in range(hold + 1):
            counter.update(angles, _vis_always_good)

    return counter.reps


class TestSquatCounting:
    def test_single_rep(self):
        c = RepetitionCounter(SQUAT_PROFILE, hold_frames=2)
        reps = _run_squat_cycle(c, hold=2)
        assert reps == 1

    def test_two_reps(self):
        c = RepetitionCounter(SQUAT_PROFILE, hold_frames=2)
        _run_squat_cycle(c, hold=2)
        _run_squat_cycle(c, hold=2)
        assert c.reps == 2

    def test_partial_squat_no_rep(self):
        """Not reaching bottom_deg should not count a rep."""
        c = RepetitionCounter(SQUAT_PROFILE, hold_frames=2)
        # Go part way down but not to 100°
        for deg in [160.0, 130.0, 115.0, 130.0, 160.0]:
            angles = {"L Knee": deg, "R Knee": deg}
            for _ in range(4):
                c.update(angles, _vis_always_good)
        assert c.reps == 0

    def test_no_rep_when_occluded(self):
        """Occluded joints should not trigger state transitions."""
        c = RepetitionCounter(SQUAT_PROFILE, hold_frames=2)
        for deg in [160.0, 90.0, 160.0]:
            angles = {"L Knee": deg, "R Knee": deg}
            for _ in range(5):
                c.update(angles, _vis_occluded)
        assert c.reps == 0

    def test_reset(self):
        c = RepetitionCounter(SQUAT_PROFILE, hold_frames=2)
        _run_squat_cycle(c, hold=2)
        assert c.reps == 1
        c.reset()
        assert c.reps == 0
        assert c.state == "top"


class TestDebounce:
    def test_jitter_does_not_overcount(self):
        """Rapidly oscillating around the bottom threshold shouldn't add reps."""
        c = RepetitionCounter(SQUAT_PROFILE, hold_frames=3)
        # Get to going_down first
        for _ in range(5):
            c.update({"L Knee": 130.0, "R Knee": 130.0}, _vis_always_good)

        # Oscillate around bottom_deg=100
        for i in range(20):
            deg = 98.0 if i % 2 == 0 else 103.0
            c.update({"L Knee": deg, "R Knee": deg}, _vis_always_good)

        # Should not have completed multiple reps from jitter
        assert c.reps <= 1


class TestPushupProfile:
    def test_pushup_rep(self):
        c = RepetitionCounter(PUSHUP_PROFILE, hold_frames=2)
        # At top
        for _ in range(4):
            c.update({"L Elbow": 165.0, "R Elbow": 165.0}, _vis_always_good)
        # Go down
        for deg in [140.0, 120.0, 90.0]:
            for _ in range(4):
                c.update({"L Elbow": deg, "R Elbow": deg}, _vis_always_good)
        # Come back up
        for deg in [120.0, 140.0, 158.0]:
            for _ in range(4):
                c.update({"L Elbow": deg, "R Elbow": deg}, _vis_always_good)
        assert c.reps == 1
