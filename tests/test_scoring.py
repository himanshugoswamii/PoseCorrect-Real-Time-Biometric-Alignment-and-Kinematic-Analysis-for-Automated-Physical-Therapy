"""Unit tests for pose scoring, visibility-weighted logic, and reference handling."""

import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pose_estimation as pe
from pose_utils import PoseReference, normalize_landmarks, cosine_similarity, VECTOR_DIM


class _FakeLandmark:
    """Minimal landmark stub with x, y, z, visibility."""

    def __init__(self, x=0.0, y=0.0, z=0.0, visibility=1.0):
        self.x = x
        self.y = y
        self.z = z
        self.visibility = visibility


def _make_world_lms(visibility=1.0):
    """Create 33 fake landmarks with distinct positions and given visibility.

    Shoulder and hip landmarks are placed to give a realistic torso length
    so that normalize_landmarks doesn't degenerate (torso_len > 0).
    """
    lms = []
    for i in range(33):
        # Spread landmarks vertically with slight offsets
        x = (i % 5) * 0.05
        y = i * 0.02
        z = (i % 3) * 0.01
        lms.append(_FakeLandmark(x=x, y=y, z=z, visibility=visibility))
    # Ensure shoulder/hip pairs have realistic separation
    lms[11] = _FakeLandmark(x=-0.1, y=0.2, z=0.0, visibility=visibility)   # L shoulder
    lms[12] = _FakeLandmark(x=0.1,  y=0.2, z=0.0, visibility=visibility)   # R shoulder
    lms[23] = _FakeLandmark(x=-0.1, y=0.5, z=0.0, visibility=visibility)   # L hip
    lms[24] = _FakeLandmark(x=0.1,  y=0.5, z=0.0, visibility=visibility)   # R hip
    return lms


class TestCosine:
    def test_identical_vectors(self):
        v = np.random.default_rng(42).random(99)
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        a = np.zeros(99)
        b = np.zeros(99)
        a[0] = 1.0
        b[1] = 1.0
        assert abs(cosine_similarity(a, b)) < 1e-6

    def test_zero_vector(self):
        assert cosine_similarity(np.zeros(99), np.ones(99)) == 0.0


class TestPoseReference:
    def test_record_and_similarity(self):
        ref = PoseReference()
        lms = _make_world_lms()
        ref.record("test", lms)
        assert ref.has_reference("test")
        sim = ref.similarity("test", lms)
        assert sim > 0.99  # self-similarity ~ 1.0

    def test_no_reference(self):
        ref = PoseReference()
        assert ref.similarity("missing", _make_world_lms()) == 0.0

    def test_corrupted_reference_returns_zero(self):
        ref = PoseReference()
        ref._refs["bad"] = [1.0, 2.0]  # wrong length
        sim = ref.similarity("bad", _make_world_lms())
        assert sim == 0.0


class TestConfidenceWeightedScore:
    def test_fully_visible_perfect_pose(self):
        """All joints at target → score near 100."""
        # Create landmarks where all joints are visible
        lms = _make_world_lms(visibility=1.0)
        # Manually set angles to perfect values
        angles = {}
        for label, spec in pe.TARGET_POSES["Warrior II"].items():
            angles[label] = float(spec["target"])
        score = pe.confidence_weighted_form_score(angles, lms, "Warrior II")
        assert score > 90.0

    def test_fully_occluded_returns_low(self):
        """All joints occluded → score should be near 0, not misleadingly high."""
        lms = _make_world_lms(visibility=0.0)
        angles = {}
        for label in pe.TARGET_POSES["Warrior II"]:
            angles[label] = 0.0
        score = pe.confidence_weighted_form_score(angles, lms, "Warrior II")
        assert score < 10.0

    def test_no_pose_returns_zero(self):
        assert pe.confidence_weighted_form_score({}, _make_world_lms(), None) == 0.0


class TestEvaluatePoseReturnsTuple4:
    def test_returns_four_values(self):
        ref = PoseReference()
        lms = _make_world_lms()
        result = pe.evaluate_pose({}, lms, None, ref)
        assert len(result) == 4
        joint_grade, match_score, status_msg, cw_score = result
        assert isinstance(joint_grade, dict)
        assert isinstance(match_score, float)
        assert isinstance(status_msg, str)
        assert isinstance(cw_score, float)


class TestNormalizeLandmarks:
    def test_partial_detection_raises(self):
        """Fewer than 33 landmarks should raise ValueError."""
        short_lms = [_FakeLandmark() for _ in range(20)]
        try:
            normalize_landmarks(short_lms)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass

    def test_full_detection_works(self):
        lms = _make_world_lms()
        vec = normalize_landmarks(lms)
        assert vec.shape == (VECTOR_DIM,)
