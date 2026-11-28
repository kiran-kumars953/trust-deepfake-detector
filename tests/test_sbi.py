import numpy as np

from trust.sbi import self_blend


def test_self_blend_changes_inner_face_only():
    rng = np.random.default_rng(1)
    face = rng.integers(60, 200, (128, 128, 3), dtype=np.uint8)
    fake, mask = self_blend(face, np.random.default_rng(2))
    assert fake.shape == face.shape and fake.dtype == np.uint8
    assert 0.0 <= mask.min() and mask.max() <= 1.0
    assert mask[64, 64] > 0.1          # centre of the face is blended
    assert mask[0, 0] < 0.01           # corners stay original
    assert np.abs(fake.astype(int) - face.astype(int))[0:5, 0:5].max() <= 1
    assert np.abs(fake.astype(int) - face.astype(int))[54:74, 54:74].mean() > 0.5


def test_self_blend_is_reproducible_with_seed():
    face = np.full((64, 64, 3), 120, np.uint8)
    a, _ = self_blend(face, np.random.default_rng(7))
    b, _ = self_blend(face, np.random.default_rng(7))
    assert np.array_equal(a, b)
