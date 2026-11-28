import numpy as np

from trust.faces import Box, FaceCropper, square_crop_box
from trust.video import read_frames, sample_indices


def test_square_box_is_clamped_inside_frame():
    for box in [Box(0, 0, 50, 50), Box(600, 440, 40, 40), Box(300, 200, 80, 120)]:
        sq = square_crop_box(box, 640, 480, margin=0.4)
        assert sq.w == sq.h
        assert 0 <= sq.x and sq.x + sq.w <= 640
        assert 0 <= sq.y and sq.y + sq.h <= 480


def test_crop_near_border_never_empty():
    frame = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    face = FaceCropper(size=64).crop(frame, Box(150, 110, 10, 10))
    assert face is not None and face.shape == (64, 64, 3)


def test_sample_indices_cover_whole_video():
    idx = sample_indices(100, 5)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 5
    assert sample_indices(3, 10) == [0, 1, 2]
    assert sample_indices(0, 5) == []


def test_read_frames_spreads_samples(synthetic_video):
    frames = read_frames(synthetic_video, 4)
    assert len(frames) == 4
    brightness = [f[0, 0].mean() for f in frames]
    assert brightness == sorted(brightness) and brightness[-1] > brightness[0] + 100


def test_detection_on_downscaled_frame_maps_box_back():
    cropper = FaceCropper(size=64, detect_width=640)

    class FakeCascade:
        def detectMultiScale(self, gray, **kw):
            assert gray.shape[1] == 640          # 1920-wide frame was downscaled 3x
            return [(100, 50, 60, 60)]

    cropper._detector = FakeCascade()
    box = cropper.detect(np.zeros((1080, 1920, 3), np.uint8))
    assert box == Box(300, 150, 180, 180)
