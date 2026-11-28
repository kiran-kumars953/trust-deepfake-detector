from trust.manifest import build


def _touch(p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_build_with_official_test_list(tmp_path):
    for name in ["a.mp4", "b.mp4"]:
        _touch(tmp_path / "real" / name)
    for name in ["c.mp4", "d.mp4", "notes.txt"]:
        _touch(tmp_path / "fake" / "sub" / name)
    tl = tmp_path / "list.txt"
    tl.write_text("1 Celeb-real/a.mp4\n0 Celeb-synthesis/c.mp4\n")
    rows = build(tmp_path, val=0.0, test_list=tl)
    assert len(rows) == 4
    split = {p.split("/")[-1]: (lab, s) for p, lab, s in rows}
    assert split["a.mp4"] == (0, "test") and split["c.mp4"] == (1, "test")
    assert split["b.mp4"] == (0, "train") and split["d.mp4"] == (1, "train")


def test_celebdf_layout_is_detected(tmp_path):
    _touch(tmp_path / "Celeb-real" / "id0_0000.mp4")
    _touch(tmp_path / "YouTube-real" / "00000.mp4")
    _touch(tmp_path / "Celeb-synthesis" / "id0_id1_0000.mp4")
    labels = sorted(lab for _, lab, _ in build(tmp_path))
    assert labels == [0, 0, 1]
