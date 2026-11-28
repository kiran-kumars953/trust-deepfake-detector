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


def test_dfdc_metadata_layout(tmp_path):
    import json
    for name in ["a.mp4", "b.mp4", "c.mp4"]:
        _touch(tmp_path / name)
    (tmp_path / "metadata.json").write_text(json.dumps({
        "a.mp4": {"label": "FAKE", "original": "b.mp4"},
        "b.mp4": {"label": "REAL"},
        "c.mp4": {"label": "FAKE"},
        "missing.mp4": {"label": "REAL"},
    }))
    labels = {p.split("/")[-1]: lab for p, lab, _ in build(tmp_path)}
    assert labels == {"a.mp4": 1, "b.mp4": 0, "c.mp4": 1}


def test_dfdc_fakes_stay_with_their_original(tmp_path):
    import json
    meta = {}
    for i in range(30):
        _touch(tmp_path / f"r{i}.mp4")
        meta[f"r{i}.mp4"] = {"label": "REAL"}
        for j in range(3):
            _touch(tmp_path / f"f{i}_{j}.mp4")
            meta[f"f{i}_{j}.mp4"] = {"label": "FAKE", "original": f"r{i}.mp4"}
    (tmp_path / "metadata.json").write_text(json.dumps(meta))
    split = {p.split("/")[-1]: s for p, _, s in build(tmp_path, val=0.2, test=0.3)}
    assert len(set(split.values())) == 3
    for i in range(30):
        assert {split[f"f{i}_{j}.mp4"] for j in range(3)} == {split[f"r{i}.mp4"]}
