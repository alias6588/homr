# ruff: noqa: S101
import json
from pathlib import Path

from training.omr_datasets.sol_labeling import hint_text, import_labels, split_of

STAFF = "clef_G2 _ _ _ _ upper\nnote_4 E4 k _ _ upper\nbarline . . . . ."


def _task(name: str, page: str, *texts: str, unreadable: bool = False) -> dict:
    annotations = []
    for i, text in enumerate(texts):
        result = [{"from_name": "tokens", "type": "textarea", "value": {"text": [text]}}]
        if unreadable:
            result.append({"from_name": "quality", "value": {"choices": ["unreadable"]}})
        annotations.append({"result": result, "updated_at": f"2026-12-1{i}"})
    return {"data": {"staff": name, "page": page}, "annotations": annotations}


def test_hint_lists_the_users_koron_in_the_bars_of_the_staff() -> None:
    hints = [{"measure": 6, "step": "E", "octave": 4, "sign": "koron"},
             {"measure": 30, "step": "A", "octave": 4, "sign": "koron"}]
    assert hint_text(hints, 5, 4) == "User's sheet, bars 5-9: koron E4 (bar 6)"
    assert hint_text([], 1, 4).startswith("No koron/sori")


def test_split_is_fixed_per_page() -> None:
    assert split_of("page-a") == split_of("page-a")
    assert {split_of(f"p{i}") for i in range(200)} == {"train", "val", "test"}


def test_import_writes_valid_staves_and_skips_unreadable_ones(tmp_path: Path) -> None:
    work = tmp_path / "work"
    (work / "staves").mkdir(parents=True)
    for name in ("a-1", "a-2", "b-1"):
        (work / "staves" / f"{name}.png").write_bytes(b"png")
    export = tmp_path / "export.json"
    export.write_text(json.dumps([
        _task("a-1", "a", STAFF, STAFF),
        _task("a-2", "a", STAFF, unreadable=True),
        _task("b-1", "b"),
    ]))
    out = Path(__file__).resolve().parent.parent / "datasets" / "sol-test-tmp"
    try:
        stats = import_labels(export, work, out)
        assert stats["double labeled"] == 1
        assert stats["lift agreement"] == 1
        assert stats["unreadable or invalid"] == 1
        assert stats["not labeled"] == 1
        assert stats["koron/sori staves"] == 1
        assert "note_4 E4 k" in (out / "staves" / "a-1.tokens").read_text()
        lines = "".join((out / f).read_text() for f in ("index.txt", "val.txt", "test.txt"))
        assert lines.count("a-1.png") == 1
    finally:
        import shutil

        shutil.rmtree(out, ignore_errors=True)
