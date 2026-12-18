"""
Real staves with koron and sori from our own uploads, labeled by people.

sol-omr's eval/export_persian_candidates.py exports candidate pages (images + manifest.jsonl, no
personal data). This module turns them into training staves in two steps around a labeling tool:

    prelabel  Cuts each page into staves exactly the way homr reads them (the same crop the model
              is trained on), reads each staff with the current model and writes a Label Studio
              task per staff: the image, the model's tokens as an editable draft and the user's
              koron/sori notes of those bars as a hint. Annotators only correct the draft, mostly
              the lift column (_ # b N k s), which takes seconds per staff.
    import    Reads the Label Studio JSON export, checks every corrected staff against the
              vocabulary and writes it to datasets/sol, split into train/val/test by *page* so no
              page is in two splits. Staves labeled by two people report their lift agreement.

    python -m training.omr_datasets.sol_labeling prelabel <export dir> <work dir> [decoder.onnx]
    python -m training.omr_datasets.sol_labeling import <label studio export.json> <work dir>

The optional decoder drafts with a fine-tuned fp16 decoder (one that already reads koron and sori),
so annotators confirm its koron/sori instead of typing them all in.

Label Studio serves the staff images from the work dir: start it with
LOCAL_FILES_SERVING_ENABLED=true and LOCAL_FILES_DOCUMENT_ROOT=<work dir>, then create a project
with <work dir>/label_config.xml, add a Local Storage on <work dir>/staves (Label Studio serves
local files only from a registered storage; don't sync it, the tasks come from tasks.json) and
import <work dir>/tasks.json. Keep it on our own network: the
pages are real uploads.
"""

import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest import mock

import cv2

from homr.simple_logging import eprint
from homr.transformer.vocabulary import EncodedSymbol
from training.transformer.training_vocabulary import (
    check_token_lines,
    read_token_lines,
    token_lines_to_str,
)

git_root = Path(__file__).resolve().parent.parent.parent
sol_root = git_root / "datasets" / "sol"
sol_train_index = str(sol_root / "index.txt")
sol_val_index = str(sol_root / "val.txt")
sol_test_index = str(sol_root / "test.txt")

LABEL_CONFIG = """<View>
  <Header value="Fix the tokens of this staff. Lift column: _ none, # sharp, b flat, N natural,
  k koron, s sori, ## / bb double."/>
  <Image name="staff" value="$image" zoom="true" zoomControl="true"/>
  <Text name="hint" value="$hint"/>
  <TextArea name="tokens" toName="staff" editable="true" rows="14" maxSubmissions="1"
            showSubmitButton="false" required="true"/>
  <Choices name="quality" toName="staff" choice="single">
    <Choice value="ok"/>
    <Choice value="unreadable"/>
  </Choices>
</View>
"""


def _bars(symbols: list[EncodedSymbol]) -> int:
    return sum(1 for s in symbols if s.rhythm == "barline")


def hint_text(hints: list[dict[str, Any]], first_bar: int, bars: int) -> str:
    """The user's koron/sori notes in the bars of one staff (bars count from 1). The bar range
    comes from the model's barlines, so it can be off by one: it's a hint, not a label."""
    last_bar = first_bar + max(bars, 1)  # the staff may not end with a barline
    inside = [h for h in hints if first_bar - 1 <= h["measure"] <= last_bar + 1]
    if not inside:
        return "No koron/sori in the user's sheet for these bars (they may still be there)."
    notes = ", ".join(f"{h['sign']} {h['step']}{h['octave']} (bar {h['measure']})" for h in inside)
    return f"User's sheet, bars {first_bar}-{last_bar}: {notes}"


def split_of(page_id: str) -> str:
    """A fixed split per page: 10% test, 10% val, the rest train."""
    bucket = int(hashlib.sha1(page_id.encode()).hexdigest()[:8], 16) % 10  # noqa: S324
    return "test" if bucket == 0 else "val" if bucket == 1 else "train"


def _read_page(
    image_path: Path, config: Any, transformer: Any
) -> list[tuple[Any, list[EncodedSymbol], int]]:
    """(straightened staff image, model tokens, system row) of every staff on the page."""
    from homr import staff_parsing  # noqa: PLC0415 - only prelabel needs the reader
    from homr.debug import Debug  # noqa: PLC0415
    from homr.main import detect_staffs_in_image  # noqa: PLC0415
    from homr.staff_regions import StaffRegions  # noqa: PLC0415
    from homr.system_repair import repair_systems  # noqa: PLC0415

    multi_staffs, image, debug, _, _, _ = detect_staffs_in_image(str(image_path), config)
    multi_staffs = repair_systems(debug, multi_staffs)
    regions = StaffRegions(multi_staffs)
    original = staff_parsing.center_image_on_canvas
    captured: dict[str, Any] = {}

    def capture(staff_image: Any, *args: Any, **kwargs: Any) -> Any:
        # the straightened staff before homr pads it onto the canvas: training pads it itself
        captured["image"] = staff_image
        return original(staff_image, *args, **kwargs)

    result = []
    n = 0
    for row_number, row in enumerate(multi_staffs):
        for staff in row.staffs:
            n += 1
            with mock.patch.object(staff_parsing, "center_image_on_canvas", side_effect=capture):
                symbols = staff_parsing.parse_staff_image(
                    Debug(image, str(image_path), False), n, staff, image, regions, transformer
                )
            result.append((captured["image"], symbols, row_number))
    return result


def use_decoder(decoder_onnx: Path) -> None:
    """Makes homr read staves with the given fp16 decoder instead of the released one."""
    import onnxruntime as ort  # noqa: PLC0415

    from homr.transformer import staff2score  # noqa: PLC0415
    from homr.transformer.decoder_inference import ScoreDecoder  # noqa: PLC0415

    session = ort.InferenceSession(str(decoder_onnx))
    staff2score.get_decoder = lambda config: ScoreDecoder(session, True, False, config=config)


def prelabel(export_dir: Path, work_dir: Path, decoder_onnx: Path | None = None) -> None:
    from homr.main import ProcessingConfig  # noqa: PLC0415
    from homr.transformer.configs import Config  # noqa: PLC0415

    if decoder_onnx:
        use_decoder(decoder_onnx)

    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=False,
    )
    transformer = Config()
    transformer.use_gpu_inference = False
    staves_dir = work_dir / "staves"
    staves_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    dropped: Counter[str] = Counter()
    lines = (export_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    for item in (json.loads(line) for line in lines if line.strip()):
        try:
            staves = _read_page(export_dir / item["image"], config, transformer)
        except Exception as e:
            eprint("No staves on", item["id"], e)
            dropped["homr could not read the page"] += 1
            continue
        first_bar_of_row: dict[int, int] = {}
        next_bar = 1
        for number, (staff_image, symbols, row) in enumerate(staves, start=1):
            if row not in first_bar_of_row:  # staves of one system share their bars
                first_bar_of_row[row] = next_bar
                next_bar += max(_bars(symbols), 1)
            name = f"{item['id']}-{number}"
            cv2.imwrite(str(staves_dir / f"{name}.png"), staff_image)
            draft = token_lines_to_str(symbols)
            (staves_dir / f"{name}.draft.tokens").write_text(draft, encoding="utf-8")
            tasks.append(
                {
                    "data": {
                        "image": f"/data/local-files/?d=staves/{name}.png",
                        "staff": name,
                        "page": item["id"],
                        "evidence": item.get("evidence"),
                        "hint": hint_text(
                            item.get("hints", []), first_bar_of_row[row], _bars(symbols)
                        ),
                    },
                    "predictions": [
                        {
                            "model_version": "homr-draft",
                            "result": [
                                {
                                    "from_name": "tokens",
                                    "to_name": "staff",
                                    "type": "textarea",
                                    "value": {"text": [draft]},
                                }
                            ],
                        }
                    ],
                }
            )
    (work_dir / "tasks.json").write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    (work_dir / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
    eprint(f"{len(tasks)} staff tasks written to {work_dir / 'tasks.json'}", dict(dropped))


def _annotation_text(annotation: dict[str, Any]) -> tuple[str | None, bool]:
    """(corrected tokens, marked unreadable) of one Label Studio annotation."""
    text, unreadable = None, False
    for result in annotation.get("result", []):
        value = result.get("value", {})
        if result.get("from_name") == "tokens" and value.get("text"):
            text = "\n".join(value["text"])
        if result.get("from_name") == "quality" and "unreadable" in value.get("choices", []):
            unreadable = True
    return text, unreadable


def _lifts(symbols: list[EncodedSymbol]) -> list[str]:
    return [s.lift for s in symbols if s.rhythm.startswith("note")]


def import_labels(export_file: Path, work_dir: Path, out_dir: Path = sol_root) -> Counter[str]:
    staves_out = out_dir / "staves"
    staves_out.mkdir(parents=True, exist_ok=True)
    indexes: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    stats: Counter[str] = Counter()
    for task in json.loads(export_file.read_text(encoding="utf-8")):
        annotations = [
            a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")
        ]
        if not annotations:
            stats["not labeled"] += 1
            continue
        readings = []
        for annotation in sorted(annotations, key=lambda a: a.get("updated_at") or ""):
            text, unreadable = _annotation_text(annotation)
            if unreadable or text is None:
                readings.append(None)
                continue
            try:
                symbols = read_token_lines(text.splitlines())
                check_token_lines(symbols)
            except Exception as e:
                eprint("Invalid tokens in", task["data"]["staff"], e)
                stats["invalid tokens"] += 1
                readings.append(None)
                continue
            readings.append(symbols)
        if len(readings) > 1 and readings[-1] is not None and readings[-2] is not None:
            stats["double labeled"] += 1
            stats["lift agreement"] += _lifts(readings[-1]) == _lifts(readings[-2])
        symbols = readings[-1]  # the latest annotation wins
        if symbols is None:
            stats["unreadable or invalid"] += 1
            continue
        name = task["data"]["staff"]
        png = staves_out / f"{name}.png"
        tokens = staves_out / f"{name}.tokens"
        shutil.copyfile(work_dir / "staves" / f"{name}.png", png)
        tokens.write_text(token_lines_to_str(symbols), encoding="utf-8")
        split = split_of(task["data"]["page"])
        indexes[split].append(f"{png.relative_to(git_root)},{tokens.relative_to(git_root)}\n")
        stats[split] += 1
        stats["koron/sori staves"] += any(lift in ("k", "s") for lift in _lifts(symbols))
    for split, path in (("train", "index.txt"), ("val", "val.txt"), ("test", "test.txt")):
        (out_dir / path).write_text("".join(indexes[split]), encoding="utf-8")
    eprint(dict(stats))
    return stats


if __name__ == "__main__":
    valid = (sys.argv[1:2] == ["prelabel"] and len(sys.argv) in (4, 5)) or (
        sys.argv[1:2] == ["import"] and len(sys.argv) == 4  # noqa: PLR2004
    )
    if not valid:
        eprint(__doc__)
        sys.exit(1)
    if sys.argv[1] == "prelabel":
        decoder = Path(sys.argv[4]) if len(sys.argv) == 5 else None  # noqa: PLR2004
        prelabel(Path(sys.argv[2]), Path(sys.argv[3]), decoder)
    else:
        import_labels(Path(sys.argv[2]), Path(sys.argv[3]))
