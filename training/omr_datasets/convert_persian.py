"""
Synthetic training staves with the Persian koron (quarter tone flat) and sori (quarter tone sharp).

No large engraved corpus of Persian music exists, so PDMX scores are "persianized": inside a
measure some printed flats become koron and sharps become sori, some notes altered by the key
signature get a printed koron or sori that overrides it, and a few unaltered notes get a koron or
sori of their own. The changed scores are then rendered and cut into staves exactly like
convert_pdmx.py does (MuseScore with rotating SMuFL fonts, Verovio for a second look), so koron and
sori are seen in the same page layouts as every other sign.

The PDMX scores used here are the ones after those convert_pdmx.py takes, so no piece is in both
datasets.

    python -m training.omr_datasets.convert_persian
    python -m training.omr_datasets.convert_persian --western   # same scores, left unchanged
"""

import io
import multiprocessing
import os
import random
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from homr.simple_logging import eprint
from training.omr_datasets.convert_lieder import (
    convert_xml_and_svg_file,
    create_musicxml_and_svg_files_from_mxl,
    download_musescore,
    write_index,
)
from training.omr_datasets.convert_pdmx import (
    _TARGET_FILES as PDMX_FILES,
)
from training.omr_datasets.convert_pdmx import (
    _load_filtered_paths,
    download_pdmx,
    pdmx_mxl_root,
)

script_location = os.path.dirname(os.path.realpath(__file__))
git_root = Path(script_location).parent.parent.absolute()
persian_root = os.path.join(git_root, "datasets", "persian")
persian_train_index = os.path.join(persian_root, "index.txt")
persian_mxl = os.path.join(persian_root, "mxl")
rendered_scores = os.path.join(persian_root, "rendered_scores")
flat_persian = os.path.join(persian_root, "flat")
# The same scores left Western: koron/sori must not be learned at the cost of plain sharps and flats
western_root = os.path.join(git_root, "datasets", "persian-western")
western_train_index = os.path.join(western_root, "index.txt")
western_rendered_scores = os.path.join(western_root, "rendered_scores")
flat_western = os.path.join(western_root, "flat")

_TARGET_FILES = 4000  # ~20K staves

# Share of eligible printed flats/sharps that become koron/sori
REPLACE_PROBABILITY = 0.5
# Share of eligible notes altered only by the key signature that get a printed koron/sori. Common
# in Persian scores (E koron under a Bb-Eb signature); without it the model trusts the signature
OVERRIDE_KEY_PROBABILITY = 0.15
# Share of eligible unaltered notes that get a koron or sori of their own
INJECT_PROBABILITY = 0.08
# Koron is far more common than sori in Persian music (dastgah Shur, Segah, Homayun, ...)
KORON_SHARE = 0.75

_KORON, _SORI = "koron", "sori"


@dataclass
class _Occurrence:
    note: ET.Element
    onset: int


def _int(element: ET.Element | None, default: int = 0) -> int:
    if element is None or element.text is None:
        return default
    try:
        return int(float(element.text))
    except ValueError:
        return default


def _alter(note: ET.Element) -> float:
    alter = note.find("pitch/alter")
    if alter is None or alter.text is None:
        return 0
    return float(alter.text)


def _pitch_groups(measure: ET.Element) -> dict[tuple[str, str, str], list[_Occurrence]]:
    """The pitched notes of a measure by (staff, step, octave), each with its onset."""
    groups: dict[tuple[str, str, str], list[_Occurrence]] = defaultdict(list)
    cursor = 0
    last_onset = 0
    for element in measure:
        if element.tag == "backup":
            cursor -= _int(element.find("duration"))
        elif element.tag == "forward":
            cursor += _int(element.find("duration"))
        elif element.tag == "note":
            is_chord = element.find("chord") is not None
            onset = last_onset if is_chord else cursor
            if element.find("grace") is None and not is_chord:
                cursor += _int(element.find("duration"))
            last_onset = onset
            pitch = element.find("pitch")
            if pitch is None:
                continue
            key = (
                element.findtext("staff", "1"),
                pitch.findtext("step", ""),
                pitch.findtext("octave", ""),
            )
            groups[key].append(_Occurrence(element, onset))
    return groups


def _set_alter(note: ET.Element, alter: float) -> None:
    pitch = note.find("pitch")
    assert pitch is not None  # noqa: S101 - only pitched notes are grouped
    element = pitch.find("alter")
    if element is None:
        element = ET.Element("alter")
        # <alter> goes between <step> and <octave>
        pitch.insert(1, element)
    element.text = str(alter)


def _set_accidental(note: ET.Element, sign: str) -> None:
    accidental = note.find("accidental")
    if accidental is None:
        accidental = ET.Element("accidental")
        # <accidental> follows <type> and <dot>, before <time-modification>, <stem>, ...
        children = list(note)
        position = len(children)
        for index, child in enumerate(children):
            if child.tag in ("type", "dot"):
                position = index + 1
        note.insert(position, accidental)
    accidental.text = sign
    accidental.attrib.clear()


def persianize_measure(measure: ET.Element, rng: random.Random) -> int:
    """Changes some signs of one measure to koron/sori. Returns how many notes changed.

    A sign holds until the barline, so a pitch is only changed as a whole within the measure: all
    its notes get the new alter and the earliest one carries the printed sign. Pitches with ties
    (which would carry the alter into the next measure) or with mixed alters are left alone.
    """
    changed = 0
    for occurrences in _pitch_groups(measure).values():
        notes = [o.note for o in occurrences]
        if any(n.find("tie") is not None or n.find("notations/tied") is not None for n in notes):
            continue
        alters = {_alter(n) for n in notes}
        if len(alters) != 1:
            continue
        alter = alters.pop()
        first = min(occurrences, key=lambda o: o.onset).note
        printed = first.findtext("accidental")
        if alter == -1 and printed == "flat" and rng.random() < REPLACE_PROBABILITY:
            new_alter, sign = -0.5, _KORON
        elif alter == 1 and printed == "sharp" and rng.random() < REPLACE_PROBABILITY:
            new_alter, sign = 0.5, _SORI
        elif alter in (-1, 1) and printed is None and rng.random() < OVERRIDE_KEY_PROBABILITY:
            new_alter, sign = (-0.5, _KORON) if alter == -1 else (0.5, _SORI)
        elif alter == 0 and printed in (None, "natural") and rng.random() < INJECT_PROBABILITY:
            new_alter, sign = (-0.5, _KORON) if rng.random() < KORON_SHARE else (0.5, _SORI)
        else:
            continue
        for note in notes:
            _set_alter(note, new_alter)
            # Courtesy signs on the later notes become the new sign too
            if note is first or note.find("accidental") is not None:
                _set_accidental(note, sign)
        changed += len(notes)
    return changed


def persianize(root: ET.Element, rng: random.Random) -> int:
    """Persianizes every measure of a score-partwise document. Returns how many notes changed."""
    return sum(persianize_measure(measure, rng) for measure in root.iter("measure"))


def _rootfile(archive: zipfile.ZipFile) -> str:
    if "META-INF/container.xml" in archive.namelist():
        container = ET.fromstring(archive.read("META-INF/container.xml"))  # noqa: S314
        for element in container.iter():
            if element.tag.endswith("rootfile") and element.get("full-path"):
                return str(element.get("full-path"))
    for name in archive.namelist():
        if name.endswith((".xml", ".musicxml")) and not name.startswith("META-INF"):
            return name
    raise ValueError("No MusicXML in archive")


def persianize_mxl(source: Path, destination: Path) -> int:
    """Writes a persianized copy of a compressed MusicXML file. Returns how many notes changed,
    0 (and no file) if nothing could be changed."""
    with zipfile.ZipFile(source) as archive:
        rootfile = _rootfile(archive)
        root = ET.fromstring(archive.read(rootfile))  # noqa: S314
        if root.tag != "score-partwise":
            return 0
        changed = persianize(root, random.Random(source.stem))
        if changed == 0:
            return 0
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as out:
            for item in archive.infolist():
                if item.filename == rootfile:
                    out.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                else:
                    out.writestr(item, archive.read(item.filename))
    destination.write_bytes(buffer.getvalue())
    return changed


def _convert_token_and_image(path: Path) -> list[str]:
    return convert_xml_and_svg_file(path, False, flat_persian)


def _convert_file_only_token(path: Path) -> list[str]:
    return convert_xml_and_svg_file(path, True, flat_persian)


def convert_persian(only_recreate_token_files: bool = False) -> None:
    download_pdmx()
    download_musescore()
    for folder in (persian_root, persian_mxl, rendered_scores, flat_persian):
        os.makedirs(folder, exist_ok=True)

    sources = _load_filtered_paths(PDMX_FILES + _TARGET_FILES)[PDMX_FILES:]
    eprint(f"Persianizing {len(sources)} PDMX scores")
    persian_paths: list[Path] = []
    changed_notes = 0
    for source in sources:
        destination = Path(persian_mxl) / f"{source.stem}-fa.mxl"
        try:
            changed = persianize_mxl(source, destination)
        except (zipfile.BadZipFile, ET.ParseError, ValueError) as e:
            eprint("Skipping", source, e)
            continue
        if changed:
            persian_paths.append(destination)
            changed_notes += changed
    eprint(f"{len(persian_paths)} scores with {changed_notes} koron/sori notes")

    create_musicxml_and_svg_files_from_mxl(persian_paths, rendered_scores)
    music_xml_files = list(Path(rendered_scores).rglob("*.musicxml"))
    write_index(
        persian_train_index,
        music_xml_files,
        _convert_file_only_token if only_recreate_token_files else _convert_token_and_image,
    )
    eprint("Done indexing")


def western_twin_sources(persianized: Path, pdmx_mxl: Path) -> list[Path]:
    """The PDMX originals of the persianized scores, in a fixed order."""
    stems = {path.name.removesuffix("-fa.mxl") for path in persianized.glob("*-fa.mxl")}
    return sorted(path for path in pdmx_mxl.rglob("*.mxl") if path.stem in stems)


def _convert_western_token_and_image(path: Path) -> list[str]:
    return convert_xml_and_svg_file(path, False, flat_western)


def _convert_western_file_only_token(path: Path) -> list[str]:
    return convert_xml_and_svg_file(path, True, flat_western)


def convert_persian_western(only_recreate_token_files: bool = False) -> None:
    """Renders the Western originals of the Persian set; needs their .mxl files, not PDMX.csv."""
    download_musescore()
    for folder in (western_root, western_rendered_scores, flat_western):
        os.makedirs(folder, exist_ok=True)
    sources = western_twin_sources(Path(persian_mxl), Path(pdmx_mxl_root))
    eprint(f"Rendering {len(sources)} Western twins of the Persian scores")
    create_musicxml_and_svg_files_from_mxl(sources, western_rendered_scores)
    music_xml_files = list(Path(western_rendered_scores).rglob("*.musicxml"))
    write_index(
        western_train_index,
        music_xml_files,
        _convert_western_file_only_token
        if only_recreate_token_files
        else _convert_western_token_and_image,
    )
    eprint("Done indexing")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    if "--western" in sys.argv:
        convert_persian_western("--only-tokens" in sys.argv)
    else:
        convert_persian("--only-tokens" in sys.argv)
