# ruff: noqa: S101, S314
import random
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from unittest import mock

from training.omr_datasets import convert_persian
from training.omr_datasets.convert_persian import persianize_measure, persianize_mxl
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens


def note(alter: float = 0, sign: str = "", *, step: str = "E", extra: str = "") -> str:
    alter_xml = f"<alter>{alter}</alter>" if alter else ""
    sign_xml = f"<accidental>{sign}</accidental>" if sign else ""
    return (
        f"<note>{extra}<pitch><step>{step}</step>{alter_xml}<octave>4</octave></pitch>"
        f"<duration>4</duration><voice>1</voice><type>quarter</type>{sign_xml}</note>"
    )


def measure(*notes: str) -> ET.Element:
    return ET.fromstring("<measure>" + "".join(notes) + "</measure>")


def signs(m: ET.Element) -> list[tuple[str | None, str | None]]:
    return [(n.findtext("pitch/alter"), n.findtext("accidental")) for n in m.iter("note")]


def always() -> mock._patch:  # type: ignore[type-arg]
    return mock.patch.multiple(
        convert_persian,
        REPLACE_PROBABILITY=1.0,
        OVERRIDE_KEY_PROBABILITY=1.0,
        INJECT_PROBABILITY=1.0,
        KORON_SHARE=1.0,
    )


def test_printed_flat_becomes_koron_for_the_whole_measure() -> None:
    m = measure(note(-1, "flat"), note(-1), note(-1, "flat"))
    with always():
        assert persianize_measure(m, random.Random(0)) == 3
    assert signs(m) == [("-0.5", "koron"), ("-0.5", None), ("-0.5", "koron")]


def test_printed_sharp_becomes_sori() -> None:
    m = measure(note(1, "sharp", step="F"))
    with always():
        persianize_measure(m, random.Random(0))
    assert signs(m) == [("0.5", "sori")]


def test_key_signature_flat_gets_a_printed_koron_for_the_whole_measure() -> None:
    m = measure(note(-1), note(-1))
    with always():
        assert persianize_measure(m, random.Random(0)) == 2
    assert signs(m) == [("-0.5", "koron"), ("-0.5", None)]


def test_key_signature_sharp_gets_a_printed_sori() -> None:
    m = measure(note(1, step="F"))
    with always():
        persianize_measure(m, random.Random(0))
    assert signs(m) == [("0.5", "sori")]


def test_most_key_signature_flats_stay_flat() -> None:
    rng = random.Random(0)
    changed = sum(persianize_measure(measure(note(-1)), rng) for _ in range(1000))
    assert 100 < changed < 200


def test_unaltered_note_gets_a_printed_koron_on_its_earliest_onset() -> None:
    backup = "<backup><duration>8</duration></backup>"
    # In document order the second voice comes later but starts earlier
    rest = "<note><rest/><duration>4</duration><voice>1</voice><type>quarter</type></note>"
    m = measure(rest, note(), backup, note())
    with always():
        persianize_measure(m, random.Random(0))
    assert [s for _, s in signs(m)] == [None, None, "koron"]  # the rest, E at 4, E at 0
    assert [a for a, _ in signs(m)][1:] == ["-0.5", "-0.5"]


def test_tied_pitches_and_mixed_alters_are_left_alone() -> None:
    tied = measure(note(-1, "flat", extra='<tie type="start"/>'))
    mixed = measure(note(-1, "flat"), note(0, "natural"))
    with always():
        assert persianize_measure(tied, random.Random(0)) == 0
        assert persianize_measure(mixed, random.Random(0)) == 0


def test_persianized_mxl_reads_back_as_koron_tokens(tmp_path: Path) -> None:
    score = (
        '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0"><part-list>'
        '<score-part id="P1"><part-name/></score-part></part-list><part id="P1">'
        '<measure number="1"><attributes><divisions>4</divisions>'
        "<clef><sign>G</sign><line>2</line></clef></attributes>"
        + note(-1, "flat")
        + note(-1)
        + "</measure></part></score-partwise>"
    )
    source = tmp_path / "song.mxl"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>',
        )
        archive.writestr("score.xml", score)
    destination = tmp_path / "song-fa.mxl"
    with always():
        assert persianize_mxl(source, destination) == 2
    with zipfile.ZipFile(destination) as archive:
        parts = music_xml_string_to_tokens(archive.read("score.xml").decode())
    lifts = [n.lift for m in parts[0] for n in m if n.rhythm.startswith("note_")]
    assert lifts[0] == "k"


def test_western_twins_are_the_originals_of_the_persianized_scores(tmp_path: Path) -> None:
    persianized = tmp_path / "persian"
    pdmx = tmp_path / "pdmx"
    persianized.mkdir()
    (pdmx / "1" / "2").mkdir(parents=True)
    for stem in ("QmB", "QmA"):
        (persianized / f"{stem}-fa.mxl").touch()
        (pdmx / "1" / "2" / f"{stem}.mxl").touch()
    (pdmx / "1" / "2" / "QmNotPersianized.mxl").touch()

    sources = convert_persian.western_twin_sources(persianized, pdmx)

    assert [path.name for path in sources] == ["QmA.mxl", "QmB.mxl"]
