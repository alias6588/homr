# ruff: noqa: S101, S314
"""Persian koron (quarter tone flat) and sori (quarter tone sharp)."""

import xml.etree.ElementTree as ET

from homr.music_xml import mapping
from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.transformer.vocabulary import EncodedSymbol, Vocabulary
from tests.test_accidentals import accidentals, note
from training.omr_datasets.music_xml_parser import music_xml_string_to_tokens


def test_new_lifts_keep_the_ids_of_the_older_ones() -> None:
    lift = Vocabulary().lift
    older = [".", "_", "#", "##", "N", "b", "bb"]
    assert [lift[token] for token in older] == list(range(len(older)))
    assert lift["k"] == len(older)
    assert lift["s"] == len(older) + 1


def test_alter_to_lift() -> None:
    assert mapping.alter_to_lift(-0.5) == "k"
    assert mapping.alter_to_lift(0.5) == "s"
    assert mapping.alter_to_lift(-1) == "b"
    assert mapping.alter_to_lift(1.5) == "_"


def test_koron_and_sori_hold_until_the_barline() -> None:
    assert accidentals(note(-0.5, step="E") + note(-0.5, step="E"), note(-0.5, step="E")) == [
        "koron",
        None,
        "koron",
    ]
    assert accidentals(note(0.5) + note(1) + note(0.5)) == ["sori", "sharp", "sori"]


def test_koron_is_not_truncated_to_a_natural() -> None:
    key = "<attributes><key><fifths>-2</fifths></key></attributes>"
    assert accidentals(key + note(-0.5, step="E") + note(-1, step="E")) == ["koron", "flat"]


def test_exported_koron_and_sori_survive_reimport() -> None:
    symbols = [
        EncodedSymbol("clef_G2"),
        EncodedSymbol("note_4", "E4", "k"),
        EncodedSymbol("note_4", "F4", "s"),
    ]
    xml = generate_xml(XmlGeneratorArguments(), [symbols], "")
    notes = xml.findall("part/measure/note")
    assert [n.findtext("pitch/alter") for n in notes] == ["-0.5", "0.5"]
    assert [n.findtext("accidental") for n in notes] == ["koron", "sori"]
    parts = music_xml_string_to_tokens(ET.tostring(xml, encoding="unicode"))
    assert [n.lift for m in parts[0] for n in m if n.rhythm.startswith("note_")] == ["k", "s"]


def test_quarter_flat_spelling_reads_as_koron() -> None:
    xml = (
        '<score-partwise version="4.0"><part-list><score-part id="P1"><part-name/>'
        '</score-part></part-list><part id="P1"><measure number="1"><attributes>'
        "<divisions>4</divisions><clef><sign>G</sign><line>2</line></clef></attributes>"
        + note(-0.5, step="E").replace("</type>", "</type><accidental>quarter-flat</accidental>")
        + "</measure></part></score-partwise>"
    )
    parts = music_xml_string_to_tokens(xml)
    assert [n.lift for m in parts[0] for n in m if n.rhythm.startswith("note_")] == ["k"]
