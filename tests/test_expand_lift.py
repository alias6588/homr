# ruff: noqa: S101
import pytest
import torch

from homr.transformer.vocabulary import build_lift
from training.transformer.expand_lift import OLD_LIFTS, expand_lift_state

DIM = 4
PREFIX = "decoder.net."


def _old_state() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    old = len(OLD_LIFTS)
    return {
        PREFIX + "lift_emb.emb.weight": torch.randn(old, DIM),
        PREFIX + "to_logits_lift.weight": torch.randn(old, DIM),
        PREFIX + "to_logits_lift.bias": torch.randn(old),
        PREFIX + "to_logits_pitch.bias": torch.randn(3),
    }


def test_rows_grow_to_the_vocabulary_and_old_rows_are_kept() -> None:
    old = _old_state()
    grown = expand_lift_state(old)
    for key in ("lift_emb.emb.weight", "to_logits_lift.weight", "to_logits_lift.bias"):
        assert grown[PREFIX + key].shape[0] == len(build_lift())
        assert torch.equal(grown[PREFIX + key][: len(OLD_LIFTS)], old[PREFIX + key])
    assert grown[PREFIX + "to_logits_pitch.bias"] is old[PREFIX + "to_logits_pitch.bias"]


def test_grown_model_predicts_the_same_lift_before_fine_tuning() -> None:
    old = _old_state()
    grown = expand_lift_state(old)
    hidden = torch.randn(100, DIM)
    w, b = PREFIX + "to_logits_lift.weight", PREFIX + "to_logits_lift.bias"
    before = (hidden @ old[w].T + old[b]).argmax(-1)
    after = (hidden @ grown[w].T + grown[b]).argmax(-1)
    assert torch.equal(before, after)


def test_already_grown_checkpoint_is_refused() -> None:
    with pytest.raises(ValueError, match="already"):
        expand_lift_state(expand_lift_state(_old_state()))
