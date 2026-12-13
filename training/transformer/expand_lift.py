"""Grows the lift layers of a trained checkpoint to the current lift vocabulary.

New lifts are appended to the vocabulary (e.g. koron "k" and sori "s"), so the old rows keep
their ids and are copied over. A new row starts from the row of a similar sign: koron looks like
a flat, sori like a sharp. Its logit bias starts well below that sign, so before any
fine-tuning the grown model predicts exactly what the old one did.

    python -m training.transformer.expand_lift old.pth grown.pth
"""

import argparse

import torch

from homr.transformer.vocabulary import build_lift

OLD_LIFTS = [".", "_", "#", "##", "N", "b", "bb"]
# Which older sign each new lift is initialised from
SIMILAR_LIFT = {"k": "b", "s": "#"}
# How much lower the new logits start than the logit of their similar sign
BIAS_MARGIN = 8.0

_EMBEDDING = "lift_emb.emb.weight"
_LOGITS_WEIGHT = "to_logits_lift.weight"
_LOGITS_BIAS = "to_logits_lift.bias"


def expand_lift_state(
    state: dict[str, torch.Tensor], old_lifts: list[str] = OLD_LIFTS
) -> dict[str, torch.Tensor]:
    """Returns a copy of the state dict with the lift rows grown to the current vocabulary."""
    lifts = build_lift()
    if list(lifts)[: len(old_lifts)] != old_lifts:
        raise ValueError("New lifts must be appended after the old ones")
    new_lifts = list(lifts)[len(old_lifts) :]
    old_id = {lift: index for index, lift in enumerate(old_lifts)}
    result = dict(state)
    grown = 0
    for key, tensor in state.items():
        if not key.endswith((_EMBEDDING, _LOGITS_WEIGHT, _LOGITS_BIAS)):
            continue
        if tensor.shape[0] == len(lifts):
            raise ValueError(f"{key} already has {len(lifts)} lift rows")
        if tensor.shape[0] != len(old_lifts):
            raise ValueError(f"{key} has {tensor.shape[0]} rows, expected {len(old_lifts)}")
        rows = [tensor[old_id[SIMILAR_LIFT[lift]]].clone() for lift in new_lifts]
        if key.endswith(_LOGITS_BIAS):
            rows = [row - BIAS_MARGIN for row in rows]
        result[key] = torch.cat([tensor, torch.stack(rows)])
        grown += 1
    if grown != 3:  # noqa: PLR2004
        raise ValueError(f"Expected 3 lift tensors (embedding, logit weight, bias), found {grown}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", help="Checkpoint (.pth) trained with the old lift vocabulary")
    parser.add_argument("destination", help="Where to write the grown checkpoint (.pth)")
    args = parser.parse_args()
    state = torch.load(args.source, map_location="cpu", weights_only=True)
    torch.save(expand_lift_state(state), args.destination)


if __name__ == "__main__":
    main()
