"""
Rebuilds the PyTorch weights of the decoder from a released fp16 decoder ONNX file.

homr releases its weights only as ONNX, but fine-tuning needs a PyTorch checkpoint. The fp16
export keeps the weights unquantized; most are named after their module, the rest can be traced:

- "model.<name>"            -> decoder.net.<name>
- MatMul ".../<module>/MatMul" -> <module>.weight, transposed (ONNX stores in x out)
- Mul    ".../<norm>/Mul"      -> <norm>.gamma, minus the unit offset of 1
- the [dim, 3*dim] MatMul of each self-attention layer is its to_q, to_k and to_v side by side
- the unnamed Gemm nodes are, in graph order, ff.0.proj and ff.2 of each feed-forward layer,
  followed by the six output heads (told apart by their size)

Only the decoder is rebuilt: the encoder export has lost its module names. Fine-tuning the lift
head keeps the encoder frozen, so its output can come from the released encoder ONNX itself.

    python -m training.onnx.onnx_to_checkpoint decoder_..._fp16.onnx decoder.pth [--check]
"""

import argparse
import re
from collections import defaultdict
from typing import Any

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from homr.transformer.configs import Config

PREFIX = "decoder.net."
_HEADS = {
    "to_logits_lift": "lift_vocab",
    "to_logits_pitch": "pitch_vocab",
    "to_logits_rhythm": "rhythm_vocab",
    "to_logits_position": "position_vocab",
    "to_logits_articulations": "articulation_vocab",
    "to_logits_slurs": "slur_vocab",
}


def _module_path(node_name: str) -> str | None:
    """'/model/attn_layers/layers.1.1/to_q/MatMul' -> 'attn_layers.layers.1.1.to_q'."""
    parts = node_name.strip("/").split("/")
    if len(parts) < 3 or parts[0] != "model":  # noqa: PLR2004
        return None
    # '/to_out/to_out.0/MatMul' names the Sequential and then its first item
    return re.sub(r"to_out\.to_out\.0", "to_out.0", ".".join(parts[1:-1]))


def onnx_decoder_state(onnx_file: str, old_lift_tokens: int = 7) -> dict[str, torch.Tensor]:
    model = onnx.load(onnx_file)
    graph = model.graph
    weights = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in graph.initializer}
    consumers: dict[str, list[Any]] = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            if name in weights:
                consumers[name].append(node)

    state: dict[str, torch.Tensor] = {}
    gemms: list[np.ndarray] = []
    self_attention: list[np.ndarray] = []
    for name, array in weights.items():
        if name.startswith("model."):
            state[PREFIX + name[len("model.") :]] = torch.from_numpy(array)
            continue
        nodes = consumers.get(name, [])
        if not nodes:
            continue
        node = nodes[0]
        if node.op_type == "Gemm":
            gemms.append(array)
            continue
        if node.op_type == "MatMul" and array.ndim == 2 and array.shape[1] == 3 * array.shape[0]:  # noqa: PLR2004
            self_attention.append(array)
            continue
        path = _module_path(node.name)
        if path is None:
            continue
        if node.op_type == "MatMul" and array.ndim == 2:  # noqa: PLR2004
            state[f"{PREFIX}{path}.weight"] = torch.from_numpy(array.T.copy())
        elif node.op_type == "Mul" and array.ndim == 1:
            # x-transformers' LayerNorm multiplies by gamma + 1 (unit_offset); the export folded
            # the 1 into the constant
            state[f"{PREFIX}{path}.gamma"] = torch.from_numpy(array - 1.0)

    # Graph order of initializers follows their first use, which is layer order
    order = {}
    for index, node in enumerate(graph.node):
        for name in node.input:
            order.setdefault(name, index)

    def by_order(arrays: list[np.ndarray]) -> list[np.ndarray]:
        ids = {id(a): n for n, a in weights.items()}
        return sorted(arrays, key=lambda a: order.get(ids[id(a)], 0))

    config = Config()
    depth = config.decoder_depth
    # x-transformers layer pattern: self attention, cross attention, feed forward
    self_layers = [3 * i for i in range(depth)]
    ff_layers = [3 * i + 2 for i in range(depth)]
    for layer, fused in zip(self_layers, by_order(self_attention), strict=True):
        q, k, v = np.split(fused, 3, axis=1)
        for part, array in (("to_q", q), ("to_k", k), ("to_v", v)):
            state[f"{PREFIX}attn_layers.layers.{layer}.1.{part}.weight"] = torch.from_numpy(
                array.T.copy()
            )
    gemms = by_order(gemms)
    for i, layer in enumerate(ff_layers):
        proj, out = gemms[2 * i], gemms[2 * i + 1]
        state[f"{PREFIX}attn_layers.layers.{layer}.1.ff.0.proj.weight"] = torch.from_numpy(proj.T.copy())
        state[f"{PREFIX}attn_layers.layers.{layer}.1.ff.2.weight"] = torch.from_numpy(out.T.copy())
    heads = gemms[2 * len(ff_layers) :]
    sizes = {
        head: (old_lift_tokens if head == "to_logits_lift" else len(getattr(config, vocab)))
        for head, vocab in _HEADS.items()
    }
    for array in heads:
        matches = [head for head, size in sizes.items() if size == array.shape[1]]
        if len(matches) != 1:
            raise ValueError(f"Can't tell which output head has {array.shape[1]} outputs")
        state[f"{PREFIX}{matches[0]}.weight"] = torch.from_numpy(array.T.copy())
    return state


def check(onnx_file: str, state: dict[str, torch.Tensor]) -> float:
    """Largest difference between the ONNX and the rebuilt decoder over a few decoding steps."""
    import onnxruntime as ort  # noqa: PLC0415

    from training.architecture.transformer.decoder import get_decoder  # noqa: PLC0415
    from training.transformer.expand_lift import expand_lift_state  # noqa: PLC0415

    config = Config()
    decoder = get_decoder(config)
    grown = expand_lift_state(state)
    missing, unexpected = decoder.load_state_dict(
        {k[len("decoder.") :]: v for k, v in grown.items()}, strict=False
    )
    missing = [k for k in missing if k != "note_mask"]
    if missing or unexpected:
        raise ValueError(f"missing {missing}, unexpected {unexpected}")
    decoder.eval()
    session = ort.InferenceSession(onnx_file, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    context = rng.standard_normal((1, 1281, config.decoder_dim)).astype(np.float16)
    steps = [(1, 0), (5, 3), (40, 7)]  # (rhythm, pitch) tokens fed one after another
    tokens: dict[str, list[int]] = {k: [] for k in ("rhythms", "pitchs", "lifts", "articulations", "slurs")}
    cache = [np.zeros((1, 8, 0, 64), dtype=np.float16) for _ in range(32)]
    worst = 0.0
    for step, (rhythm, pitch) in enumerate(steps):
        for key, value in zip(tokens, (rhythm, pitch, 1, 1, 1), strict=True):
            tokens[key].append(value)
        feeds: dict[str, Any] = {k: np.array([[v[-1]]], dtype=np.int64) for k, v in tokens.items()}
        feeds["context"] = context if step == 0 else context[:, :1]
        feeds["cache_len"] = np.array([step], dtype=np.int64)
        feeds.update({f"cache_in{i}": c for i, c in enumerate(cache)})
        outputs = session.run(None, feeds)
        cache = outputs[7:]
        with torch.no_grad():
            torch_out = decoder.net(
                **{k: torch.tensor([v]) for k, v in tokens.items()},
                context=torch.from_numpy(context.astype(np.float32)),
            )
        for index in range(6):
            reference = outputs[index][0, -1].astype(np.float32)
            rebuilt = torch_out[index][0, -1].numpy()
            if index == 2:  # noqa: PLR2004 - lift: compare the old classes only
                rebuilt = rebuilt[: reference.shape[0]]
            worst = max(worst, float(np.abs(reference - rebuilt).max()))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("onnx_file")
    parser.add_argument("destination", help="decoder state dict (.pth), old 7 lift classes")
    parser.add_argument("--check", action="store_true", help="compare with the ONNX decoder")
    args = parser.parse_args()
    state = onnx_decoder_state(args.onnx_file)
    torch.save(state, args.destination)
    print(f"{len(state)} tensors written to {args.destination}")
    if args.check:
        print("largest logit difference to ONNX:", check(args.onnx_file, state))


if __name__ == "__main__":
    main()
