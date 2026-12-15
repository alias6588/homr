"""Write a fine-tuned lift head (9 classes: ... + koron "k", sori "s") into a released decoder ONNX.

Only the lift embedding and the lift output head change during lift fine-tuning, so instead of
re-exporting the whole model we replace those three initializers in the released decoder graph:

- ``model.lift_emb.emb.weight``   [lifts, 512]
- the Gemm weight feeding ``model.to_logits_lift.bias`` [512, lifts] (stored transposed)
- ``model.to_logits_lift.bias``   [lifts]

A Reshape constant that hard-codes the old class count on the ``out_lifts`` path is updated too.

    python -m training.onnx.patch_lift_head decoder.onnx fine_tuned.pth decoder_persian.onnx
"""

import argparse

import numpy as np
import onnx
import torch
from onnx import numpy_helper

EMB = "model.lift_emb.emb.weight"
BIAS = "model.to_logits_lift.bias"


def _state_tensor(state: dict[str, torch.Tensor], suffix: str) -> np.ndarray:
    matches = [key for key in state if key.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one '{suffix}' in the checkpoint, found {matches}")
    return state[matches[0]].detach().float().cpu().numpy()


def _replace(model: onnx.ModelProto, name: str, array: np.ndarray) -> int:
    for index, initializer in enumerate(model.graph.initializer):
        if initializer.name == name:
            old_lifts = int(next(d for d in initializer.dims if d != 512))  # noqa: PLR2004
            dtype = onnx.helper.tensor_dtype_to_np_dtype(initializer.data_type)
            model.graph.initializer[index].CopyFrom(numpy_helper.from_array(array.astype(dtype), name))
            return old_lifts
    raise ValueError(f"initializer {name} not found")


def _lift_gemm_weight(model: onnx.ModelProto) -> str:
    gemms = [n for n in model.graph.node if n.op_type == "Gemm" and BIAS in n.input]
    if len(gemms) != 1:
        raise ValueError("could not find the lift head Gemm")
    return gemms[0].input[1]


def _fix_reshape(model: onnx.ModelProto, old: int, new: int) -> None:
    producers = {out: node for node in model.graph.node for out in node.output}
    reshape = producers.get("out_lifts")
    if reshape is None or reshape.op_type != "Reshape":
        return
    shape_name = reshape.input[1]
    for index, initializer in enumerate(model.graph.initializer):
        if initializer.name == shape_name:
            shape = numpy_helper.to_array(initializer).copy()
            shape[shape == old] = new
            model.graph.initializer[index].CopyFrom(numpy_helper.from_array(shape, shape_name))
            return
    node = producers.get(shape_name)
    if node is not None and node.op_type == "Constant":
        for attribute in node.attribute:
            if attribute.name == "value":
                shape = numpy_helper.to_array(attribute.t).copy()
                shape[shape == old] = new
                attribute.t.CopyFrom(numpy_helper.from_array(shape))


def _fix_output_dims(model: onnx.ModelProto, new: int) -> None:
    for output in model.graph.output:
        if output.name == "out_lifts":
            dims = output.type.tensor_type.shape.dim
            if dims and dims[-1].HasField("dim_value"):
                dims[-1].dim_value = new


def patch_lift_head(model: onnx.ModelProto, state: dict[str, torch.Tensor]) -> onnx.ModelProto:
    emb = _state_tensor(state, "lift_emb.emb.weight")
    weight = _state_tensor(state, "to_logits_lift.weight")
    bias = _state_tensor(state, "to_logits_lift.bias")
    lifts = emb.shape[0]
    if weight.shape[0] != lifts or bias.shape[0] != lifts:
        raise ValueError("lift embedding and head disagree on the number of classes")
    old = _replace(model, EMB, emb)
    _replace(model, _lift_gemm_weight(model), weight.T)
    _replace(model, BIAS, bias)
    if old != lifts:
        gemm_output = next(n.output[0] for n in model.graph.node if n.op_type == "Gemm" and BIAS in n.input)
        stale = [v for v in model.graph.value_info if v.name == gemm_output]
        for value_info in stale:  # shape annotation of the old class count
            model.graph.value_info.remove(value_info)
        _fix_reshape(model, old, lifts)
        _fix_output_dims(model, lifts)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("decoder_onnx")
    parser.add_argument("checkpoint", help=".pth from train_lift_head (keys may be prefixed)")
    parser.add_argument("destination")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = patch_lift_head(onnx.load(args.decoder_onnx), state)
    onnx.checker.check_model(model)
    onnx.save(model, args.destination)
    print(f"wrote {args.destination}")


if __name__ == "__main__":
    main()
