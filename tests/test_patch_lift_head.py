import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from training.onnx.patch_lift_head import BIAS, EMB, patch_lift_head

HIDDEN = 512


def _toy_decoder(lifts: int) -> onnx.ModelProto:
    """lifts -> embedding -> lift head Gemm -> Reshape -> out_lifts, like the released decoder."""
    rng = np.random.default_rng(0)
    inits = [
        numpy_helper.from_array(rng.random((lifts, HIDDEN), dtype=np.float32), EMB),
        numpy_helper.from_array(rng.random((HIDDEN, lifts), dtype=np.float32), "onnx::MatMul_1"),
        numpy_helper.from_array(rng.random(lifts, dtype=np.float32), BIAS),
        numpy_helper.from_array(np.array([1, 1, lifts], dtype=np.int64), "shape"),
    ]
    nodes = [
        helper.make_node("Gather", [EMB, "lifts"], ["emb"]),
        helper.make_node("Gemm", ["emb", "onnx::MatMul_1", BIAS], ["logits"]),
        helper.make_node("Reshape", ["logits", "shape"], ["out_lifts"]),
    ]
    graph = helper.make_graph(
        nodes,
        "toy",
        [helper.make_tensor_value_info("lifts", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("out_lifts", TensorProto.FLOAT, [1, 1, lifts])],
        inits,
        value_info=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, lifts])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_grown_head_replaces_weights_and_output_size() -> None:
    torch.manual_seed(0)
    state = {
        "decoder.net.lift_emb.emb.weight": torch.randn(9, HIDDEN),
        "decoder.net.to_logits_lift.weight": torch.randn(9, HIDDEN),
        "decoder.net.to_logits_lift.bias": torch.randn(9),
    }
    model = patch_lift_head(_toy_decoder(7), state)
    onnx.checker.check_model(model)

    session = ort.InferenceSession(model.SerializeToString())
    token = 7  # koron
    (out,) = session.run(None, {"lifts": np.array([token], dtype=np.int64)})

    emb = state["decoder.net.lift_emb.emb.weight"][token]
    expected = state["decoder.net.to_logits_lift.weight"] @ emb + state["decoder.net.to_logits_lift.bias"]
    assert out.shape == (1, 1, 9)
    np.testing.assert_allclose(out[0, 0], expected.numpy(), rtol=1e-4, atol=1e-3)
