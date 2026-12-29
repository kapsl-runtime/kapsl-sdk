"""Generate the ONNX graphs in this folder that keep tensors in another file.

Run with Python 3, onnx and numpy:

    python make.py
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).parent


def tensor(name, dtype, *shape):
    return numpy_helper.from_array(np.eye(*shape, dtype=dtype), name)


def save(name, nodes, inputs, outputs, weights=()):
    """Write `name`.onnx with every tensor in `name`.onnx_data."""
    model = helper.make_model(
        helper.make_graph(nodes, name, inputs, outputs, list(weights)),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.checker.check_model(model)
    data = HERE / f"{name}.onnx_data"
    data.unlink(missing_ok=True)
    onnx.save_model(
        model,
        str(HERE / f"{name}.onnx"),
        save_as_external_data=True,
        location=data.name,
        size_threshold=0,
        convert_attribute=True,
    )


def value(name, dtype, *shape):
    return helper.make_tensor_value_info(name, dtype, shape)


def matmul():
    """y = x * eye(16) in fp32, then * eye(16) in fp16."""
    save(
        "matmul",
        [
            helper.make_node("MatMul", ["x", "fp32"], ["a"]),
            helper.make_node("Cast", ["a"], ["b"], to=TensorProto.FLOAT16),
            helper.make_node("MatMul", ["b", "fp16"], ["c"]),
            helper.make_node("Cast", ["c"], ["y"], to=TensorProto.FLOAT),
        ],
        [value("x", TensorProto.FLOAT, 1, 16)],
        [value("y", TensorProto.FLOAT, 1, 16)],
        [tensor("fp32", np.float32, 16, 16), tensor("fp16", np.float16, 16, 16)],
    )


def nested():
    """The tensors of an If: one in a branch's graph, one in a Constant."""

    def branch(name, node, weights=()):
        output = value(f"{name}_y", TensorProto.FLOAT, 4, 4)
        return helper.make_graph([node], name, [], [output], list(weights))

    then_branch = branch(
        "then",
        helper.make_node("Identity", ["w"], ["then_y"]),
        [tensor("w", np.float32, 4, 4)],
    )
    else_branch = branch(
        "else",
        helper.make_node(
            "Constant", [], ["else_y"], value=tensor("c", np.float32, 4, 4)
        ),
    )
    save(
        "nested",
        [
            helper.make_node(
                "If", ["x"], ["y"], then_branch=then_branch, else_branch=else_branch
            )
        ],
        [value("x", TensorProto.BOOL)],
        [value("y", TensorProto.FLOAT, 4, 4)],
    )


matmul()
nested()
