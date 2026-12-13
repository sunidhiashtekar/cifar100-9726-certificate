"""Prove stable ReLU phases throughout the released decimal input box with integer intervals."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import isqrt

import numpy as np
import onnx
from onnx import helper, numpy_helper

from check_point import BITS, UNIT, ceil_div, dyadics, exact_grid
from replay import DATA, OUT, read_box


@dataclass
class Box:
    low: np.ndarray
    high: np.ndarray


def dense(box, weights):
    w, bits = dyadics(weights)
    width = box.high - box.low
    base = box.low @ w.T
    zero = np.array(0, dtype=object)
    low = base + width @ np.minimum(w, zero).T
    high = base + width @ np.maximum(w, zero).T
    return Box(low >> bits, -((-high) >> bits))


def windows(a, kernel, strides, pads):
    top, left, bottom, right = pads
    channels, height, width = a.shape
    kh, kw = kernel
    py = np.empty((channels, height + top + bottom, width + left + right), dtype=object)
    py.fill(0)
    py[:, top : top + height, left : left + width] = a
    view = np.lib.stride_tricks.sliding_window_view(py, (kh, kw), axis=(1, 2))[
        :, :: strides[0], :: strides[1]
    ]
    h, w = view.shape[1:3]
    return view.transpose(1, 2, 0, 3, 4).reshape(h * w, -1), h, w


def conv(box, weights, attr):
    assert attr.get("group", 1) == 1 and attr.get("dilations", [1, 1]) == [1, 1]
    assert (
        attr.get("auto_pad", b"NOTSET") == b"NOTSET"
        and tuple(attr["kernel_shape"]) == weights.shape[2:]
    )
    opts = (weights.shape[2:], attr["strides"], attr["pads"])
    left, h, w = windows(box.low, *opts)
    right, _, _ = windows(box.high, *opts)
    out = dense(Box(left, right), weights.reshape(weights.shape[0], -1))
    return Box(out.low.T.reshape(-1, h, w), out.high.T.reshape(-1, h, w))


def bn(box, gamma, beta, mean, var, eps):
    m = exact_grid(mean)[:, None, None]
    offset = exact_grid(beta)
    a, b = box.low - m, box.high - m
    low = np.empty_like(a)
    high = np.empty_like(b)
    for i in range(len(gamma)):
        v = Fraction(float(var[i])) + Fraction(eps)
        assert v > 0
        r = isqrt(UNIT**2 * v.denominator // v.numerator)
        g = Fraction(float(gamma[i]))
        lo, hi = sorted((g * r, g * (r + 1)))
        sl = lo.numerator // lo.denominator
        su = ceil_div(hi.numerator, hi.denominator)
        products = (a[i] * sl, a[i] * su, b[i] * sl, b[i] * su)
        low[i] = (np.minimum.reduce(products) >> BITS) + offset[i]
        high[i] = -((-np.maximum.reduce(products)) >> BITS) + offset[i]
    return Box(low, high)


def run(case, return_values=False):
    left, right, label = read_box(case)
    lower = [(x.numerator * UNIT) // x.denominator for x in map(Fraction, left)]
    upper = [ceil_div(x.numerator * UNIT, x.denominator) for x in map(Fraction, right)]
    graph_bytes = (DATA / "medium.onnx").read_bytes()
    model_hash = sha256(graph_bytes).hexdigest()
    assert (
        model_hash == "aba117ad0ad4abdd630c220beca70cd58825e72e7bada5dffdda10bb725cece4"
    )
    model = onnx.load_model_from_string(graph_bytes)
    constants = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    values = {
        model.graph.input[0].name: Box(
            *(np.array(v, dtype=object).reshape(3, 32, 32) for v in (lower, upper))
        )
    }
    summary = []
    for n in model.graph.node:
        op = n.op_type
        args = n.input
        x = values[args[0]]
        attrs = {v.name: helper.get_attribute_value(v) for v in n.attribute}
        assert len(n.output) == 1
        if op == "Conv":
            assert len(args) == 2
            y = conv(x, constants[args[1]], attrs)
        elif op == "BatchNormalization":
            assert len(args) == 5 and attrs.get("training_mode", 0) == 0
            y = bn(x, *(constants[k] for k in args[1:]), attrs["epsilon"])
        elif op == "Relu":
            frozen_off = x.high <= 0
            frozen_on = (x.low >= 0) & ~frozen_off
            uncertain = ~(frozen_on | frozen_off)
            mask = np.where(frozen_on, 1, np.where(frozen_off, -1, 0)).astype(np.int8)
            summary.append(
                {
                    "onnx_output": n.output[0],
                    "total": mask.size,
                    "always_zero": int(frozen_off.sum()),
                    "identity": int(frozen_on.sum()),
                    "undecided": int(uncertain.sum()),
                    "mask_sha256": sha256(mask.tobytes()).hexdigest(),
                    "max_preactivation_upper_numerator": str(max(x.high.flat)),
                }
            )
            z = np.array(0, dtype=object)
            y = Box(np.maximum(x.low, z), np.maximum(x.high, z))
        elif op == "Add":
            o = values[args[1]]
            assert x.low.shape == o.low.shape
            y = Box(x.low + o.low, x.high + o.high)
        elif op == "Flatten":
            assert attrs.get("axis", 1) == 1
            y = Box(x.low.reshape(1, -1), x.high.reshape(1, -1))
        elif op == "Gemm":
            assert (
                attrs.get("transA", 0) == 0
                and attrs["transB"] == 1
                and attrs.get("alpha", 1) == attrs.get("beta", 1) == 1
            )
            y = dense(x, constants[args[1]])
            bias = exact_grid(constants[args[2]])
            y = Box(y.low + bias, y.high + bias)
        else:
            raise ValueError(op)
        assert np.all(y.low <= y.high)
        values[n.output[0]] = y
    report = {
        "case": case,
        "reference_label": label,
        "model_sha256": model_hash,
        "property_sha256": sha256(
            gzip.decompress((DATA / f"{case}.vnnlib.gz").read_bytes())
        ).hexdigest(),
        "fraction_bits": BITS,
        "layers": summary,
    }
    if return_values:
        return model, values
    print(
        "gates",
        sum(r["total"] for r in summary),
        "undecided",
        sum(r["undecided"] for r in summary),
        "identically zero layers",
        [r["onnx_output"] for r in summary if r["always_zero"] == r["total"]],
        flush=True,
    )
    (OUT / f"box-{case}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "case", choices=["2267", "7770", "3805", "4259", "4576", "9726", "control"]
    )
    run(parser.parse_args().case)
