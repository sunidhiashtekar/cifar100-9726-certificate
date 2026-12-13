"""Replay whole-box class exclusions with integer back-substitution on the original ONNX."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gzip
from fractions import Fraction
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from onnx import helper, numpy_helper

from check_box import run as verified_boxes
from check_point import BITS, UNIT, ceil_div
from replay import DATA, OUT, read_box

Q = 1 << 36
CAP = 1 << 51
PTR = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")


def array(x):
    # Validate before narrowing arbitrary-size Python integers.
    x = np.asarray(x)
    if x.size and (int(x.min()) <= -CAP or int(x.max()) >= CAP):
        raise OverflowError("fixed-point magnitude cap")
    return np.ascontiguousarray(x, dtype=np.int64).reshape(-1)


def weights(x):
    assert x.dtype == np.float32 and np.isfinite(x).all()
    return array(np.rint(np.ldexp(x.astype(np.float64), 36)))


def load_native():
    source = Path(__file__).with_name("integer_affine.cpp")
    library = DATA.parent / (
        "affine-" + sha256(source.read_bytes()).hexdigest()[:16] + ".so"
    )
    if not library.exists():
        dyflag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        library.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=library.parent) as build:
            artifact = Path(build) / library.name
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    dyflag,
                    str(source),
                    "-o",
                    str(artifact),
                ],
                check=True,
            )
            artifact.replace(library)
    lib = ctypes.CDLL(str(library))
    lib.affine.argtypes = [PTR] * 8
    lib.affine.restype = ctypes.c_int
    lib.element.argtypes = [ctypes.c_int64] + [PTR] * 7
    lib.element.restype = ctypes.c_int
    return lib


def coefficient(lo, hi):
    a = (lo * Q).__floor__()
    b = (hi * Q).__ceil__()
    middle = (a + b) // 2
    return middle, max(middle - a, b - middle)


class Checker:
    def __init__(self, case):
        self.lib = load_native()
        model, bounds = verified_boxes(case, return_values=True)
        self.input = model.graph.input[0].name
        self.output = model.graph.output[0].name
        self.label = read_box(case)[2]
        self.shapes = {k: v.low.shape for k, v in bounds.items()}
        shift = BITS - 36
        self.bounds = {
            k: (array(v.low >> shift), array(-((-v.high) >> shift)))
            for k, v in bounds.items()
        }
        self.mag = {k: np.maximum(abs(l), abs(u)) for k, (l, u) in self.bounds.items()}
        del bounds
        const = {n.name: numpy_helper.to_array(n) for n in model.graph.initializer}
        self.layers = []
        self.gates = {}
        for node in model.graph.node:
            op = node.op_type
            src = node.input[0]
            out = node.output[0]
            attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            params = None
            if op in ("Conv", "Gemm"):
                w = const[node.input[1]]
                if op == "Conv":
                    assert attr["group"] == 1 and attr["dilations"] == [1, 1]
                    ni, h, width = self.shapes[src]
                    no, oh, ow = self.shapes[out]
                    _, _, kh, kw = w.shape
                    sy, sx = attr["strides"]
                    pt, pl = attr["pads"][:2]
                    bias = np.zeros(no, dtype=np.int64)
                    assert len(node.input) == 2
                    bias_error = 0
                else:
                    assert (
                        attr["transB"] == 1
                        and attr.get("transA", 0) == 0
                        and attr.get("alpha", 1) == attr.get("beta", 1) == 1
                    )
                    no, ni = w.shape
                    h = width = oh = ow = kh = kw = sy = sx = 1
                    pt = pl = 0
                    bias = weights(const[node.input[2]])
                    bias_error = 1
                size = ni * kw * kh
                # A rounded weight differs from the exact binary32 by <= 1/Q.
                err = np.full(
                    no,
                    bias_error + ceil_div(int(self.mag[src].max()) * size, Q),
                    dtype=object,
                )
                meta = array([ni, h, width, no, oh, ow, kh, kw, sy, sx, pt, pl])
                assert max(no * oh * ow, ni * h * width, size, no * kh * kw) < (1 << 20)
                params = (meta, weights(w), bias, array(err))
            elif op == "BatchNormalization":
                gamma, beta, mean, var = (const[k] for k in node.input[1:])
                sh = self.shapes[src]
                spatial = np.prod(sh[1:]).item()
                mag = self.mag[src].reshape(len(gamma), spatial).max(axis=1)
                scale = []
                bias = []
                error = []
                for i in range(len(gamma)):
                    g, b, m, v = (
                        Fraction(float(z[i])) for z in (gamma, beta, mean, var)
                    )
                    v += Fraction(attr["epsilon"])
                    assert v > 0
                    r = isqrt(UNIT**2 * v.denominator // v.numerator)
                    sl, su = sorted((g * r / UNIT, g * (r + 1) / UNIT))
                    s, se = coefficient(sl, su)
                    bl, bu = sorted((b - sl * m, b - su * m))
                    bq, be = coefficient(bl, bu)
                    scale.append(s)
                    bias.append(bq)
                    error.append(be + ceil_div(se * int(mag[i]), Q))
                params = tuple(
                    array(np.repeat(v, spatial)) for v in (scale, bias, error)
                )
            elif op == "Relu":
                self.refresh(src)
            elif op not in ("Flatten", "Add"):
                raise ValueError(op)
            self.layers.append((op, src, out, tuple(node.input), params))

    def refresh(self, src):
        l, u = self.bounds[src]
        n = len(l)
        crosses = (l < 0) & (u > 0)
        upper = np.where(l >= 0, Q, 0).astype(np.int64)
        intercept = np.zeros(n, dtype=np.int64)
        for j in np.flatnonzero(crosses):
            a, b = int(l[j]), int(u[j])
            s = b * Q // (b - a)
            upper[j] = s
            intercept[j] = ceil_div(max(-s * a, (Q - s) * b), Q)
        adaptive = np.where((l >= 0) | (crosses & (u >= -l)), Q, 0).astype(np.int64)
        self.gates[src] = (
            upper,
            array(intercept),
            adaptive,
            np.zeros(n, dtype=np.int64),
        )

    def bound(
        self,
        target,
        seed,
        slope_mode,
        duals=None,
        additional=None,
        seeds=None,
        free=None,
    ):
        pending = dict(seeds or {})
        pending[target] = array(pending[target] + seed) if target in pending else seed
        captured = {}
        if free is not None and duals is not None:
            raise ValueError("A free activation cannot also consume a ReLU dual")
        if additional is not None:
            node, coefficient = additional
            assert node != target and coefficient.shape == self.mag[node].shape
            pending[node] = (
                array(pending[node] + coefficient) if node in pending else coefficient
            )
        constant = 0
        gain = np.zeros(1, dtype=np.int64)
        for op, src, out, args, params in reversed(self.layers):
            a = pending.pop(out, None)
            rule = duals.get(src) if duals and op == "Relu" else None
            if rule is None and (a is None or not np.any(a)):
                continue
            if a is None:
                a = np.zeros_like(self.mag[out])
            if op == "Add":
                for key in args:
                    pending[key] = array(pending[key] + a) if key in pending else a
                continue
            if op == "Relu" and free is not None:
                # Preserve ambiguous ReLU outputs as independent coordinates.
                # The other outputs are identically zero or equal to the input.
                indices = free[src]
                lo, hi = self.bounds[src]
                if not np.array_equal(indices, np.flatnonzero((lo < 0) & (hi > 0))):
                    raise ValueError(
                        "The free basis must include every ambiguous activation"
                    )
                captured[src] = a[indices]
                v = np.where(lo >= 0, a, 0)
            elif op == "Flatten":
                v = a
            else:
                v = np.empty_like(self.mag[src])
                if op in ("Conv", "Gemm"):
                    status = self.lib.affine(*params, a, self.mag[src], v, gain)
                elif op == "BatchNormalization":
                    status = self.lib.element(
                        len(a), a, *params, self.mag[src], v, gain
                    )
                elif rule is not None:
                    indices, first, second, off = rule
                    upper, b, _, zero = self.gates[src]
                    lo, hi = self.bounds[src]
                    # Add first*(h-pre) + second*(s*pre+intercept-h).
                    # The first term may have either sign as a multiplier
                    # only on a branch that imposes h=pre. h=0 on off branches.
                    leftover = array(a[indices] + first - second)
                    # A previously ambiguous gate can acquire a positive lower
                    # bound or a nonpositive upper bound after a tightening step.
                    endpoint = np.maximum(
                        0, np.where(leftover >= 0, hi[indices], lo[indices])
                    )
                    endpoint[off] = 0
                    cap_cost = int(
                        np.sum(leftover.astype(object) * endpoint.astype(object))
                    )
                    constant += ceil_div(cap_cost, Q)
                    multiplier = zero.copy()
                    multiplier[indices] = second
                    status = self.lib.element(
                        len(a), multiplier, upper, b, zero, self.mag[src], v, gain
                    )
                    v[indices] -= first
                    passthrough = np.where(lo >= 0, a, 0)
                    passthrough[indices] = 0
                    v = array(v + passthrough)
                else:
                    upper, b, adaptive, zero = self.gates[src]
                    s = (
                        np.where(a > 0, upper, adaptive)
                        if slope_mode == "adaptive"
                        else upper
                    )
                    intercept = np.where(a > 0, b, 0)
                    status = self.lib.element(
                        len(a), a, s, intercept, zero, self.mag[src], v, gain
                    )
                if status:
                    raise OverflowError("native fixed-point bound magnitude cap")
                constant += int(gain[0])
            pending[src] = array(pending[src] + v) if src in pending else v
        assert set(pending).issubset({self.input})
        if free is not None:
            return (
                constant,
                pending.get(self.input, np.zeros_like(self.mag[self.input])),
                captured,
            )
        if self.input in pending:
            a = pending[self.input]
            l, u = self.bounds[self.input]
            raw = np.sum(a.astype(object) * np.where(a >= 0, u, l).astype(object))
            constant += ceil_div(int(raw), Q)
        return constant

    def tighten(self, pool):
        report = []
        for op, src, out, args, params in self.layers:
            if op != "Relu":
                continue
            l, u = self.bounds[src]
            indices = np.flatnonzero((l < 0) & (u > 0))

            def one(i):
                vec = np.zeros(len(l), dtype=np.int64)
                vec[i] = Q
                hi = min(self.bound(src, vec, m) for m in ("adaptive", "parallel"))
                lo = -min(self.bound(src, -vec, m) for m in ("adaptive", "parallel"))
                return i, max(int(l[i]), lo), min(int(u[i]), hi)

            # Freeze every earlier interval while computing the next layer.
            # The first convolution is affine in the inputs and has already
            # received direct outward bounds. Later layers can gain from
            # back-substitution through the skip connections.
            if report:
                for i, a, b in list(pool.map(one, indices)):
                    assert a <= b and max(abs(a), abs(b)) < CAP
                    l[i] = a
                    u[i] = b
            self.refresh(src)
            left = int(np.sum((l < 0) & (u > 0)))
            report.append(
                {"relu": out, "uncertain_before": len(indices), "uncertain_after": left}
            )
            print(out, len(indices), "->", left, flush=True)
        return report

    def rivals(self, pool):
        def one(i):
            v = np.zeros(100, dtype=np.int64)
            v[i] = Q
            v[self.label] = -Q
            return str(i), min(
                self.bound(self.output, v, m) for m in ("adaptive", "parallel")
            )

        return dict(pool.map(one, (i for i in range(100) if i != self.label)))

    def export_phases(self, case):
        phases = {}
        for k, src in enumerate(self.gates):
            lo, hi = self.bounds[src]
            phases[f"lo{k}"] = lo.reshape(self.shapes[src])
            phases[f"hi{k}"] = hi.reshape(self.shapes[src])
        np.savez(DATA.parent / f"integer-pre-{case}.npz", **phases)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "case", choices=["2267", "7770", "3805", "4259", "4576", "9726", "control"]
    )
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    start = time.monotonic()
    checker = Checker(a.case)
    with ThreadPoolExecutor(a.workers) as pool:
        phases = checker.tighten(pool)
        upper = checker.rivals(pool)
    checker.export_phases(a.case)
    assert len(upper) == 99
    remaining = [int(i) for i, v in upper.items() if v >= 0]
    print(
        "excluded",
        99 - len(remaining),
        "remaining",
        remaining,
        "seconds",
        time.monotonic() - start,
        flush=True,
    )
    result = {
        "case": a.case,
        "model_sha256": sha256((DATA / "medium.onnx").read_bytes()).hexdigest(),
        "property_sha256": sha256(
            gzip.decompress((DATA / f"{a.case}.vnnlib.gz").read_bytes())
        ).hexdigest(),
        "fraction_bits": 36,
        "label": checker.label,
        "remaining": remaining,
        "phase_tightening": phases,
        "rival_minus_label_upper_numerators": upper,
    }
    (OUT / f"integer-bounds-{a.case}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
