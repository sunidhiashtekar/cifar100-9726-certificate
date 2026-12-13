"""Enclose one point's real-valued ONNX outputs using integer arithmetic and dyadic intervals."""
import argparse
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from math import isqrt
from pathlib import Path
import gzip
import json
import re

import numpy as np
import onnx
from onnx import helper, numpy_helper

from replay import DATA, OUT, inward, read_box

BITS = 180
UNIT = 1 << BITS


@dataclass
class Enclosure:
    # Every exact element is in [(center - radius)/UNIT, (center + radius)/UNIT].
    center: np.ndarray
    radius: int


def ceil_div(n, d):
    return -((-n) // d)


def dyadics(a):
    a = np.asarray(a)
    if a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError("Only finite binary32 operands are supported")
    shift = max(float(x).as_integer_ratio()[1].bit_length()-1 for x in a.flat)
    scaled = np.ldexp(a.astype(np.float64), shift)
    assert np.all(scaled == np.trunc(scaled))
    if np.max(np.abs(scaled)) < 2**62:
        return scaled.astype(np.int64).astype(object), shift
    return np.frompyfunc(int,1,1)(scaled), shift


def exact_grid(a):
    numbers, shift = dyadics(a)
    assert shift <= BITS
    return numbers << (BITS - shift)


def linear(rows, weights, radius):
    integers, shift = dyadics(weights)
    den = 1 << shift
    norm = max(np.sum(np.abs(integers), axis=1))
    raw = rows @ integers.T
    return Enclosure(raw >> shift, ceil_div(radius * norm,den) + int(shift > 0))


def convolution(arg, weights, attr):
    w = weights.shape
    assert attr.get("group",1)==1 and tuple(attr.get("dilations",[1,1])) == (1,1)
    assert attr.get("auto_pad",b"NOTSET")==b"NOTSET"
    assert tuple(attr.get("kernel_shape",w[2:])) == w[2:]
    pt,pl,pb,pr = attr.get("pads",[0,0,0,0])
    sy,sx = attr.get("strides",[1,1])
    c,h,width_in = arg.center.shape
    x = np.empty((c,h+pt+pb,width_in+pl+pr),dtype=object)
    x.fill(0)
    x[:,pt:pt+h,pl:pl+width_in] = arg.center
    windows = np.lib.stride_tricks.sliding_window_view(x,w[2:],axis=(1,2))[:,::sy,::sx]
    channels,height,width,kh,kw = windows.shape
    rows = windows.transpose(1,2,0,3,4).reshape(height*width,channels*kh*kw)
    result = linear(rows,weights.reshape(w[0],-1),arg.radius)
    return Enclosure(result.center.T.reshape(w[0],height,width),result.radius)


def batch_norm(arg, gamma, beta, mean, var, eps):
    centered = arg.center - exact_grid(mean)[:,None,None]
    offset = exact_grid(beta)
    values = np.empty_like(centered)
    radius = 0
    for ch in range(len(mean)):
        variance = Fraction(float(var[ch])) + Fraction(eps)
        assert variance > 0
        # r/UNIT <= 1/sqrt(variance) <= (r+1)/UNIT.
        r = isqrt(UNIT**2 * variance.denominator // variance.numerator)
        g = Fraction(float(gamma[ch]))
        a,b = sorted((g*r,g*(r+1)))
        low = a.numerator // a.denominator
        high = ceil_div(b.numerator,b.denominator)
        scale = (low+high)//2
        delta = max(scale-low, high-scale)
        values[ch] = ((centered[ch]*scale) >> BITS) + offset[ch]
        amplitude = max(np.abs(centered[ch]).flat)
        error = delta * amplitude + arg.radius * (abs(scale)+delta)
        radius = max(radius,ceil_div(error,UNIT)+1)
    return Enclosure(values,radius)


def enclose(model, point):
    constants = {v.name:numpy_helper.to_array(v) for v in model.graph.initializer}
    outputs = {model.graph.input[0].name:Enclosure(exact_grid(point.reshape(3,32,32)),0)}
    for node in model.graph.node:
        assert len(node.output)==1
        args = list(node.input)
        x = outputs[args[0]]
        attr = {a.name:helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type == "Conv":
            assert len(args)==2
            y = convolution(x,constants[args[1]],attr)
        elif node.op_type == "BatchNormalization":
            assert attr.get("training_mode",0)==0 and len(args)==5
            y = batch_norm(x,*(constants[k] for k in args[1:]),attr["epsilon"])
        elif node.op_type == "Relu":
            y = Enclosure(np.maximum(x.center,np.array(0,dtype=object)),x.radius)
        elif node.op_type == "Add":
            other = outputs[args[1]]
            assert x.center.shape == other.center.shape
            y = Enclosure(x.center+other.center,x.radius+other.radius)
        elif node.op_type == "Flatten":
            assert attr.get("axis",1)==1
            y = Enclosure(x.center.reshape(1,-1),x.radius)
        elif node.op_type == "Gemm":
            assert len(args)==3 and attr.get("transA",0)==0 and attr["transB"]==1
            assert attr.get("alpha",1)==1 and attr.get("beta",1)==1
            y = linear(x.center,constants[args[1]],x.radius)
            y.center += exact_grid(constants[args[2]])
        else:
            raise ValueError(node.op_type)
        outputs[node.output[0]] = y
    return outputs[model.graph.output[0].name]


def verify_point(case):
    low,high,label = read_box(case)
    if case == "control":
        witness = gzip.decompress((DATA/"control.cex.gz").read_bytes()).decode()
        vals = {int(i):Decimal(v) for i,v in re.findall(r"\(X_(\d+)\s+([^\s()]+)\)",witness)}
        assert len(vals)==3072
        point = inward([vals[i] for i in range(3072)],low,high)
    else:
        point = np.load(OUT/f"candidate-{case}.npy",allow_pickle=False).reshape(-1)
    assert point.dtype==np.float32 and len(point)==3072
    assert all(a <= Decimal.from_float(float(x)) <= b for a,x,b in zip(low,point,high))
    model_bytes = (DATA/"medium.onnx").read_bytes()
    digest = sha256(model_bytes).hexdigest()
    assert digest=="aba117ad0ad4abdd630c220beca70cd58825e72e7bada5dffdda10bb725cece4"
    out = enclose(onnx.load_model_from_string(model_bytes),point)
    logits = out.center.reshape(-1)
    assert len(logits)==100
    rival = max((i for i in range(100) if i!=label),key=logits.__getitem__)
    gap = logits[rival]-logits[label]
    lower,upper = gap-2*out.radius, gap+2*out.radius
    report = {"case":case,"model_sha256":digest,"point_sha256":sha256(point.tobytes()).hexdigest(),
              "vnnlib_sha256":sha256(gzip.decompress((DATA/f"{case}.vnnlib.gz").read_bytes())).hexdigest(),
              "denominator_power_of_two":BITS,"label":label,"rival":rival,
              "gap_lower_numerator":str(lower),"gap_upper_numerator":str(upper),
              "approximate_gap":float(Fraction(gap,UNIT)),
              "enclosure_width":float(Fraction(upper-lower,UNIT)),"strict_witness":lower>0}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",nargs="?",default="control")
    args = parser.parse_args()
    report = verify_point(args.case)
    print(json.dumps(report,indent=2))
    (OUT/f"point-{args.case}.json").write_text(json.dumps(report,indent=2)+"\n")
    assert report["strict_witness"], "The enclosure does not certify the reported witness"


if __name__=="__main__":
    main()
