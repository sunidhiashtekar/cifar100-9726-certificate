"""Replay the official positive control and report the unperturbed margin for the two open cases."""
import decimal
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

DATA = Path("cache/cv-backlog/inputs")
OUT = Path(__file__).parent
D = decimal.Decimal


def read_box(name):
    spec = gzip.decompress((DATA / (name + ".vnnlib.gz")).read_bytes()).decode()
    def bounds(op):
        terms = re.findall(r"\(assert \(" + op + r" X_(\d+) ([^()\s]+)\)\)", spec)
        by_id = {int(i): D(value) for i, value in terms}
        assert len(terms) == len(by_id) == 3072
        return [by_id[i] for i in range(3072)]
    pairs = [(int(a), int(b)) for a,b in re.findall(r"\(>= Y_(\d+) Y_(\d+)\)", spec)]
    label = pairs[0][1]
    assert set(pairs) == {(i,label) for i in range(100) if i != label}
    return bounds(">="), bounds("<="), label


def inward(values, low, high):
    result = np.array(values, dtype=np.float32)
    for i, x in enumerate(result):
        if D.from_float(float(x)) < low[i]:
            result[i] = np.nextafter(np.float32(low[i]), np.float32(np.inf))
        elif D.from_float(float(x)) > high[i]:
            result[i] = np.nextafter(np.float32(high[i]), np.float32(-np.inf))
        assert low[i] <= D.from_float(float(result[i])) <= high[i]
    return result


def main():
    model = gzip.decompress((DATA / "medium.onnx.gz").read_bytes())
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])
    result = {"model_sha256": hashlib.sha256(model).hexdigest(), "onnxruntime": ort.__version__, "cases": {}}
    for name in ("control", "2267", "7770"):
        low, high, label = read_box(name)
        if name == "control":
            witness = gzip.decompress((DATA / "control.cex.gz").read_bytes()).decode()
            by_id = {int(i): D(v) for i,v in re.findall(r"\(X_(\d+)\s+([^\s()]+)\)", witness)}
            assert len(by_id) == 3072
            values = [by_id[i] for i in range(3072)]
        else:
            values = [(a + b) / 2 for a, b in zip(low, high)]
        candidate = inward(values, low, high)
        output = sess.run(None, {sess.get_inputs()[0].name:candidate.reshape(1,3,32,32)})[0].reshape(-1)
        competitor = max((i for i in range(100) if i != label), key=output.__getitem__)
        gap = float(output[competitor] - output[label])
        result["cases"][name] = {"label": label, "best_other_class": competitor, "competitor_minus_label": gap,
                                "input": "released witness rounded inward" if name=="control" else "box midpoint rounded inward",
                                "input_sha256": hashlib.sha256(candidate.tobytes()).hexdigest()}
        if name == "control":
            assert gap > 0, "Solved neighboring case failed to replay"
    (OUT / "replay.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
