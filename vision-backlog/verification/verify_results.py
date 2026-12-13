"""Replay signed score bounds and combine all available certificates for one property."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json

from envelope_bounds import verify as verify_envelope
from envelope_tree import verify as verify_envelope_tree
from coupled_groups import run as verify_groups
from cover_bounds import verify as verify_cover
from conditional_bounds import verify as verify_conditional
from check_point import verify_point
from dual_tree import verify as verify_partition
from integer_bounds import Checker, Q
from replay import DATA, OUT


def verify(case):
    if not __debug__:
        raise ValueError("Run Python with assertions enabled for certificate replay")
    expected = json.loads((OUT / f"integer-bounds-{case}.json").read_text())
    model = (DATA / "medium.onnx").read_bytes()
    specification = gzip.decompress((DATA / f"{case}.vnnlib.gz").read_bytes())
    if (
        sha256(model).hexdigest() != expected["model_sha256"]
        or sha256(specification).hexdigest() != expected["property_sha256"]
    ):
        raise ValueError("Model or property hash mismatch")
    checker = Checker(case)
    with ThreadPoolExecutor(3) as pool:
        phases = checker.tighten(pool)
        bounds = checker.rivals(pool)
    if (
        expected["label"] != checker.label
        or expected["fraction_bits"] != 36
        or expected["phase_tightening"] != phases
    ):
        raise ValueError("The released label, scale, or phase record did not reproduce")
    if bounds != expected["rival_minus_label_upper_numerators"] or len(bounds) != 99:
        raise ValueError("The full-box bounds did not reproduce")
    unresolved = []
    for rival_text, upper in bounds.items():
        if upper < 0:
            continue
        rival = int(rival_text)
        if (OUT / f"cover-{case}-{rival}.json").is_file():
            upper = min(upper, verify_cover(case, rival, checker))
        if (OUT / f"envelope-{case}-{rival}.npz").is_file():
            upper = min(upper, verify_envelope(case, rival, checker))
        if (OUT / f"envelope-tree-{case}-{rival}.json").is_file():
            upper = min(upper, verify_envelope_tree(case, rival, checker))
            if (OUT / f"coupled-{case}-{rival}.json").is_file():
                upper = min(upper, verify_groups(case,rival,checker=checker,base_verified=True))
        if (OUT / f"conditional-{case}-{rival}.json").is_file():
            result = verify_conditional(case, rival, checker)
            if result["rules_out_rival"]:
                continue
            # A negative margin is already below every nonnegative upper bound.
            upper = min(upper, result["conditional_upper_numerator"])
        if (OUT / f"partition-{case}-{rival}.json").is_file():
            result = verify_partition(case, rival, checker)
            if result["complete"]:
                continue
        if upper >= 0:
            unresolved.append({"rival": rival, "upper_numerator": upper})
    verdict = "unknown" if unresolved else "UNSAT"
    witness_class = None
    if case == "control" or (OUT / f"candidate-{case}.npy").is_file():
        point = verify_point(case)
        if point["strict_witness"]:
            witness_class = point["rival"]
            if witness_class not in {item["rival"] for item in unresolved}:
                raise ValueError(
                    "Whole-box and point certificates contradict each other"
                )
            verdict = "SAT"
    return {
        "case": case,
        "reference_class": checker.label,
        "model_sha256": expected["model_sha256"],
        "property_sha256": expected["property_sha256"],
        "denominator": Q,
        "excluded": 99 - len(unresolved),
        "unresolved": unresolved,
        "all_rivals_strictly_below_reference": not unresolved,
        "verdict": verdict,
        "witness_class": witness_class,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["2267", "7770", "4259", "4576", "9726", "control"])
    args = parser.parse_args()
    result = verify(args.case)
    encoded = json.dumps(result, indent=2) + "\n"
    (OUT / f"verified-{args.case}.json").write_text(encoded)
    print(encoded)
