"""Certify a numerical upper bound across an entire VNN-LIB input box by phase splitting."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import time

import numpy as np

from dual_tree import Domain, RelaxedProblem
from integer_bounds import Checker, Q, array
from replay import DATA, OUT


def discover(case, rival, depth, seconds):
    checker = Checker(case)
    with np.load(DATA.parent / f"integer-pre-{case}.npz") as phases:
        for k, src in enumerate(checker.gates):
            checker.bounds[src] = (array(phases[f"lo{k}"]), array(phases[f"hi{k}"]))
            checker.refresh(src)
    domain = Domain(checker, rival)
    model = RelaxedProblem(case, rival, domain)
    multipliers = {}
    deadline = time.monotonic() + seconds

    def solve(path):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {}
        data, status = model.current(path, min(45.0, remaining))
        if status != "optimal":
            return {}
        dual, score, _ = data
        upper = domain.replay(dual, path)
        key = f"node_{len(multipliers)}"
        multipliers[key] = dual
        node = {"certificate": key, "upper": upper}
        if len(path) < depth and upper >= 0 and max(score) > 1e-9:
            gate = int(np.argmax(score))
            node["gate"] = gate
            basis = model.solver.getBasis()
            for active, side in ((True, "on"), (False, "off")):
                model.restrict(gate, active)
                if not active:
                    model.solver.setBasis(basis)
                node[side] = solve(path + [(gate, active)])
                model.restrict(gate, active, undo=True)
        return node

    tree = solve([])
    if not tree:
        raise ValueError("No root bound from this solve")
    base = OUT / f"cover-{case}-{rival}"
    np.savez_compressed(base.with_suffix(".npz"), **multipliers)
    base.with_suffix(".json").write_text(
        json.dumps({"case": case, "rival": rival, "tree": tree}, indent=2) + "\n"
    )


def verify(case, rival, checker=None):
    base = OUT / f"cover-{case}-{rival}"
    partition = json.loads(base.with_suffix(".json").read_text())
    if partition["case"] != case or partition["rival"] != rival:
        raise ValueError("Certificate does not match the requested comparison")
    if checker is None:
        checker = Checker(case)
        with ThreadPoolExecutor(3) as pool:
            checker.tighten(pool)
    domain = Domain(checker, rival)
    count = 0
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as archive:

        def replay(node, path, inherited):
            nonlocal count
            if not node:
                if inherited is None:
                    raise ValueError("Missing root certificate")
                return inherited
            upper = domain.replay(archive[node["certificate"]], path)
            if upper != node["upper"]:
                raise ValueError("Integer upper bound disagrees with the certificate")
            count += 1
            upper = upper if inherited is None else min(upper, inherited)
            if "gate" in node:
                gate = node["gate"]
                if (
                    type(gate) is not int
                    or not 0 <= gate < domain.n
                    or gate in dict(path)
                ):
                    raise ValueError("Invalid phase split")
                on = replay(node["on"], path + [(gate, True)], upper)
                off = replay(node["off"], path + [(gate, False)], upper)
                return max(on, off)
            return upper

        bound = replay(partition["tree"], [], None)
    result = {
        "case": case,
        "rival": rival,
        "checked_affine_bounds": count,
        "fraction_bits": 36,
        "full_box_upper_numerator": bound,
        "excludes_rival": bound < 0,
        "model_sha256": sha256((DATA / "medium.onnx").read_bytes()).hexdigest(),
        "certificate_sha256": sha256(base.with_suffix(".npz").read_bytes()).hexdigest(),
        "tree_sha256": sha256(base.with_suffix(".json").read_bytes()).hexdigest(),
    }
    (OUT / f"cover-{case}-{rival}-replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(case, rival, count, "checked bounds, full-box upper", bound / Q, flush=True)
    return bound


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("rival", type=int)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=100)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        discover(args.case, args.rival, args.depth, args.seconds)
    verify(args.case, args.rival)
