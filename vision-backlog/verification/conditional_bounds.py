"""Bound a rival's score under the necessary condition that it can tie the reference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json

import numpy as np

from dual_tree import Domain, RelaxedProblem
from integer_bounds import Checker, Q, array
from replay import DATA, OUT


def domain_for(checker, rival):
    # Only this rival can assume its own nonnegative score difference.
    isolated = copy(checker)
    isolated.gates = checker.gates.copy()
    isolated.bounds = checker.bounds.copy()
    for node in checker.gates:
        isolated.bounds[node] = tuple(v.copy() for v in checker.bounds[node])
    return Domain(isolated, rival)


def coordinates(domain):
    return [(node, int(i)) for node, indices, _ in domain.rows for i in indices]


def replay_probe(domain, locations, item, dual):
    j, sign, weight = (item[k] for k in ("gate", "sign", "margin_multiplier"))
    if (
        type(j) is not int
        or not 0 <= j < len(locations)
        or type(sign) is not int
        or sign not in (-1, 1)
    ):
        raise ValueError("Invalid preactivation objective")
    if type(weight) is not int or not 0 <= weight < 2**51:
        raise ValueError("Invalid multiplier for the nonnegative rival margin")
    node, i = locations[j]
    extra = np.zeros_like(domain.checker.mag[node])
    extra[i] = sign * Q
    target = array((domain.target // Q) * weight)
    # On a violating input f >= 0, so sign*z <= sign*z + weight/Q*f.
    return domain.replay_form(dual, [], target, additional=(node, extra))


def apply_round(domain, locations, items):
    changed = set()
    for item in items:
        node, i = locations[item["gate"]]
        lo, hi = domain.checker.bounds[node]
        if item["sign"] == 1:
            hi[i] = min(int(hi[i]), item["upper"])
        else:
            lo[i] = max(int(lo[i]), -item["upper"])
        changed.add(node)
    for node in changed:
        lo, hi = domain.checker.bounds[node]
        if np.any(lo > hi):
            return False
        domain.checker.refresh(node)
    return True


def discover(case, rival, gates, rounds, seconds):
    checker = Checker(case)
    with np.load(DATA.parent / f"integer-pre-{case}.npz") as cached:
        for k, src in enumerate(checker.gates):
            checker.bounds[src] = (array(cached[f"lo{k}"]), array(cached[f"hi{k}"]))
            checker.refresh(src)
    domain = domain_for(checker, rival)
    locations = coordinates(domain)
    ledger = {"case": case, "rival": rival, "rounds": []}
    certs = {}
    for k in range(rounds + 1):
        lp = RelaxedProblem(case, rival, domain, tightened_hull=True)
        data, status = lp.current([], 45.0)
        if status != "optimal":
            raise RuntimeError(f"Objective LP returned {status}")
        root_dual, scores, _ = data
        upper = domain.replay(root_dual, [])
        entry = {"margin_key": f"margin_{k}", "margin_upper": upper, "probes": []}
        ledger["rounds"].append(entry)
        certs[entry["margin_key"]] = root_dual
        print("round", k, "margin upper", upper / Q, flush=True)
        if upper < 0 or k == rounds:
            break
        objective = lp.A[lp.n + rival] - lp.A[lp.n + checker.label]
        used = np.flatnonzero(objective).astype(np.int32)
        h = lp.solver
        h.addRow(-lp.hp.kHighsInf, lp.offset, len(used), used, -objective[used])
        h.setOptionValue("simplex_strategy", 4)
        cols = np.arange(lp.nv, dtype=np.int32)
        for j in np.argsort(-scores, kind="stable")[:gates]:
            node, ix = locations[j]
            lo, hi = domain.checker.bounds[node]
            for sign in (1, -1):
                h.changeColsCost(lp.nv, cols, -sign * lp.A[j])
                h.setOptionValue("time_limit", h.getRunTime() + seconds)
                h.run()
                solution = h.getSolution()
                if not solution.dual_valid:
                    continue
                # Any nonnegative proposal is safe. Integer replay supplies the bound.
                multipliers = np.maximum(0, -np.asarray(solution.row_dual))
                if not np.isfinite(multipliers).all() or multipliers.max() >= 2**15:
                    continue
                quantized = array(np.rint(multipliers * Q))
                dual = quantized[:-1].reshape(2, domain.n)
                item = {
                    "gate": int(j),
                    "sign": sign,
                    "margin_multiplier": int(quantized[-1]),
                }
                bound = replay_probe(domain, locations, item, dual)
                previous = int(hi[ix]) if sign == 1 else -int(lo[ix])
                if bound < previous:
                    key = f"probe_{k}_{j}_{sign}"
                    item.update(upper=bound, key=key)
                    entry["probes"].append(item)
                    certs[key] = dual
            print("gate", int(j), "retained", len(entry["probes"]), flush=True)
        if not entry["probes"] or not apply_round(domain, locations, entry["probes"]):
            break
    base = OUT / f"conditional-{case}-{rival}"
    np.savez_compressed(base.with_suffix(".npz"), **certs)
    base.with_suffix(".json").write_text(json.dumps(ledger, indent=2) + "\n")


def verify(case, rival, checker=None):
    base = OUT / f"conditional-{case}-{rival}"
    ledger = json.loads(base.with_suffix(".json").read_text())
    if ledger["case"] != case or ledger["rival"] != rival or not ledger["rounds"]:
        raise ValueError("Wrong or empty conditional certificate")
    if checker is None:
        checker = Checker(case)
        with ThreadPoolExecutor(3) as pool:
            checker.tighten(pool)
    domain = domain_for(checker, rival)
    locations = coordinates(domain)
    count = 0
    best = None
    empty = False
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as certs:
        for entry in ledger["rounds"]:
            upper = domain.replay(certs[entry["margin_key"]], [])
            if upper != entry["margin_upper"]:
                raise ValueError("Conditional margin bound failed replay")
            best = upper if best is None else min(best, upper)
            for item in entry["probes"]:
                bound = replay_probe(domain, locations, item, certs[item["key"]])
                if bound != item["upper"]:
                    raise ValueError("Preactivation bound failed replay")
                count += 1
            if not apply_round(domain, locations, entry["probes"]):
                empty = True
                break
    result = {
        "case": case,
        "rival": rival,
        "verified_probes": count,
        "fraction_bits": 36,
        "conditional_upper_numerator": best,
        "inconsistent_conditional_intervals": empty,
        "rules_out_rival": empty or best < 0,
    }
    (OUT / f"conditional-{case}-{rival}-replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("rival", type=int)
    parser.add_argument("--gates", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument(
        "--seconds",
        type=float,
        default=2.0,
        help="LP time per proposed preactivation bound",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        discover(args.case, args.rival, args.gates, args.rounds, args.seconds)
    verify(args.case, args.rival)
