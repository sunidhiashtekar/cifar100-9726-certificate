"""Split the worst remaining score bound, retaining the verified ReLU envelope cuts."""

import argparse
import heapq
import itertools
import json
import time
import numpy as np
from dual_tree import Domain, RelaxedProblem
from envelope_bounds import Envelope, add_rows, checker_for, pack, unpack
from integer_bounds import Q, array
from replay import OUT


def partition_bound(node, inherited=None):
    if not node:
        if inherited is None:
            raise ValueError("Root certificate required")
        return inherited
    upper = node["upper"] if inherited is None else min(inherited, node["upper"])
    if "gate" not in node:
        return upper
    return max(partition_bound(node["on"], upper), partition_bound(node["off"], upper))


def verify(case, rival, checker=None):
    domain = Domain(checker if checker is not None else checker_for(case, False), rival)
    env = Envelope(domain)
    base = OUT / f"envelope-tree-{case}-{rival}"
    ledger = json.loads(base.with_suffix(".json").read_text())
    if (ledger["case"], ledger["rival"]) != (case, rival):
        raise ValueError("Wrong envelope tree")
    count = 0
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        cuts = unpack(data)
        intercepts = [env.intercept(c) for c in cuts]

        def walk(node, path):
            nonlocal count
            if not node:
                return
            coef = data[node["key"]]
            if coef.shape != (2 * domain.n + len(cuts),):
                raise ValueError("Wrong dual length")
            upper = env.replay(
                coef[: 2 * domain.n].reshape(2, domain.n),
                path,
                cuts,
                intercepts,
                coef[2 * domain.n :],
            )
            if upper != node["upper"]:
                raise ValueError("Bound did not replay")
            count += 1
            if "gate" in node:
                g = node["gate"]
                if type(g) is not int or not 0 <= g < domain.n or g in dict(path):
                    raise ValueError("Invalid phase split")
                walk(node["on"], path + [(g, True)])
                walk(node["off"], path + [(g, False)])

        walk(ledger["tree"], [])
    bound = partition_bound(ledger["tree"])
    report = dict(
        case=case,
        rival=rival,
        cuts=len(cuts),
        nodes=count,
        full_box_upper_numerator=bound,
        fraction_bits=36,
        excludes_rival=bound < 0,
    )
    (OUT / f"envelope-tree-{case}-{rival}-replay.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report, flush=True)
    return bound


def discover(case, rival, seconds, resume=False, group_width=0):
    domain = Domain(checker_for(case, True), rival)
    env = Envelope(domain)
    lp = RelaxedProblem(case, rival, domain)
    h = lp.solver
    base = OUT / f"envelope-tree-{case}-{rival}"
    with np.load(
        base.with_suffix(".npz") if resume else OUT / f"envelope-{case}-{rival}.npz",
        allow_pickle=False,
    ) as data:
        cuts = unpack(data)
        root_weights = (
            data["group_weights"]
            if "group_weights" in data
            else (data["node_0"][2 * domain.n :] if resume else data["weights"])
        )
        certs = (
            {k: data[k] for k in data.files if k.startswith("node_")} if resume else {}
        )
    intercepts = [env.intercept(c) for c in cuts]
    lo, hi = domain.checker.bounds[domain.checker.input]
    center = np.r_[(lo + hi) / (2 * Q), np.zeros(domain.n)]
    scale = np.r_[(hi - lo) / (2 * Q), lp.u]
    cut_gates = np.array([c.gate for c in cuts], dtype=int)
    groups = None
    if group_width > 0 and cuts:
        _, groups = np.unique(cut_gates // group_width, return_inverse=True)
    add_rows(lp, env, cuts, intercepts, center, scale, groups, root_weights / Q)
    h.setOptionValue("simplex_strategy", 1)
    h.setOptionValue("objective_bound", lp.offset + 0.001)
    deadline = time.monotonic() + seconds
    queue = []
    serial = itertools.count()

    def solve(path):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        h.setOptionValue("time_limit", h.getRunTime() + min(30, remaining))
        h.run()
        sol = h.getSolution()
        if not sol.dual_valid:
            return None
        weights = -np.asarray(sol.row_dual)
        if not np.isfinite(weights).all() or np.max(np.abs(weights)) >= 2**15:
            return None
        raw = np.maximum(0, weights)
        for gate, on in path:
            if on:
                raw[gate] = weights[gate]
        if groups is not None:
            expanded = raw[2 * domain.n :][groups] * (root_weights / Q)
            raw = np.r_[raw[: 2 * domain.n], expanded]
        mu = array(np.rint(raw * Q))
        dual = mu[: 2 * domain.n].reshape(2, domain.n)
        upper = env.replay(dual, path, cuts, intercepts, mu[2 * domain.n :])
        if upper < 0 or not sol.value_valid:
            return mu, upper, None, h.getBasis()
        v = np.asarray(sol.col_value)
        pre = np.einsum("ij,j->i", lp.A[: lp.n], v) + lp.c[: lp.n]
        gap = np.maximum(0, lp.u * v[env.ninput :] - np.maximum(0, pre))
        impact = (
            np.abs(raw[: lp.n])
            + raw[lp.n : 2 * lp.n]
            + np.bincount(cut_gates, raw[2 * lp.n :], minlength=lp.n)
        )
        scores = gap * (impact + 1e-6)
        for gate, on in path:
            scores[gate] = 0
        gate = int(np.argmax(scores)) if scores.max() > 1e-10 else None
        return mu, upper, gate, h.getBasis()

    def record(node, data):
        mu, upper, suggested_gate, _ = data
        key = "node_" + str(len(certs))
        certs[key] = mu
        node.update(key=key, upper=upper)
        if suggested_gate is not None:
            node["next_gate"] = suggested_gate

    def push(node, path, inherited, state=None):
        ub = min(inherited, node.get("upper", inherited))
        if ub >= 0:
            heapq.heappush(queue, (-ub, next(serial), node, path, state))

    def seed(node, path, inherited):
        ub = min(inherited, node.get("upper", inherited))
        if "gate" not in node:
            suggested = node.get("next_gate")
            if (
                type(suggested) is int
                and 0 <= suggested < domain.n
                and suggested not in dict(path)
            ):
                push(node, path, inherited, (suggested, None))
            else:
                push(node, path, inherited)
            return
        for on, side in ((True, "on"), (False, "off")):
            seed(node[side], path + [(node["gate"], on)], ub)

    if resume:
        ledger = json.loads(base.with_suffix(".json").read_text())
        if (ledger["case"], ledger["rival"]) != (case, rival):
            raise ValueError("Resume target mismatch")
        tree = ledger["tree"]
        seed(tree, [], float("inf"))
    else:
        tree = {}
        data = solve([])
        if data is None:
            raise ValueError("Root LP incomplete")
        record(tree, data)
        push(tree, [], tree["upper"], data[2:])
    split_count = 0
    while queue and time.monotonic() < deadline:
        neg, _, node, path, state = heapq.heappop(queue)
        for g, on in path:
            lp.restrict(g, on)
        if state is None:
            data = solve(path)
            state = None if data is None else data[2:]
            if data is not None and (not node or data[1] < node["upper"]):
                record(node, data)
        if state is not None and state[0] is not None and node["upper"] >= 0:
            gate, basis = state
            children = []
            for on, side in ((True, "on"), (False, "off")):
                lp.restrict(gate, on)
                if basis is not None:
                    h.setBasis(basis)
                sub = solve(path + [(gate, on)])
                lp.restrict(gate, on, undo=True)
                if sub is not None:
                    children.append((on, side, sub))
            if children:
                node.update(gate=gate, on={}, off={})
                for on, side, sub in children:
                    child = node[side]
                    record(child, sub)
                    push(child, path + [(gate, on)], min(-neg, node["upper"]), sub[2:])
                split_count += 1
                if split_count % 25 == 0:
                    print(
                        "splits",
                        split_count,
                        "upper",
                        partition_bound(tree) / Q,
                        flush=True,
                    )
        for g, on in reversed(path):
            lp.restrict(g, on, undo=True)
    tmp = base.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **pack(cuts), group_weights=root_weights, **certs)
    tmp.replace(base.with_suffix(".npz"))
    tmp = base.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(dict(case=case, rival=rival, tree=tree)) + "\n")
    tmp.replace(base.with_suffix(".json"))
    print("saved", len(certs), "bounds", partition_bound(tree) / Q, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("rival", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--group-width", type=int, default=0)
    args = p.parse_args()
    if not args.verify:
        discover(args.case, args.rival, args.seconds, args.resume, args.group_width)
    verify(args.case, args.rival)
