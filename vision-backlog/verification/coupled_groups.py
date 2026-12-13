"""Certify lower bounds on the simultaneous slack of groups of ReLU envelope cuts."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import heapq
import itertools
import json
import numpy as np

from dual_tree import Domain
from envelope_bounds import Envelope, checker_for, unpack
from envelope_tree import verify as verify_tree
from integer_bounds import Q
from replay import OUT


def leaves(tree):
    def walk(node, path, upper, key):
        if node and (key is None or node["upper"] < upper):
            upper, key = node["upper"], node["key"]
        if "gate" in node:
            for on, side in ((True, "on"), (False, "off")):
                yield from walk(node[side], path + [(node["gate"], on)], upper, key)
        else:
            yield path, upper, key

    return list(walk(tree, [], None, None))


class LeafSlacks:
    def __init__(self, env, cuts, intercepts, mu, path):
        self.env = env
        self.phase = dict(path)
        self.lo = env.lo
        self.hi = env.hi.copy()
        for gate, on in path:
            if not on:
                self.hi[env.ninput + gate] = 0
        self.sums = {}
        for i in np.flatnonzero(mu):
            weight = int(mu[i])
            if weight < 0:
                raise ValueError("Envelope multipliers must be nonnegative")
            cut = cuts[i]
            if cut.gate not in self.sums:
                self.sums[cut.gate] = [0, 0, np.zeros(len(self.lo), dtype=object)]
            row = self.sums[cut.gate]
            row[0] += weight
            row[1] += weight * int(intercepts[i])
            row[2][cut.columns] += weight * cut.coefficients.astype(object)

    def exact(self, groups):
        claimed = set()
        total = 0
        for group in groups:
            if not 1 <= len(group) <= 8:
                raise ValueError("Group size outside the replay limit")
            constant = 0
            linear = np.zeros(len(self.lo), dtype=object)
            options = []
            for gate in group:
                if type(gate) is not int or gate in claimed or gate not in self.sums:
                    raise ValueError("A cut multiplier can be used only once")
                claimed.add(gate)
                w, c, k = self.sums[gate]
                constant += c
                linear -= k
                b, a = self.env.form(gate)
                signs = [self.phase[gate]] if gate in self.phase else [False, True]
                options.append(
                    [(w * b, w * a.astype(object)) if on else (0, 0) for on in signs]
                )
            worst = None
            for choices in itertools.product(*options):
                coeff = linear.copy()
                b = constant
                for offset, v in choices:
                    b -= offset
                    coeff += v
                support = int(coeff @ np.where(coeff >= 0, self.hi, self.lo))
                slack = Q * b - support
                worst = slack if worst is None else min(worst, slack)
            total += max(0, worst)
        # Slacks used three grid factors. Return a lower numerator on the score grid.
        return total // (Q * Q)

    def propose(self, limit):
        center = (self.hi + self.lo) / (2 * Q)
        rad = (self.hi - self.lo) / (2 * Q)
        clusters = []
        for gate, (mu, c, K) in self.sums.items():
            k = K.astype(float) / (Q * Q)
            w = mu / Q
            b, a = self.env.form(gate)
            a = a / Q
            z0 = (0.0, -k * rad)
            z1 = (w * (b / Q + a @ center), (w * a - k) * rad)
            opts = (
                ([z1] if self.phase[gate] else [z0]) if gate in self.phase else [z0, z1]
            )
            clusters.append(Cluster.make([gate], opts))
        clusters.sort(key=lambda x: -max(np.abs(v).sum() for _, v in x.options))
        return clusters[:limit]


@dataclass
class Cluster:
    gates: list
    options: list
    bound: float
    worst: tuple

    @classmethod
    def make(cls, gates, options):
        values = [b + np.abs(v).sum() for b, v in options]
        best = int(np.argmax(values))
        return cls(gates, options, values[best], options[best])


def merge(clusters):
    queue = []
    for i, a in enumerate(clusters):
        for j in range(i):
            b = clusters[j]
            ci, vi = a.worst
            cj, vj = b.worst
            limit = a.bound + b.bound - (ci + cj + np.abs(vi + vj).sum())
            if limit > 1e-12:
                heapq.heappush(queue, (-limit, i, j, False))
    used = set()
    result = []
    while queue:
        neg, i, j, checked = heapq.heappop(queue)
        if i in used or j in used:
            continue
        a, b = clusters[i], clusters[j]
        if not checked:
            bound = max(
                c + d + np.abs(v + w).sum() for c, v in a.options for d, w in b.options
            )
            gain = a.bound + b.bound - bound
            if gain > 1e-12:
                heapq.heappush(queue, (-gain, i, j, True))
        else:
            opts = [(c + d, v + w) for c, v in a.options for d, w in b.options]
            result.append(Cluster.make(a.gates + b.gates, opts))
            used.update((i, j))
    return result + [c for i, c in enumerate(clusters) if i not in used]


def run(case, rival, discover=False, limit=180, checker=None, base_verified=False):
    ch = checker if checker is not None else checker_for(case, discover)
    d = Domain(ch, rival)
    env = Envelope(d)
    treefile = OUT / f"envelope-tree-{case}-{rival}.json"
    archive = treefile.with_suffix(".npz")
    tree = json.loads(treefile.read_text())
    dest = OUT / f"coupled-{case}-{rival}.json"
    if (tree["case"], tree["rival"]) != (case, rival):
        raise ValueError("Wrong phase cover")
    if not discover and not base_verified:
        verify_tree(case, rival, ch)
    hashes = [sha256(p.read_bytes()).hexdigest() for p in (treefile, archive)]
    record = (
        dict(case=case, rival=rival, base_sha256=hashes, leaves={})
        if discover
        else json.loads(dest.read_text())
    )
    if (record["case"], record["rival"], record["base_sha256"]) != (
        case,
        rival,
        hashes,
    ):
        raise ValueError("Coupled proof targets a different tree or cut archive")
    frontier = leaves(tree["tree"])
    expected = set()
    best = None
    with np.load(archive, allow_pickle=False) as data:
        cuts = unpack(data)
        intercepts = [env.intercept(c) for c in cuts]
        for path, upper, key in sorted(frontier, key=lambda row: -row[1]):
            if upper >= 0:
                address = "".join("1" if on else "0" for _, on in path) or "root"
                expected.add(address)
                slacks = LeafSlacks(env, cuts, intercepts, data[key][2 * d.n :], path)
                if discover:
                    clusters = slacks.propose(limit)
                    groups = []
                    saving = 0
                    for stage in range(3):
                        clusters = merge(clusters)
                        groups = [c.gates for c in clusters if len(c.gates) > 1]
                        saving = slacks.exact(groups)
                        if upper - saving < 0:
                            break
                    record["leaves"][address] = {"groups": groups, "saving": saving}
                    print(
                        "path",
                        address,
                        "upper",
                        (upper - saving) / Q,
                        "groups",
                        len(groups),
                        flush=True,
                    )
                else:
                    entry = record["leaves"][address]
                    saving = slacks.exact(entry["groups"])
                    if saving != entry["saving"]:
                        raise ValueError("Grouped slack did not replay")
                upper -= saving
            best = upper if best is None else max(best, upper)
    if set(record["leaves"]) != expected:
        raise ValueError("Unexpected coupled leaf record")
    if discover:
        record["upper"] = best
        dest.write_text(json.dumps(record, separators=(",", ":")) + "\n")
    else:
        if record["upper"] != best:
            raise ValueError("Overall group bound did not replay")
        report = dict(
            case=case,
            rival=rival,
            leaves=len(frontier),
            strengthened=len(expected),
            full_box_upper_numerator=best,
            fraction_bits=36,
            excludes_rival=best < 0,
        )
        (OUT / f"coupled-{case}-{rival}-replay.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(report, flush=True)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("rival", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--limit", type=int, default=180)
    args = p.parse_args()
    if not args.verify:
        run(args.case, args.rival, True, args.limit)
    run(args.case, args.rival)
