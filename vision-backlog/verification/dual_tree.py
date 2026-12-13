"""Discover and replay ReLU phase partitions using integer-checked LP dual bounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time

import numpy as np

from integer_bounds import Checker, Q, array
from replay import DATA, OUT

NINPUT = 3072


class Domain:
    def __init__(self, checker, rival):
        self.checker = checker
        if rival == checker.label or not 0 <= rival < 100:
            raise ValueError("Expected a rival distinct from the designated class")
        self.target = np.zeros(100, dtype=np.int64)
        self.target[rival] = Q
        self.target[checker.label] = -Q
        self.rows = []
        self.n = 0
        for src in checker.gates:
            lo, hi = checker.bounds[src]
            ix = np.flatnonzero((lo < 0) & (hi > 0))
            self.rows.append((src, ix, self.n))
            self.n += len(ix)

    def replay(self, dual, path, zero_objective=False):
        target = np.zeros_like(self.target) if zero_objective else self.target
        return self.replay_form(dual, path, target)

    def replay_form(self, dual, path, target, additional=None, seeds=None):
        assert dual.dtype == np.int64 and dual.shape == (2, self.n)
        dual = array(dual).reshape(2, self.n)
        first, second = dual
        active = np.zeros(self.n, dtype=bool)
        inactive = active.copy()
        for j, on in path:
            assert 0 <= j < self.n and not (active[j] or inactive[j])
            (active if on else inactive)[j] = True
        if (first[~active] < 0).any() or (second < 0).any():
            raise ValueError("A dual multiplier has an invalid sign")
        rules = {
            src: (
                ix,
                first[pos : pos + len(ix)],
                second[pos : pos + len(ix)],
                inactive[pos : pos + len(ix)],
            )
            for src, ix, pos in self.rows
            if len(ix)
        }
        return self.checker.bound(
            self.checker.output,
            target,
            "adaptive",
            duals=rules,
            additional=additional,
            seeds=seeds,
        )


class RelaxedProblem:
    def __init__(self, case, rival, domain, tightened_hull=False):
        import highspy
        from scipy.sparse import csr_matrix, diags, hstack, vstack

        self.hp = highspy
        root = DATA.parent / f"relu-lp-{case}-integer"
        self.A = np.load(root / "affine.npy", mmap_mode="r")
        terms = np.load(root / "terms.npz")
        self.c = terms["const"]
        self.u = terms["upper"]
        self.n = len(self.u)
        self.nv = NINPUT + self.n
        original_lower = terms["lower"]
        l = original_lower.copy()
        u = self.u.copy()
        for src, ix, start in domain.rows:
            lower, upper = domain.checker.bounds[src]
            block = slice(start, start + len(ix))
            l[block], u[block] = lower[ix] / Q, upper[ix] / Q
        if not tightened_hull:
            assert np.array_equal(l, original_lower) and np.array_equal(u, self.u)
        assert np.all(original_lower <= l) and np.all(u <= self.u) and np.all(l <= u)
        slopes = (l >= 0).astype(float)
        crosses = (l < 0) & (u > 0)
        slopes[crosses] = u[crosses] / (u[crosses] - l[crosses])
        diag = hstack([csr_matrix((self.n, NINPUT)), diags(self.u)], format="csr")
        pre = csr_matrix(self.A[: self.n])
        mat = vstack([pre - diag, diag - pre.multiply(slopes[:, None])], format="csr")
        rhs = np.r_[-self.c[: self.n], slopes * (self.c[: self.n] - np.minimum(l, 0))]
        self.solver = highspy.Highs()
        h = self.solver
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("solver", "simplex")
        obj = self.A[self.n + rival] - self.A[self.n + int(terms["label"])]
        self.offset = self.c[self.n + rival] - self.c[self.n + int(terms["label"])]
        lb = np.r_[-np.ones(NINPUT), np.maximum(l, 0) / self.u]
        ub = np.r_[np.ones(NINPUT), np.maximum(u, 0) / self.u]
        empty = np.empty(0, dtype=np.int32)
        h.addCols(self.nv, -obj, lb, ub, 0, empty, empty, np.empty(0))
        h.addRows(
            2 * self.n,
            np.full(2 * self.n, -highspy.kHighsInf),
            rhs,
            mat.nnz,
            mat.indptr,
            mat.indices,
            mat.data,
        )

    def restrict(self, j, active, undo=False):
        if active:
            limit = -self.c[j]
            self.solver.changeRowBounds(j, -self.hp.kHighsInf if undo else limit, limit)
        else:
            self.solver.changeColBounds(NINPUT + j, 0.0, 1.0 if undo else 0.0)

    def current(self, path, seconds):
        # HiGHS accumulates its clock across solves on this same object.
        self.solver.setOptionValue("time_limit", self.solver.getRunTime() + seconds)
        self.solver.run()
        status = self.solver.getModelStatus()
        infeasible = status == self.hp.HighsModelStatus.kInfeasible
        if infeasible:
            _, exists, ray = self.solver.getDualRay()
            if not exists:
                return None, "no infeasibility ray"
            raw = -np.asarray(ray).reshape(2, self.n)
        elif status == self.hp.HighsModelStatus.kOptimal:
            sol = self.solver.getSolution()
            raw = -np.asarray(sol.row_dual).reshape(2, self.n)
        else:
            return None, self.solver.modelStatusToString(status)
        dual = raw.copy()
        active = {i for i, on in path if on}
        dual[1] = np.maximum(0, dual[1])
        for j in np.flatnonzero(dual[0] < 0):
            if j not in active:
                dual[0, j] = 0
        if infeasible:
            # Scaling a ray can dominate the target's residual on an empty
            # branch. Replay still has to bound the original target strictly.
            norm = np.max(np.abs(dual))
            if not np.isfinite(norm) or norm == 0:
                return None, "empty ray"
            dual = dual / norm
        scaled = array(np.rint(dual * Q)).reshape(2, self.n)
        if infeasible:
            return (scaled, None, None), "ray"
        vals = np.array(sol.col_value)
        pre = np.einsum("ij,j->i", self.A[: self.n], vals) + self.c[: self.n]
        gap = self.u * vals[NINPUT:] - np.maximum(pre, 0.0)
        # Favor ambiguous gates whose relaxation gap affects the objective.
        score = np.maximum(gap, 0.0) * (np.abs(dual[0]) + dual[1] + 1e-4)
        for j, on in path:
            score[j] = 0
        return (scaled, score, self.offset - self.solver.getObjectiveValue()), "optimal"


def run(case, rival, seconds, resume=False, max_depth=22, only_reason=None):
    checker = Checker(case)
    cached = np.load(DATA.parent / f"integer-pre-{case}.npz")
    for k, src in enumerate(checker.gates):
        checker.bounds[src] = (array(cached[f"lo{k}"]), array(cached[f"hi{k}"]))
        checker.refresh(src)
    domain = Domain(checker, rival)
    lp = RelaxedProblem(case, rival, domain)
    base = OUT / f"partition-{case}-{rival}"
    deadline = time.monotonic() + seconds
    verified = {}
    stats = {"visited": 0}
    previous = {"open": "new"}
    if resume:
        old = json.loads(base.with_suffix(".json").read_text())
        if (old["case"], old["rival"], old["gates"]) != (case, rival, domain.n):
            raise ValueError("Stored partition does not match this case")
        previous = old["tree"]
        stats["visited"] = old["visited"]
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as archive:
            verified.update({key: archive[key] for key in archive.files})

    def grow(path, previous):
        if "certificate" in previous or time.monotonic() >= deadline:
            return previous
        if "gate" in previous:
            j = previous["gate"]
            for on, name in ((True, "on"), (False, "off")):
                lp.restrict(j, on)
                previous[name] = grow(path + [(j, on)], previous[name])
                lp.restrict(j, on, undo=True)
            return previous
        if only_reason is not None and previous.get("open") != only_reason:
            return previous
        data, status = lp.current(
            path, max(0.01, min(45.0, deadline - time.monotonic()))
        )
        stats["visited"] += 1
        if data is None:
            return {"open": status}
        dual, score, value = data
        if status == "ray":
            # If adding valid phase inequalities to zero gives a strictly
            # negative upper bound, no input satisfies these phase choices.
            empty_upper = domain.replay(dual, path, zero_objective=True)
            if empty_upper < 0:
                key = "leaf_" + str(len(verified))
                verified[key] = dual
                return {
                    "certificate": key,
                    "zero_objective": True,
                    "upper": empty_upper,
                }
            ub = 0
            for scale in (1, 4, 16, 64, 256, 1024, 4096):
                try:
                    candidate = array(dual * scale).reshape(dual.shape)
                    ub = domain.replay(candidate, path)
                except OverflowError:
                    break
                if ub < 0:
                    dual = candidate
                    break
            else:
                return {"open": "uncertified ray"}
            if ub >= 0:
                return {"open": "uncertified ray"}
        else:
            ub = domain.replay(dual, path)
        if len(path) <= 1:
            print("depth", len(path), "LP", value, "integer", ub / Q, flush=True)
        if ub < 0:
            key = "leaf_" + str(len(verified))
            verified[key] = dual
            return {"certificate": key, "upper": ub}
        if len(path) >= max_depth or np.max(score) < 1e-9:
            return {"open": "split limit", "upper": ub}
        j = int(np.argmax(score))
        node = {"gate": j}
        parent_basis = lp.solver.getBasis()
        for on, name in ((True, "on"), (False, "off")):
            lp.restrict(j, on)
            if not on:
                lp.solver.setBasis(parent_basis)
            node[name] = grow(path + [(j, on)], {"open": "budget"})
            lp.restrict(j, on, undo=True)
        return node

    tree = grow([], previous)
    # Keep every existing certificate when resuming. Replacing the superset
    # archive first leaves the old tree replayable if saving is interrupted.
    archive_tmp = base.with_suffix(".tmp.npz")
    np.savez_compressed(archive_tmp, **verified)
    archive_tmp.replace(base.with_suffix(".npz"))
    obj = {
        "case": case,
        "rival": rival,
        "gates": domain.n,
        "visited": stats["visited"],
        "tree": tree,
    }
    tree_tmp = base.with_suffix(".tmp.json")
    tree_tmp.write_text(json.dumps(obj, separators=(",", ":")) + "\n")
    tree_tmp.replace(base.with_suffix(".json"))
    print("visited", stats, "certificates", len(verified), flush=True)


def verify(case, rival, checker=None):
    base = OUT / f"partition-{case}-{rival}"
    obj = json.loads(base.with_suffix(".json").read_text())
    assert obj["case"] == case and obj["rival"] == rival
    if checker is None:
        checker = Checker(case)
        with ThreadPoolExecutor(3) as pool:
            checker.tighten(pool)
    domain = Domain(checker, rival)
    assert domain.n == obj["gates"]
    checked = 0
    pending = 0
    with np.load(str(base) + ".npz", allow_pickle=False) as certs:

        def visit(node, path):
            nonlocal checked, pending
            if "open" in node:
                pending += 1
                return
            if "certificate" in node:
                b = domain.replay(
                    certs[node["certificate"]], path, node.get("zero_objective", False)
                )
                assert b == node["upper"] and b < 0
                checked += 1
                return
            j = node["gate"]
            assert (
                isinstance(j, int)
                and 0 <= j < domain.n
                and j not in {k for k, _ in path}
            )
            visit(node["on"], path + [(j, True)])
            visit(node["off"], path + [(j, False)])

        visit(obj["tree"], [])
    result = {
        "case": case,
        "rival": rival,
        "checked_leaves": checked,
        "unresolved_leaves": pending,
        "complete": pending == 0,
    }
    (OUT / f"partition-{case}-{rival}-replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("rival", type=int)
    p.add_argument("--seconds", type=float, default=100)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue a saved partition through its open leaves",
    )
    p.add_argument("--max-depth", type=int, default=22)
    p.add_argument(
        "--only-reason", help="Resume stored leaves with this recorded open reason"
    )
    args = p.parse_args()
    if args.verify:
        verify(args.case, args.rival)
    else:
        run(
            args.case,
            args.rival,
            args.seconds,
            args.resume,
            args.max_depth,
            args.only_reason,
        )
