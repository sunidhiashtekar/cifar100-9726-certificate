"""Check multivariate upper bounds on ReLU outputs in the original ONNX graph."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import json
import time

import numpy as np

from dual_tree import Domain, RelaxedProblem
from integer_bounds import Checker, Q, array
from check_point import ceil_div
from replay import DATA, OUT


@dataclass
class Cut:
    gate: int
    columns: np.ndarray
    coefficients: np.ndarray


class Envelope:
    """The free coordinates are original inputs and uncertain ReLU outputs."""

    def __init__(self, domain):
        self.domain = domain
        ch = domain.checker
        self.ninput = ch.mag[ch.input].size
        self.free = {node: ix for node, ix, _ in domain.rows}
        self.locations = [(node, int(i)) for node, ix, _ in domain.rows for i in ix]
        self.outputs = {src: out for op, src, out, _, _ in ch.layers if op == "Relu"}
        lo, hi = ch.bounds[ch.input]
        self.lo = np.r_[lo, np.zeros(domain.n, dtype=np.int64)]
        self.hi = np.r_[hi, *(ch.bounds[node][1][ix] for node, ix, _ in domain.rows)]
        self.form = lru_cache(maxsize=None)(self._form)

    def _form(self, gate):
        node, i = self.locations[gate]
        ch = self.domain.checker
        seed = np.zeros_like(ch.mag[node])
        seed[i] = Q
        intercept, image, captured = ch.bound(node, seed, "adaptive", free=self.free)
        a = np.zeros_like(self.lo)
        a[: self.ninput] = image
        for src, ix, pos in self.domain.rows:
            if src in captured:
                start = self.ninput + pos
                a[start : start + len(ix)] = captured[src]
        return intercept, a

    def support(self, a):
        ix = np.flatnonzero(a)
        return ceil_div(
            int(a[ix].astype(object) @ np.where(a[ix] >= 0, self.hi[ix], self.lo[ix])),
            Q,
        )

    def intercept(self, cut):
        if not 0 <= cut.gate < self.domain.n:
            raise ValueError("Unknown ReLU")
        ix = cut.columns
        if (
            ix.dtype.kind not in "iu"
            or ix.ndim != 1
            or (ix < 0).any()
            or (ix >= len(self.lo)).any()
            or len(np.unique(ix)) != len(ix)
        ):
            raise ValueError("Invalid columns in the affine cut")
        if cut.coefficients.dtype != np.int64 or cut.coefficients.shape != ix.shape:
            raise ValueError("Invalid cut coefficients")
        k = np.zeros_like(self.lo)
        k[ix] = array(cut.coefficients)
        b, a = self.form(cut.gate)
        # For h=max(0,z), bound both -k*x and z-k*x over the box.
        return max(self.support(-k), b + self.support(array(a - k)))

    def replay(self, dual, path, cuts, intercepts, weights):
        if (
            weights.shape != (len(cuts),)
            or len(intercepts) != len(cuts)
            or weights.dtype != np.int64
            or (weights < 0).any()
        ):
            raise ValueError("Invalid cut multipliers")
        weights = array(weights)
        raw = np.zeros(len(self.lo), dtype=object)
        cost = 0
        for j in np.flatnonzero(weights):
            cut = cuts[j]
            mu = int(weights[j])
            raw[cut.columns] += mu * cut.coefficients.astype(object)
            raw[self.ninput + cut.gate] -= mu * Q
            cost += mu * int(intercepts[j])
        # Floor each coefficient to the replay grid. Its residual is nonnegative,
        # so its error allowance uses the coordinate's upper endpoint.
        quotient, rem = raw // Q, raw % Q
        total = ceil_div(cost * Q + int(rem @ self.hi), Q * Q)
        coef = array(quotient)
        domain = self.domain
        ch = domain.checker
        seeds = {ch.input: coef[: self.ninput]}
        for node, ix, pos in domain.rows:
            chunk = coef[self.ninput + pos : self.ninput + pos + len(ix)]
            if chunk.any():
                out = self.outputs[node]
                v = np.zeros_like(ch.mag[out])
                v[ix] = chunk
                seeds[out] = v
        return total + domain.replay_form(dual, path, domain.target, seeds=seeds)


def pack(cuts):
    return dict(
        gates=np.array([c.gate for c in cuts], dtype=np.int64),
        starts=np.cumsum([0] + [len(c.columns) for c in cuts], dtype=np.int64),
        cols=np.concatenate([c.columns for c in cuts])
        if cuts
        else np.zeros(0, dtype=np.int64),
        coefficients=np.concatenate([c.coefficients for c in cuts])
        if cuts
        else np.zeros(0, dtype=np.int64),
    )


def unpack(data):
    gates, starts, cols, coefs = (
        data[k] for k in ("gates", "starts", "cols", "coefficients")
    )
    if (
        gates.dtype != np.int64
        or starts.dtype != np.int64
        or starts.shape != (len(gates) + 1,)
        or starts[0] != 0
        or starts[-1] != len(cols)
        or np.any(np.diff(starts) < 0)
        or len(cols) != len(coefs)
    ):
        raise ValueError("Invalid sparse cut table")
    return [
        Cut(int(g), cols[a:b], coefs[a:b])
        for g, a, b in zip(gates, starts[:-1], starts[1:])
    ]


def checker_for(case, cached):
    ch = Checker(case)
    if cached:
        with np.load(DATA.parent / f"integer-pre-{case}.npz") as phases:
            for k, node in enumerate(ch.gates):
                ch.bounds[node] = (array(phases[f"lo{k}"]), array(phases[f"hi{k}"]))
                ch.refresh(node)
    else:
        with ThreadPoolExecutor(3) as pool:
            ch.tighten(pool)
    return ch


def save(case, rival, cuts, base_dual, weights, upper):
    path = OUT / f"envelope-{case}-{rival}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        case=case,
        rival=rival,
        base_dual=base_dual,
        weights=weights,
        upper=upper,
        **pack(cuts),
    )
    tmp.replace(path)


def verify(case, rival, checker=None):
    domain = Domain(checker if checker is not None else checker_for(case, False), rival)
    envelope = Envelope(domain)
    with np.load(OUT / f"envelope-{case}-{rival}.npz", allow_pickle=False) as data:
        if str(data["case"]) != case or int(data["rival"]) != rival:
            raise ValueError("Certificate has the wrong property or rival")
        cuts = unpack(data)
        intercepts = [envelope.intercept(c) for c in cuts]
        upper = envelope.replay(
            data["base_dual"], [], cuts, intercepts, data["weights"]
        )
        if upper != int(data["upper"]):
            raise ValueError("Envelope bound failed integer replay")
    result = dict(
        case=case,
        rival=rival,
        cuts=len(cuts),
        full_box_upper_numerator=upper,
        fraction_bits=36,
        excludes_rival=upper < 0,
    )
    (OUT / f"envelope-{case}-{rival}-replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)
    return upper


class Separation:
    def __init__(self, lp):
        self.lp = lp
        self.planes = []
        ninput = lp.nv - lp.n
        self.lower = np.r_[-np.ones(ninput), np.zeros(lp.n)]
        upper = np.ones(lp.nv)
        for j in range(lp.n):
            ix = np.flatnonzero(lp.A[j])
            a = lp.A[j, ix]
            low = np.where(a >= 0, self.lower[ix], upper[ix])
            high = np.where(a >= 0, upper[ix], self.lower[ix])
            cap = lp.c[j] + a @ high
            if cap > 0 and lp.c[j] + a @ low < 0:
                self.planes.append((j, ix, a, low, high, cap))

    def proposals(self, values, scale, limit):
        pool = []
        for j, ix, a, lo, hi, cap in self.planes:
            rank = np.argsort((values[ix] - lo) / (hi - lo), kind="stable")
            amounts = (a * (hi - lo))[rank]
            partial = np.cumsum(amounts)
            end = min(len(rank) - 1, int(partial.searchsorted(cap)))
            select = rank[: end + 1]
            co = a[select].copy()
            co[-1] *= np.clip(
                (cap - (partial[end - 1] if end else 0)) / amounts[end], 0, 1
            )
            columns = ix[select]
            h = self.lp.u[j] * values[len(values) - self.lp.n + j]
            gap = h - co @ (values[columns] - lo[select])
            if gap > 1e-6 and (scale[columns] > 0).all():
                pool.append((gap / self.lp.u[j], j, columns, co))
        pool.sort(key=lambda x: -x[0])
        return [
            Cut(j, cols, array(np.rint(co / scale[cols] * Q)))
            for _, j, cols, co in pool[:limit]
        ]


def add_rows(lp, envelope, cuts, intercepts, center, scale, groups=None, weights=None):
    from scipy.sparse import coo_matrix

    rows = []
    cols = []
    values = []
    rhs = []
    for row, (c, b) in enumerate(zip(cuts, intercepts)):
        k = c.coefficients / Q
        rhs.append(b / Q + k @ center[c.columns])
        rows.extend([row] * len(k) + [row])
        cols.extend([*c.columns, envelope.ninput + c.gate])
        values.extend([*(-k * scale[c.columns]), lp.u[c.gate]])
    mat = coo_matrix((values, (rows, cols)), shape=(len(cuts), lp.nv)).tocsr()
    rhs = np.array(rhs)
    if groups is not None:
        # A weighted sum of valid cuts is valid. A root-optimal dual gives
        # weights that preserve the root objective with fewer LP rows.
        combine = coo_matrix(
            (weights, (groups, np.arange(len(cuts)))),
            shape=(int(groups.max()) + 1, len(cuts)),
        ).tocsr()
        mat = (combine @ mat).tocsr()
        rhs = combine @ rhs
    lp.solver.addRows(
        len(rhs),
        np.full(len(rhs), -lp.hp.kHighsInf),
        rhs,
        mat.nnz,
        mat.indptr,
        mat.indices,
        mat.data,
    )


def discover(case, rival, rounds, per_round, seconds):
    domain = Domain(checker_for(case, True), rival)
    envelope = Envelope(domain)
    lp = RelaxedProblem(case, rival, domain)
    sep = Separation(lp)
    lo, hi = domain.checker.bounds[domain.checker.input]
    center = np.r_[(hi + lo) / (2 * Q), np.zeros(domain.n)]
    scale = np.r_[(hi - lo) / (2 * Q), lp.u]
    cuts = []
    bs = []
    h = lp.solver
    best = None
    deadline = time.monotonic() + seconds
    for iteration in range(rounds + 1):
        if time.monotonic() >= deadline:
            break
        h.setOptionValue(
            "time_limit",
            h.getRunTime() + min(50, max(0.05, deadline - time.monotonic())),
        )
        h.run()
        sol = h.getSolution()
        if h.getModelStatus() != lp.hp.HighsModelStatus.kOptimal:
            print("LP", h.modelStatusToString(h.getModelStatus()), flush=True)
            break
        weights = array(np.rint(np.maximum(0, -np.asarray(sol.row_dual)) * Q))
        base = weights[: 2 * domain.n].reshape(2, domain.n)
        extra = weights[2 * domain.n :]
        upper = envelope.replay(base, [], cuts, bs, extra)
        print(
            "round",
            iteration,
            "active",
            np.count_nonzero(extra),
            "LP",
            lp.offset - h.getObjectiveValue(),
            "checked",
            upper / Q,
            flush=True,
        )
        if best is None or upper < best:
            active = np.flatnonzero(extra)
            save(case, rival, [cuts[j] for j in active], base, extra[active], upper)
            best = upper
        if upper < 0 or iteration == rounds:
            break
        # Keep cuts carrying weight in the current certificate and separate anew.
        unused = np.flatnonzero(extra == 0).astype(np.int32)
        if len(unused):
            h.deleteRows(len(unused), (unused + 2 * domain.n).astype(np.int32))
            keep = np.flatnonzero(extra)
            cuts = [cuts[j] for j in keep]
            bs = [bs[j] for j in keep]
        proposals = sep.proposals(np.array(sol.col_value), scale, per_round)
        if not proposals:
            break
        intercepts = [envelope.intercept(c) for c in proposals]
        add_rows(lp, envelope, proposals, intercepts, center, scale)
        cuts.extend(proposals)
        bs.extend(intercepts)
    if best is None:
        raise ValueError("No root certificate")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("rival", type=int)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--cuts", type=int, default=140)
    p.add_argument("--seconds", type=float, default=200)
    args = p.parse_args()
    if not args.verify:
        discover(args.case, args.rival, args.rounds, args.cuts, args.seconds)
    verify(args.case, args.rival)
