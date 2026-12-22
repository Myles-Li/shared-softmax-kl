"""Checks for Sections 17-22. Run with NumPy and assertions enabled."""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import itertools
from math import sqrt, log
from fractions import Fraction
import numpy as np


def balanced_greedy(Q):
    """Signs from target Gram matrix. Resolve an excess in index order."""
    n = len(Q)
    if n < 2 or n % 2:
        raise ValueError("an even number of at least two rows is required")
    B = np.linalg.cholesky(Q)
    s = np.ones(n)
    for i in range(1, n):
        if B[i, :i] @ s[:i] < 0:
            s[i] = -1
    diff = int(s.sum())
    if diff:
        s[np.flatnonzero(s == np.sign(diff))[:abs(diff)//2]] *= -1
    assert s.sum() == 0
    return s


def interpolate(W, s, L, T=1.):
    """Two equiprobable queries. W has target rows only and full row rank."""
    n = len(W)
    if not (s.shape == (n,) and np.all(abs(s) == 1) and s.sum() == 0):
        raise ValueError("expected balanced signs")
    groups = np.stack([s > 0, s < 0], 1).astype(float)
    h = W.T @ np.linalg.solve(W @ W.T, groups)
    return h * (T * sqrt(L) / np.linalg.norm(h, axis=0))


def counts():
    # Exact lattice minima, including k < r and empty groups.
    cases = 0
    for r in range(2, 6):
        for k in range(1, 16):
            m = k % r
            bound = Fraction(m*(r-m), r*k)
            best = None
            for bars in itertools.combinations(range(k+r-1), r-1):
                ends = (-1,)+bars+(k+r-1,)
                sizes = [b-a-1 for a, b in zip(ends, ends[1:])]
                val = Fraction(sum(max(0, n*r-k) for n in sizes), r*k)
                assert sum(sizes) == k and val >= bound
                best = val if best is None else min(best, val)
                cases += 1
            assert best == bound
    return cases


def finite():
    rng = np.random.default_rng(64209)
    trials = 0
    for k in (4, 6, 8, 10):
        V, d = 13*k, 9*k
        L = log(V/k)
        rows = rng.standard_normal((V, d))
        W = rows[:k]
        Q = W @ W.T
        B = np.linalg.cholesky(Q)
        Z = np.tril(B, -1)
        Z = Z + Z.T + np.diag(rng.normal(0, sqrt(2), k))
        H = (Q - d*np.eye(k))/sqrt(d*k)
        w = np.ones(k)/sqrt(k)
        for signs in itertools.product((1, -1), repeat=k):
            if sum(signs) or signs[0] < 0:
                continue
            s = np.array(signs, dtype=float)
            v = s/sqrt(k)
            M = np.stack([s > 0, s < 0], 1).astype(float)
            e = M/sqrt(k/2)
            g = np.diag(e.T @ H @ e)
            assert np.allclose([g.mean()*2, g[0]-g[1]],
                               [w@H@w+v@H@v, 2*w@H@v], atol=1e-12)
            direct = np.trace(M.T @ Z @ M)
            spin = np.trace(Z) + sum(Z[i,j]*(1+s[i]*s[j])
                                    for i in range(k) for j in range(i))
            assert abs(direct-spin) < 1e-10
            # Compare minimum-norm interpolation with a direct rectangular solve.
            h = interpolate(W, s, L)
            h2 = np.linalg.lstsq(W, M, rcond=None)[0]
            h2 *= sqrt(L) / np.linalg.norm(h2, axis=0)
            assert np.max(abs(h-h2)) < 1e-12
            z = rows @ h
            level = sqrt(L) / np.sqrt((k/2)*np.diag(e.T @ np.linalg.solve(Q,e)))
            assert np.max(abs(z[:k]-M*level)) < 1e-11
            # Bound actual fitted KL directly with the assigned branch.
            ex = np.exp(z)
            mix = (ex[:k]/ex.sum(0)).mean(1)
            loss = -np.log(k*mix).mean()
            K = max(1., max(ex[k:].sum(0))/(k*np.exp(1.5*L)))
            upper = np.log1p(2*(1+K)*np.exp(1.5*L-level)).mean()
            assert -1e-13 <= loss <= upper + 1e-12
            trials += 1
    return trials


def diagnostic():
    # A target-only probe, not a KL simulation. No outside rows are generated.
    # Use the Bartlett factor to sample the exact Wishart law without a V by d table.
    rng = np.random.default_rng(79265)
    print("k L seed_index  greedy_mean_g  greedy_abs_difference  fixed_mean_g  max_exponent_over_sqrtL")
    for k, L in ((64,16), (256,64), (1024,256), (1024,4096), (2048,4096)):
        d = round(k*L*(1.5-1/(3*sqrt(L)))**2/2)
        for rep in range(3):
            B = np.tril(rng.standard_normal((k,k)), -1)
            np.fill_diagonal(B, np.sqrt(rng.chisquare(d-np.arange(k))))
            Q = B @ B.T
            s = balanced_greedy(Q)
            H = (Q-d*np.eye(k))/sqrt(d*k)
            def terms(s):
                e = np.stack([s > 0, s < 0], 1).astype(float)/sqrt(k/2)
                return np.diag(e.T @ H @ e)
            g = terms(s)
            fixed = terms(np.arange(k)-(k-1)/2)
            h = interpolate(B, s, L)
            minimum = (B @ h).max(1).min()
            out = g.mean(), abs(g[0]-g[1]), fixed.mean(), (1.5*L-minimum)/sqrt(L)
            print(k, L, rep, *(f"{x:.6f}" for x in out))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    print("lattice cases", counts())
    print("balanced bipartitions up to sign", finite())
    diagnostic()

