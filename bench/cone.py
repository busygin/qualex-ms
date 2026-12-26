#!/usr/bin/env python3
"""The intersection of the sphere of a SAT01 instance's equation wrapper with the surface
of its standard wrapper, in closed form (reports/CliqueWrapperAnchoring, Section 6.7).

The sphere is Sigma_A = {c + Q p: |p| = rho} of the equation wrapper H_A (jam.py's
equation_jam()), and the standard wrapper H_0 has z_i z_j on the edges and the diagonal
and 0 on the contradictions.  On the sphere x^T H_0 x - 1 is a quadric
p^T M p + 2 g^T p + h; in the eigenvectors V of M (eigenvalues l, u = V^T p, gamma =
V^T g) it equals, for a root sigma of

    F(sigma) = sum_i gamma_i^2/(l_i - sigma) - h - sigma rho^2,

the cone (u - v)^T (diag(l) - sigma I)(u - v) with vertex v_i = gamma_i/(sigma - l_i).
Its generators w_i = xi_i/sqrt(l_i - sigma) (l_i > sigma), eta_i/sqrt(sigma - l_i)
(l_i < sigma), |xi| = |eta| = 1, meet the sphere at v + t w, t a root of
|w|^2 t^2 + 2 v^T w t + |v|^2 - rho^2.  So two unit vectors and a sign give every point
of the intersection, and when |v| < rho the positive root alone gives each point once.

For each instance (after full propagation, runs/sat01/work/<inst>/full, as sat01.py
prepares it) the script reports the roots sigma found in the gaps of the spectrum of
M, the root whose vertex is nearest the centre, the share of random generators that
meet the sphere, and, around the generator of a solution (exact cover search), the
largest error of the formula and the negative part of the intersection points.

Usage: bench/cone.py [--samples 100000] [--seed 1] INSTANCE ...
"""
import argparse
import os

import numpy as np

import jam as J
import sat01 as S


def _bisect(fn, lo, hi, iters=150):
    flo = fn(lo)
    if flo == 0.0:
        return lo
    if fn(hi) == 0.0:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        fm = fn(mid)
        if (flo < 0.0) == (fm < 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _min_vnorm(vnorm, a, b):
    """minimize the strictly convex function vnorm on (a, b) by golden-section search"""
    phi = 0.5 * (np.sqrt(5.0) - 1.0)
    lo, hi = a, b
    x1, x2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
    f1, f2 = vnorm(x1), vnorm(x2)
    for _ in range(100):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = vnorm(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = vnorm(x2)
    return 0.5 * (lo + hi)


def roots(lam, gamma, h, rho):
    """all real cone roots of F(sigma) = sum_i gamma_i^2/(lam_i - sigma) - h - sigma*rho^2.

    Since F'(sigma) = |v(sigma)|^2 - rho^2, an active gap (a, b) can be non-monotone
    and hold up to three roots (with the middle root having |v| < rho).  Each active
    gap is split at the points where |v(sigma)| = rho when min |v| < rho, and the outer
    intervals inside (lam_min, lam_max) are checked too.
    """
    ev_g, g2_g = [], []
    for l, g in zip(lam, gamma):
        if ev_g and abs(l - ev_g[-1]) < 1e-9:
            g2_g[-1] += g * g
        else:
            ev_g.append(float(l))
            g2_g.append(float(g * g))
    ev_g = np.array(ev_g)
    g2_g = np.array(g2_g)
    active = g2_g > 1e-24
    ev_a = ev_g[active]
    g2_a = g2_g[active]
    if len(ev_a) == 0:
        return [], max(0, len(ev_g) - 1), 0

    def F(s):
        return float(np.sum(g2_a / (ev_a - s)) - h - s * rho**2)

    def vnorm(s):
        return float(np.sqrt(np.sum(g2_a / (s - ev_a)**2)))

    out = []
    for a, b in zip(ev_a[:-1], ev_a[1:]):
        da = b - a
        eps = 1e-12
        while a + da * eps > a and F(a + da * eps) >= 0.0:
            eps *= 0.01
        lo = a + da * eps
        eps = 1e-12
        while b - da * eps < b and F(b - da * eps) <= 0.0:
            eps *= 0.01
        hi = b - da * eps
        if not (lo < hi and F(lo) < 0.0 < F(hi)):
            continue
        s_min = _min_vnorm(vnorm, lo, hi)
        if vnorm(s_min) >= rho:
            out.append(_bisect(F, lo, hi))
            continue
        # Non-monotone gap: F'(s) = |v(s)|^2 - rho^2 vanishes at s1 < s_min < s2
        s1 = _bisect(lambda s: vnorm(s) - rho, lo, s_min) if vnorm(lo) > rho else lo
        s2 = _bisect(lambda s: vnorm(s) - rho, s_min, hi) if vnorm(hi) > rho else hi
        F1, F2 = F(s1), F(s2)
        if s1 > lo and F(lo) < 0.0 <= F1:
            out.append(_bisect(F, lo, s1))
        if s2 > s1 and F1 > 0.0 > F2:
            out.append(_bisect(F, s1, s2))
        if hi > s2 and F2 <= 0.0 < F(hi):
            out.append(_bisect(F, s2, hi))

    # Outer intervals inside (ev_g[0], ev_g[-1]), possible when extreme eigenvalues are inactive
    if ev_g[0] < ev_a[0]:
        s_far = ev_a[0] - 1.0
        while vnorm(s_far) > rho:
            s_far -= 2.0 * (ev_a[0] - s_far)
        sL = _bisect(lambda s: vnorm(s) - rho, s_far, ev_a[0] - 1e-12 * max(1.0, abs(ev_a[0])))
        if F(sL) <= 0.0:
            lo = min(s_far, ev_g[0])
            while F(lo) <= 0.0:
                lo -= 2.0 * max(1.0, abs(lo))
            for cand in (_bisect(F, lo, sL), _bisect(F, sL, ev_a[0] - 1e-12 * max(1.0, abs(ev_a[0])))):
                if ev_g[0] < cand < ev_g[-1]:
                    out.append(cand)
    if ev_g[-1] > ev_a[-1]:
        s_far = ev_a[-1] + 1.0
        while vnorm(s_far) > rho:
            s_far += 2.0 * (s_far - ev_a[-1])
        sR = _bisect(lambda s: vnorm(s) - rho, ev_a[-1] + 1e-12 * max(1.0, abs(ev_a[-1])), s_far)
        if F(sR) >= 0.0:
            hi = max(s_far, ev_g[-1])
            while F(hi) >= 0.0:
                hi += 2.0 * max(1.0, abs(hi))
            for cand in (_bisect(F, ev_a[-1] + 1e-12 * max(1.0, abs(ev_a[-1])), sR), _bisect(F, sR, hi)):
                if ev_g[0] < cand < ev_g[-1]:
                    out.append(cand)

    # Filter out any root coinciding numerically with an inactive eigenvalue
    out = sorted(s for s in out if np.min(np.abs(ev_g - s)) > 1e-11)
    return out, len(ev_g) - 1, max(0, len(ev_a) - 1)


def generators(a, xi, eta):
    """the generators w of the cone for the unit vectors xi (on l > sigma) and eta
    (on l < sigma), one per column"""
    P, N = a > 0, a < 0
    w = np.zeros((len(a), xi.shape[1]))
    w[P] = xi / np.sqrt(a[P])[:, None]
    w[N] = eta / np.sqrt(-a[N])[:, None]
    return w


def meet(v, w, rho):
    """the points v + t w on the sphere |u| = rho, both roots, for the columns of w that
    meet it"""
    B, A2, C = v @ w, (w * w).sum(0), v @ v - rho**2
    disc = B * B - A2 * C
    ok = disc >= 0
    pts = [v[:, None] + ((-B[ok] + sg * np.sqrt(disc[ok])) / A2[ok]) * w[:, ok] for sg in (1, -1)]
    return np.hstack(pts), ok


def unit(rng, k, n):
    x = rng.standard_normal((k, n))
    return x / np.linalg.norm(x, axis=0)


def main():
    ap = argparse.ArgumentParser(description="the sphere of H_A and the surface of H_0 in closed form")
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--samples", type=int, default=100000, help="random generators tried")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    for inst in args.instances:
        rng = np.random.default_rng(args.seed)
        base = os.path.join(S.RUNS, "work", inst, "full", inst)
        adj, w, equ = S.load(base)
        n, m = len(w), len(equ)
        z = np.sqrt(w)
        c, rho, Q, _ = J.equation_jam(w, equ)
        k = Q.shape[1]
        H0 = np.outer(z, z) * (adj | np.eye(n, dtype=bool))
        lam, V = np.linalg.eigh(Q.T @ H0 @ Q)
        gamma = V.T @ (Q.T @ H0 @ c)
        h = c @ H0 @ c - 1.0
        rs, gaps, active_gaps = roots(lam, gamma, h, rho)
        print("%s: n=%d m=%d, the sphere has %d directions, rho=%.4g; F has %d roots in %d active gaps (%d total)"
              % (inst, n, m, k, rho, len(rs), active_gaps, gaps))
        if not rs:
            continue
        def vertex(s):
            return np.where(np.abs(gamma) > 1e-12, gamma / (s - lam), 0.0)
        sigma = min(rs, key=lambda s: np.linalg.norm(vertex(s)))
        v = vertex(sigma)
        a = lam - sigma
        P, N = a > 0, a < 0
        print("  vertex nearest the centre: sigma=%.6g, |v|/rho=%.4f, %d directions above sigma, %d below;"
              " %d roots with the vertex inside the ball"
              % (sigma, np.linalg.norm(v) / rho, P.sum(), N.sum(),
                 sum(np.linalg.norm(vertex(s)) < rho for s in rs)))
        hit = 0
        for b0 in range(0, args.samples, 10000):
            nb = min(10000, args.samples - b0)
            _, ok = meet(v, generators(a, unit(rng, P.sum(), nb), unit(rng, N.sum(), nb)), rho)
            hit += ok.sum()
        print("  random generators meeting the sphere: %d of %d" % (hit, args.samples))

        sols, _ = S.solutions(adj, equ, 1)
        if not sols:
            continue
        K = sols[0]
        xs = np.zeros(n)
        xs[K] = z[K] / m
        u = V.T @ (Q.T @ (xs - c))
        d = u - v
        sp, sn = np.linalg.norm(np.sqrt(a[P]) * d[P]), np.linalg.norm(np.sqrt(-a[N]) * d[N])
        print("  a solution (%d variables): |u|/rho=%.9f, x^T H_0 x=%.9f, on the cone: %.9g = %.9g"
              % (len(K), np.linalg.norm(u) / rho, xs @ H0 @ xs, sp, sn))
        xi0, eta0 = np.sqrt(a[P]) * d[P] / sp, np.sqrt(-a[N]) * d[N] / sn
        pts, _ = meet(v, generators(a, xi0[:, None], eta0[:, None]), rho)
        d_sol, d_other = sorted(np.linalg.norm(pts - u[:, None], axis=0))
        print("  its generator meets the sphere at the solution (distance %.1e) and %.4g rho from it"
              % (d_sol, d_other / rho))
        for eps in (1e-3, 1e-2, 1e-1):
            xi = xi0[:, None] + eps * rng.standard_normal((P.sum(), 1000))
            eta = eta0[:, None] + eps * rng.standard_normal((N.sum(), 1000))
            pts, ok = meet(v, generators(a, xi / np.linalg.norm(xi, axis=0), eta / np.linalg.norm(eta, axis=0)), rho)
            if not ok.any():
                print("  generators perturbed by %.0e: none of 1000 meets the sphere" % eps)
                continue
            X = c[:, None] + Q @ (V @ pts)
            err = max(np.abs((pts * pts).sum(0) / rho**2 - 1).max(),
                      np.abs(np.einsum("ij,ij->j", X, H0 @ X) - 1).max(), np.abs(z @ X - 1).max())
            neg = np.median(-np.minimum(X, 0).sum(0) / np.abs(X).sum(0))
            print("  generators perturbed by %.0e: %d of 1000 meet the sphere, largest error %.1e,"
                  " median negative share of the l1 mass %.3f" % (eps, ok.sum(), err, neg))


if __name__ == "__main__":
    main()
