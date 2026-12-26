#!/usr/bin/env python3
"""Geometric and algebraic inspector for the dual-certificate subspace W = B^T U B
exported by SAT01's `sat01theta --jam --dump <prefix>`.

Given <prefix>.bin and <prefix>.meta, the script decomposes range(W) = ker(Y) inside
L_A into:
  1. Dead variables (p_i = 0), forced twins (x_i = x_j), and complements (x_i + x_j = 1).
  2. Exact disconnected equation-pair cut certificates (Proposition in Section 6.9 of
     reports/CliqueWrapperAnchoring.tex): pairs of SAT01 equations (e1, e2) whose
     compatible bipartite graph is disconnected, with optional iterated closure.
  3. On factoring instances: leverage-score profiles across variable kinds and bit
     columns (LSB to MSB), the 1D row-(0+1) carry-propagation chain, and hidden
     full-adder 7-clique equations.
  4. Optional L1-minimization sparse integer basis decoding of range(W) modulo A^T.
  5. Optional Lovasz theta vs Schrijver theta' comparison (--compare) showing the
     orthogonal extra directions R*_theta \\ R*_theta' and active edge constraints.

Usage:
  bench/inspect_jam.py <prefix> [--factor-bits B] [--rounds R] [--sparse]
  bench/inspect_jam.py --compare <prefix_theta> <prefix_thetap> [--factor-bits B]
"""
import argparse
import os
import re
import struct
from collections import defaultdict

import numpy as np


def load_dump(prefix):
    """Load <prefix>.bin and <prefix>.meta exported by sat01theta --dump."""
    with open(prefix + ".bin", "rb") as f:
        n, m, d = struct.unpack("<3i", f.read(12))
        gamma, eps = struct.unpack("<2d", f.read(16))
        w = np.frombuffer(f.read(8 * n), dtype="<f8").copy()
        B = np.frombuffer(f.read(8 * n * d), dtype="<f8").reshape((d, n)).T.copy()
        Y = np.frombuffer(f.read(8 * d * d), dtype="<f8").reshape((d, d)).T.copy()
        W = np.frombuffer(f.read(8 * d * d), dtype="<f8").reshape((d, d)).T.copy()
        sdiag = np.frombuffer(f.read(8 * n), dtype="<f8").copy()
        ned = struct.unpack("<i", f.read(4))[0]
        if ned > 0:
            eu = np.frombuffer(f.read(4 * ned), dtype="<i4").copy()
            ev = np.frombuffer(f.read(4 * ned), dtype="<i4").copy()
            eval_u = np.frombuffer(f.read(8 * ned), dtype="<f8").copy()
        else:
            eu = ev = np.array([], dtype=np.int32)
            eval_u = np.array([], dtype=np.float64)
        foes = None
        rem_hdr = f.read(4)
        if len(rem_hdr) == 4:
            nw = struct.unpack("<i", rem_hdr)[0]
            foes = np.zeros((n, n), dtype=bool)
            for i in range(n):
                words = np.frombuffer(f.read(8 * nw), dtype="<u8")
                for widx, wd in enumerate(words):
                    wd = int(wd)
                    while wd:
                        lsb = wd & -wd
                        j = widx * 64 + lsb.bit_length() - 1
                        if j < n:
                            foes[i, j] = True
                        wd ^= lsb

    names = [""] * n
    foe_deg = np.zeros(n, dtype=int)
    equs = []
    with open(prefix + ".meta") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("V "):
                parts = line.split(None, 4)
                idx = int(parts[1])
                foe_deg[idx] = int(parts[3])
                names[idx] = parts[4] if len(parts) > 4 else ""
            elif line.startswith("E "):
                parts = line.split()
                equs.append([int(x) for x in parts[2:]])

    return dict(n=n, m=m, d=d, gamma=gamma, eps=eps, w=w, B=B, Y=Y, W=W, sdiag=sdiag,
                eu=eu, ev=ev, eval_u=eval_u, foes=foes, names=names, foe_deg=foe_deg, equs=equs)


def subspace_dim(vecs, tol=1e-5):
    if vecs.shape[1] == 0:
        return 0, np.zeros((vecs.shape[0], 0))
    U, s, _ = np.linalg.svd(vecs, full_matrices=False)
    k = int((s > tol * max(s[0], 1.0)).sum()) if len(s) else 0
    return k, U[:, :k]


def parse_factor_var(name):
    """Map a factor2sat01 variable name to (kind, bit_column, row)."""
    tok = name.split("|")[0]
    m_x = re.fullmatch(r"x(\d+)", tok)
    if m_x:
        i = int(m_x.group(1))
        return ("x", i, i)
    m_y = re.fullmatch(r"y(\d+)", tok)
    if m_y:
        return ("y", int(m_y.group(1)), -1)
    m_xy = re.fullmatch(r"~?x(\d+)&~?y(\d+)", tok)
    if m_xy:
        i, j = int(m_xy.group(1)), int(m_xy.group(2))
        return ("xy", i + j, i)
    m_sq = re.fullmatch(r"([sq])\((\d+),(\d+)\)", tok)
    if m_sq:
        return (m_sq.group(1), int(m_sq.group(3)), int(m_sq.group(2)))
    m_l = re.match(r"~?[sb]\((\d+),(\d+)\)&", tok)
    if m_l:
        return ("adder", int(m_l.group(2)), int(m_l.group(1)))
    return ("other", -1, -1)


def bipartite_cut_closure(D, Vw, Vy, rounds=1, max_eqs=1500):
    """Exact rank-1 certificates from pairs of equations with disconnected compatible graphs."""
    foes = D["foes"]
    if foes is None:
        return np.zeros((D["d"], 0)), []
    d, B, w, equs = D["d"], D["B"], D["w"], D["equs"]
    Binvz = B / np.sqrt(w)[:, None]
    comp = ~foes
    eq_set = set(tuple(sorted(e)) for e in equs)
    eq_list = [np.array(sorted(e), dtype=np.int32) for e in equs]
    basis = []
    examples = []
    start_new = 0

    for rnd in range(1, rounds + 1):
        new_eqs = []
        n_eq = len(eq_list)
        for e1 in range(start_new, n_eq):
            vs1 = eq_list[e1]
            k1 = len(vs1)
            comp1 = comp[vs1]
            for e2 in range(e1):
                vs2 = eq_list[e2]
                k2 = len(vs2)
                sub = comp1[:, vs2]
                if np.any(sub.all(axis=1)) or np.any(sub.all(axis=0)):
                    continue
                vis1 = [False] * k1
                vis2 = [False] * k2
                comps = []
                for s in range(k1):
                    if vis1[s]:
                        continue
                    S1, S2 = [], []
                    q = [(0, s)]
                    vis1[s] = True
                    while q:
                        side, idx_u = q.pop()
                        if side == 0:
                            S1.append(int(vs1[idx_u]))
                            for v in range(k2):
                                if not vis2[v] and sub[idx_u, v]:
                                    vis2[v] = True
                                    q.append((1, v))
                        else:
                            S2.append(int(vs2[idx_u]))
                            for u2 in range(k1):
                                if not vis1[u2] and sub[u2, idx_u]:
                                    vis1[u2] = True
                                    q.append((0, u2))
                    comps.append((S1, S2))
                for t in range(k2):
                    if not vis2[t]:
                        comps.append(([], [int(vs2[t])]))
                if len(comps) >= 2:
                    for S1, S2 in comps[:-1]:
                        u_d = Binvz[S1].sum(axis=0) - Binvz[S2].sum(axis=0)
                        un = float(np.linalg.norm(u_d))
                        if un < 1e-8:
                            continue
                        v = u_d / un
                        added = False
                        if not basis:
                            basis.append(v)
                            added = True
                        else:
                            P = np.column_stack(basis)
                            rem = v - P @ (P.T @ v)
                            rn = float(np.linalg.norm(rem))
                            if rn >= 1e-5:
                                basis.append(rem / rn)
                                added = True
                        if added:
                            leak = float(np.linalg.norm(Vy.T @ v))
                            examples.append((len(S1) + len(S2), rnd, S1, S2, leak))
                        if rnd < rounds and len(eq_list) + len(new_eqs) < max_eqs:
                            s1_set, s2_set = set(S1), set(S2)
                            for en in (
                                tuple(sorted(s1_set | (set(vs2.tolist()) - s2_set))),
                                tuple(sorted((set(vs1.tolist()) - s1_set) | s2_set)),
                            ):
                                if len(en) >= 2 and en not in eq_set and (added or len(en) <= 6):
                                    eq_set.add(en)
                                    new_eqs.append(np.array(en, dtype=np.int32))
                                    if len(eq_list) + len(new_eqs) >= max_eqs:
                                        break
        start_new = n_eq
        eq_list.extend(new_eqs)
        if not new_eqs:
            break

    Q = np.column_stack(basis) if basis else np.zeros((d, 0))
    return Q, examples


def decode_sparse_basis(D, Vw, M, p):
    """L1-minimization sparse integer basis of range(W) modulo row-span(A)."""
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix, eye, hstack, vstack

    n, m, w, B, names, equs = D["n"], D["m"], D["w"], D["B"], D["names"], D["equs"]
    rW = Vw.shape[1]
    z = np.sqrt(w)
    invz = 1.0 / z
    Cov = M - np.outer(p, p)

    rows_A, cols_A = [], []
    for ei, vs in enumerate(equs):
        for v in vs:
            rows_A.append(v)
            cols_A.append(ei)
    AT = csc_matrix((np.ones(len(rows_A)), (rows_A, cols_A)), shape=(n, m))
    C_W = (B @ Vw) * z[:, None]
    In = eye(n, format="csc")
    C_sp = csc_matrix(C_W)
    A_ub = vstack([hstack([-In, C_sp, AT]), hstack([-In, -C_sp, -AT])], format="csc")
    b_ub = np.zeros(2 * n)
    c_obj = np.concatenate([np.ones(n), np.zeros(rW + m)])
    bounds = [(0, None)] * n + [(None, None)] * (rW + m)

    G_vars = Vw.T @ (B.T * invz[None, :])
    lev = np.sum((B @ Vw) ** 2, axis=1)
    targets = [G_vars[:, i] for i in np.argsort(-lev)[:min(80, n)]] + [np.eye(rW)[:, j] for j in range(rW)]

    found_alpha = []
    identities = []
    for g0 in targets:
        if len(found_alpha) >= rW:
            break
        g = g0.copy()
        if found_alpha:
            P = np.column_stack(found_alpha)
            g = g - P @ (P.T @ g)
        gn = float(np.linalg.norm(g))
        if gn < 1e-3:
            continue
        g /= gn
        A_eq = csc_matrix(np.concatenate([np.zeros(n), g, np.zeros(m)]).reshape(1, -1))
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.array([1.0]),
                      bounds=bounds, method="highs")
        if not res.success:
            continue
        alpha = res.x[n:n + rW]
        lam = res.x[n + rW:]
        cvec = C_W @ alpha + AT @ lam
        mx = float(np.max(np.abs(cvec)))
        nz = np.where(np.abs(cvec) > 0.05 * mx)[0]
        if len(nz) == 0:
            continue
        big = np.abs(cvec[nz])
        sc = float(np.min(big[big > 0.25 * mx]))
        cvec_s = cvec / sc
        c_int = np.round(cvec_s)
        is_int = bool(np.all(np.abs(cvec_s - c_int) < 0.08))
        c_clean = c_int if is_int else cvec_s
        nz_c = np.where(c_clean != 0)[0] if is_int else np.where(np.abs(cvec_s) > 0.05)[0]
        a_dir = alpha / np.linalg.norm(alpha)
        if found_alpha:
            P = np.column_stack(found_alpha)
            a_orth = a_dir - P @ (P.T @ a_dir)
            if np.linalg.norm(a_orth) < 1e-3:
                continue
            found_alpha.append(a_orth / np.linalg.norm(a_orth))
        else:
            found_alpha.append(a_dir)
        var = float(c_clean @ Cov @ c_clean)
        beta = float(c_clean @ p)
        identities.append((len(nz_c), is_int, var, beta, c_clean, nz_c))

    identities.sort(key=lambda x: (not x[1], x[0]))
    return identities


def inspect_one(prefix, factor_bits=None, rounds=1, do_sparse=False):
    D = load_dump(prefix)
    n, m, d = D["n"], D["m"], D["d"]
    w, B, Y, W, names, equs = D["w"], D["B"], D["Y"], D["W"], D["names"], D["equs"]
    invz = 1.0 / np.sqrt(w)

    ey, Uy = np.linalg.eigh(Y)
    ew, Uw = np.linalg.eigh(W)
    scale = D["eps"] / D["gamma"] if D["gamma"] > 0 else 1.0
    ew_sc = ew * scale

    rY = int((ey > 1e-11 * ey[-1]).sum())
    rW = d - rY
    rW_dual = int((ew_sc > 0.5).sum())
    Vw = Uw[:, d - rW:]
    Vy = Uy[:, rW:]
    s_align = np.linalg.svd(Vw.T @ Uy[:, :rW], compute_uv=False)
    min_cos = float(s_align.min()) if len(s_align) else 1.0

    X = B @ Y @ B.T
    M = m * (X * np.outer(invz, invz))
    p = np.diag(M)
    Cov = M - np.outer(p, p)

    print(f"=== {prefix} (n={n}, m={m}, d={d}, rY={rY}, rW={rW}, dual>0.5={rW_dual}, align={min_cos:.6f}) ===")

    # 1. Dead vars, twins, complements inside range(W)
    dead_idx = np.where(p < 1e-4)[0]
    live = np.where(p >= 1e-4)[0]
    ML = M[np.ix_(live, live)]
    pL = p[live]
    diff_var = pL[:, None] + pL[None, :] - 2.0 * ML
    sum1_var = 1.0 - pL[:, None] - pL[None, :] + 2.0 * ML
    iu, ju = np.triu_indices(len(live), 1)
    twins = [(int(live[a]), int(live[b])) for a, b in zip(iu[diff_var[iu, ju] < 1e-4], ju[diff_var[iu, ju] < 1e-4])]
    comps = [(int(live[a]), int(live[b])) for a, b in zip(iu[sum1_var[iu, ju] < 1e-4], ju[sum1_var[iu, ju] < 1e-4])]

    a_e0 = np.zeros(n)
    a_e0[equs[0]] = 1.0

    def proj_dim(cols):
        if not cols:
            return 0
        C = np.column_stack(cols)
        return subspace_dim(Vw.T @ (B.T @ (C * invz[:, None])), tol=1e-4)[0]

    dead_cols = [np.eye(n)[:, i] for i in dead_idx]
    twin_cols = [np.eye(n)[:, i] - np.eye(n)[:, j] for i, j in twins]
    comp_cols = [np.eye(n)[:, i] + np.eye(n)[:, j] - a_e0 for i, j in comps]
    d_dead = proj_dim(dead_cols)
    d_dt = proj_dim(dead_cols + twin_cols)
    d_dtc = proj_dim(dead_cols + twin_cols + comp_cols)
    print(f"  1/2-var span in W: dead={d_dead}/{rW} ({len(dead_idx)} vars), "
          f"+twins={d_dt}/{rW}, +complements={d_dtc}/{rW}")

    # 2. Disconnected equation-pair cuts
    if D["foes"] is not None:
        Q_eq, exs = bipartite_cut_closure(D, Vw, Vy, rounds=rounds)
        s_ov = np.linalg.svd(Vw.T @ Q_eq, compute_uv=False) if Q_eq.shape[1] else np.array([])
        n_match = int((s_ov > 0.99).sum()) if len(s_ov) else 0
        print(f"  Equation-pair cuts (rounds={rounds}): span={Q_eq.shape[1]}/{rW} (cos>0.99: {n_match})")
        for sz, rnd, S1, S2, leak in sorted(exs, key=lambda x: (x[1], x[0]))[:6]:
            s1 = " + ".join(names[i].split("|")[0] for i in S1) or "0"
            s2 = " + ".join(names[j].split("|")[0] for j in S2) or "0"
            print(f"    [r{rnd} sz={sz}] {s1} == {s2}  (leak={leak:.1e})")

    # 3. Factoring tableau structure
    Qw = B @ Vw
    lev = np.sum(Qw ** 2, axis=1)
    if factor_bits is not None:
        by_kind = defaultdict(float)
        by_col = defaultdict(float)
        for i in range(n):
            kind, col, _ = parse_factor_var(names[i])
            by_kind[kind] += lev[i]
            if col >= 0:
                by_col[col] += lev[i]
        print("  Leverage by kind: " + "  ".join(f"{k}:{v:.2f}" for k, v in sorted(by_kind.items(), key=lambda x: -x[1])))
        cols = sorted(by_col)
        print("  Leverage by bit-col: " + " ".join(f"{c}:{by_col[c]:.1f}" for c in cols))

        # Check row-(0+1) carry chain ~b(0,k)&b(1,k)&q(0,k-1) == ~b(1,k+1)&q(0,k)
        nm = {tok: i for i, s in enumerate(names) for tok in s.split("|")}
        chain_cols = []
        for k in range(2, factor_bits - 1):
            t1 = f"~b(0,{k})&b(1,{k})&q(0,{k-1})"
            t2 = f"~b(0,{k+1})&~b(1,{k+1})&q(0,{k})"
            t3 = f"b(0,{k+1})&~b(1,{k+1})&q(0,{k})"
            if t1 in nm and t2 in nm and t3 in nm:
                c = np.zeros(n)
                c[nm[t1]] = 1.0
                c[nm[t2]] = -1.0
                c[nm[t3]] = -1.0
                if float(c @ Cov @ c) < 1e-4 and float(np.linalg.norm(Vw.T @ (B.T @ (c * invz)))) > 1e-3:
                    chain_cols.append(k)
        print(f"  Row-(0+1) carry-chain dims: {len(chain_cols)}  cols={chain_cols}")

    if len(D["eu"]) > 0:
        order = np.argsort(D["eval_u"])
        print(f"  Active Schrijver edges (U_ij < -1e-12): {len(order)}; top 6:")
        for idx_e in order[:6]:
            u_i, v_i, val = int(D["eu"][idx_e]), int(D["ev"][idx_e]), float(D["eval_u"][idx_e])
            print(f"    U_sc={val*scale:+.3f} (M_ij={M[u_i,v_i]:.1e})  {names[u_i].split('|')[0]}  x  {names[v_i].split('|')[0]}")

    if do_sparse and rW > 0:
        ids = decode_sparse_basis(D, Vw, M, p)
        n_int = sum(1 for x in ids if x[1])
        print(f"  Sparse L1 basis ({n_int}/{len(ids)} exact integer):")
        for k, (sz, is_int, var, beta, c_clean, nz_c) in enumerate(ids):
            nz_s = sorted(nz_c, key=lambda i: (-c_clean[i], i))
            terms = [f"{int(round(c_clean[i])):+d}*{names[i].split('|')[0]}" if is_int
                     else f"{c_clean[i]:+.2f}*{names[i].split('|')[0]}" for i in nz_s[:10]]
            more = f" (+{len(nz_s)-10})" if len(nz_s) > 10 else ""
            print(f"    [{k+1:2d}] {'INT' if is_int else 'FLT'} sz={sz:2d} var={var:+.1e} rhs={beta:+.3f}: {' '.join(terms)}{more}")

    return dict(D=D, Qw=Qw, rW=rW, p=p)


def main():
    ap = argparse.ArgumentParser(description="Inspect dual-certificate subspaces from sat01theta --jam --dump")
    ap.add_argument("prefix", nargs="?", help="dump prefix (without .bin/.meta)")
    ap.add_argument("--compare", nargs=2, metavar=("THETA", "THETAP"), help="compare Lovasz theta and Schrijver theta' dumps")
    ap.add_argument("--factor-bits", type=int, default=None, help="bit length of factored number (enables tableau breakdown)")
    ap.add_argument("--rounds", type=int, default=1, help="equation-pair cut closure rounds (default 1)")
    ap.add_argument("--sparse", action="store_true", help="decode sparse integer basis via L1 LP (requires scipy)")
    args = ap.parse_args()

    if args.compare:
        r1 = inspect_one(args.compare[0], args.factor_bits, args.rounds, args.sparse)
        r2 = inspect_one(args.compare[1], args.factor_bits, args.rounds, args.sparse)
        Q1, Q2 = r1["Qw"], r2["Qw"]
        Q2_orth = Q2 - Q1 @ (Q1.T @ Q2)
        U, s, _ = np.linalg.svd(Q2_orth, full_matrices=False)
        n_extra = int((s > 0.3).sum())
        print(f"\n>>> Extra Schrijver directions (rW_theta={r1['rW']} -> rW_theta'={r2['rW']}): {n_extra}")
        print("    top singular values: " + " ".join(f"{v:.3f}" for v in s[:min(len(s), max(n_extra + 4, 6))]))
        if n_extra > 0:
            lev_ex = np.sum(U[:, :n_extra] ** 2, axis=1)
            names = r2["D"]["names"]
            p1, p2 = r1["p"], r2["p"]
            new_dead = [i for i in range(len(p2)) if p2[i] < 1e-4 and p1[i] >= 1e-3]
            if new_dead:
                print(f"    Newly dead under theta': " + ", ".join(f"{names[i].split('|')[0]} ({p1[i]:.3f}->{p2[i]:.1e})" for i in new_dead))
            print("    Top 10 vars in extra Schrijver subspace:")
            for i in np.argsort(-lev_ex)[:10]:
                _, col, _ = parse_factor_var(names[i])
                print(f"      lev_ex={lev_ex[i]:.3f} (col={col:2d}) p_t={p1[i]:.4f} p_t'={p2[i]:.4f}  {names[i][:65]}")
    elif args.prefix:
        inspect_one(args.prefix, args.factor_bits, args.rounds, args.sparse)
    else:
        ap.error("Provide <prefix> or --compare <theta_prefix> <thetap_prefix>")


if __name__ == "__main__":
    main()
