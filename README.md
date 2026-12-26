  QUALEX-MS: QUick ALmost EXact maximum weight clique solver
             based on a generalized Motzkin-Straus formulation,
             ver 1.2

  Copyright (c) Stanislav Busygin, 2000-2009. All rights reserved.


1. INTRODUCTION

This software is to solve maximum weight clique/independent set problem.
It is well-known that this problem is NP-hard, so an exact efficient
algorithm for it probably does not exist. However, QUALEX-MS has shown
the ability to solve this problem exactly in many cases, including
test instances considered hard for all existing algorithms. Complexity
of the routine is O(n^3), where n is the number of graph vertices.

The algorithm uses a trust region technique for a generalization
of the Motzkin-Straus formulation for maximum clique problem. The
generalization allows to consider vertex weights. The RAM requirement is
mainly determined by the eigendecomposition of an nxn double precision
matrix (DSYEVR of LAPACK, or syevd of cuSOLVER on the GPU). That is,
the available memory should be enough for, at least, two nxn double
matrices.

This software is distributed under GNU General Public License, ver. 3.


2. USAGE

QUALEX-MS uses linear algebraic routines from BLAS and LAPACK. In the
GNU environment type

make            for the solver on the CPU with OpenBLAS (the default),
make BLAS=mkl   for the same with Intel MKL (from MKLROOT, see Makefile),
make GPU=1      for the solver on the GPU (cuSOLVER and cuBLAS; needs the
                CUDA toolkit), which takes a CBLAS from BLAS as well.

The solver is a command line front end (main.cc) to a library, lib/,
which make builds as libqms.a in build/<cpu|gpu>-<openblas|mkl>; other
programs can link it (see lib/Makefile).

To use the solver, issue the command:

qualex-ms [flags] <dimacs_binary_file> [-w<weights_file>]

Flags:

+c: looking for maximum clique (default)

-c: looking for maximum independent set

+1: vertex numbers in solution file go from 1

-1: vertex numbers in solution file go from 0 (default)

weights_file: a text file for list of vertex weights (reals >= 1.0)

An obtained solution will be stored in a corresponding .sol file.
For example, you can find the maximum clique of an instance coded in
probe.clq.b file by the command

qualex-ms probe.clq.b

File probe.sol will be created to store the result.

File probe.w contains a sample list of weights for this instance,
so the command

qualex-ms probe.clq.b -wprobe.w

will take into accout the given weights.


3. SELECTION OF THE TRUST REGION MULTIPLIER

The trust region stage searches stationary points of

  max x^T A_G^(w) x   s.t.  z^T x = 1,  x^T x <= r^2,

each of which is indexed by the multiplier mu of the ball constraint.  On the
branch mu > lambda_max, where lambda_max is the largest eigenvalue of the
projected matrix, the stationary point is

  x(mu) = z/W(V) + (mu I - hatA)^{-1} hatb,

so that branch is a one-parameter homotopy running from the plain vertex
weight vector (mu -> infinity, where NBIW just reproduces the greedy solution
already in hand) to the leading eigenvector (mu -> lambda_max).  What NBIW
makes of x(mu) is a piecewise constant function of mu with many pieces, so
which mu one picks matters a great deal.

Up to version 1.2 a single point of that homotopy was used, at the radius
Proposition 7 of the paper assigns to the indicator of a clique one minimum
weight vertex heavier than the greedy one.  A stationary point of the relaxed
program is not a clique indicator, though, so that radius fixes the scale
rather than the point.  It is now used as an anchor for a geometric scan of
radii around it (see try_outer_ladder in lib/qualex.cc).

Each sampled multiplier is scored by the weight of the clique NBIW builds from
it, and the best scoring ones are then handed to Meta-NBIW (Algorithm 3 of the
paper, NBIW restarted from every vertex), which is far more thorough and
correspondingly more expensive.  This is where the choice of mu earns its
keep: only a couple of multipliers can be afforded at that price.

Separately, the endpoints of that homotopy are worth visiting in their own
right.  As mu approaches an eigenvalue the stationary point runs off along the
corresponding eigenvector, so the eigenvector directions are the ends of the
intervals the scan samples but never reaches.  The method already built such
candidates for the clusters whose linear form vanishes, where they are genuine
stationary points; they are now built for every cluster, by deleting the linear
form on the cluster in question, and over the whole spectrum rather than down
to w_min/2 (see try_eigendir_points in lib/qualex.cc).

These environment variables reproduce the ablations:

QMS_PERTURB=<eta>    experimental: perturb the free entries of the clique
                     wrapper, i.e. the matrix entries on non-adjacent vertex
                     pairs, by -eta*U[0,1]*sqrt(w_i*w_j).  Off by default.  Any
                     value <= 0 there leaves the theory intact, so a perturbed
                     run is still exact when it reports an optimum; different
                     wrappers expose different cliques, so the use of this is
                     to run several and keep the best.  Keep eta small, around
                     0.01: larger values lose more than they gain.  See the
                     comment on perturb_wrapper() in lib/wrapper.cc
QMS_PMODE=unif       make that perturbation uniform instead of random, which is
                     provably a no-op -- a control for checking the above
QMS_SEED=<s>         seed selecting the wrapper, so a run reproduces
QMS_ANCHOR=<theta>   experimental: anchor the wrapper on the best clique Q so
                     far, lowering the entries on the non-edges between Q and
                     the vertices outside it until Q meets the hypothesis of
                     Theorem 8 exactly (theta=1; theta<1 goes that fraction of
                     the way).  Anchored on the greedy clique it loses; use it
                     with QMS_ANCHOR_WARM, where it cannot, and where it works
                     as a local exchange around Q.  Off by default.  See the
                     comment on anchor_wrapper() in lib/wrapper.cc
QMS_ANCHOR_WARM      keep the first pass on the standard wrapper and apply
                     QMS_ANCHOR, QMS_PERTURB and QMS_ICE from the second pass on
QMS_ANCHOR_PASSES=<k>
                     anchored passes, each on the clique the previous one
                     found, stopping at the first that finds nothing better
                     (default 1)
QMS_ANCHOR_SHUFFLE=<s>
                     control: deal the anchoring corrections out to the
                     outside vertices in a random order, so that Theorem 8 is
                     no longer met (at custom QMS_ANCHOR_LEVEL, shuffles the
                     relative entries t_i to preserve proper wrapper bounds)
QMS_ANCHOR_LEVEL=<mode>
                     experimental: choose the Theorem 8 anchoring level
                     gamma = W(Q) - C > 0 in anchor_wrapper() (default "max":
                     gamma = max miss_i, C = min C_i, keeping h_ij <= 0).
                     "nn" (or "min") sets gamma = min miss_i, giving a 100%
                     nonnegative proper wrapper (0 <= h_ij < z_i z_j, mu* >= 0)
                     gauge-equivalent to scaling up V x V non-edge penalties
                     relative to Q x V; "nn<f>" scales that gamma by f (e.g.
                     nn0.5, nn2); "harm" uses the weight-weighted harmonic mean
                     of miss_i (min ||H - H_0||_F); "p<K>" uses the K-th
                     percentile of miss_i.  Off (default "max") unless set
QMS_ANCHOR_VV=<alpha>
                     experimental: after anchor_wrapper(), add the Schur-
                     complement negative correction -(alpha/W(Q)) * max(0,
                     (B B^T)_ij) on non-edges outside Q (B the V x Q anchor
                     block), keeping Theorem 8 exact.  Off by default
QMS_DEFECT=<eta>     experimental: stationary-point defect penalty (Strategy
                     3): run Pass 0 on the standard wrapper, take its top-
                     ranked stationary point x, set q_i = max(0, x_i)/w_i
                     normalized to max q_i = 1, and lower non-edges on Pass 1+
                     by -eta * q_i * q_j * z_i * z_j (zero extra eigendecomps).
                     Off by default
QMS_DEFECT_VV        when combined with QMS_ANCHOR, apply QMS_DEFECT after
                     anchoring on outside-outside non-edges only, preserving
                     exact Theorem 8 (otherwise applied before re-anchoring)
QMS_DEFECT_PASSES=<k>
                     number of defect-penalized passes after Pass 0 (default 1)
QMS_DEFECT_ACCUM     accumulate defect penalties across passes (cutting-plane
                     loop) instead of rebuilding from the last pass alone
QMS_DEFECT_SHUFFLE=<s>
                     control: shuffle the relative defect penalties across
                     eligible non-edges in a random order
QMS_ICE=lovasz|spread
                     experimental: one line-searched step of lambda_max
                     minimization, after the anchoring if QMS_ANCHOR is set --
                     literally towards the Lovasz theta function (lovasz, which
                     also works on the plain wrapper), or on the projected
                     matrix within the anchoring's freedom (spread).  See the
                     comment on ice_step() in lib/wrapper.cc
QMS_ICE_SHUFFLE=<s>  control: deal the entries of the lovasz step out to the
                     non-edges in a random order
QMS_STATS            print the eigenvalue cluster census to stderr, which is
                     what says whether a wrapper activated anything, and the
                     ANCHOR, THM8, PASS and ICE lines of the experiments above
QMS_NO_EIGDIR        take eigenvector directions only from the clusters whose
                     linear form vanishes, as before, instead of from all of them
QMS_META_N=<k>       hand the k best scoring multipliers to Meta-NBIW
                     (default 2, and 0 with QMS_TARGET; 0 switches the stage
                     off, which restores the original running time but keeps
                     only a small part of the gain -- see benchmarks.md)
QMS_META_STARTS=<p>  restrict Meta-NBIW to the p percent of vertices the
                     stationary point rates highest (default 0, meaning all)
QMS_META_FULL=<f>    run full (100% start) Meta-NBIW on the first f selected
                     candidates and QMS_META_STARTS percent on the rest
                     (default 0)
QMS_META_COS=<tau>   experimental: switch MuRank to a per-source pool of
                     L2-normalized appealing vectors and require signed
                     pairwise cosine <= tau among selected candidates (default
                     1.0, off; see MuRank in lib/qualex.cc)
QMS_META_TOP=<k>     experimental: exploit-then-explore selection -- take the
                     first k candidates purely by NBIW weight (rejecting only
                     exact vector duplicates) before applying QMS_META_COS to
                     the remaining QMS_META_N - k slots (default 0)
QMS_META_EIGDIR      experimental: offer try_eigendir_points() vectors to
                     MuRank as well, unlocking Meta-NBIW on regular and
                     highly degenerate graphs where active_clusters is empty
                     or weak (off by default)
QMS_META_STRAT       experimental: reserve one slot per non-empty candidate
                     source family (outer, interior, Theorem 8, eigdir) before
                     filling remaining diverse slots by weight (off by default)
QMS_META_ORDER=nw    experimental: rank partial Meta-NBIW starting vertices by
                     neighborhood weight instead of x (default: x)
QMS_NO_LADDER        use only the single Proposition 7 radius, as before
QMS_NO_THM8          drop the multipliers predicted by Theorem 8
QMS_DR=<iters>       experimental: drive the corners of each degenerate
                     cluster's sphere of stationary points towards
                     nonnegativity by at most iters Douglas-Rachford steps
                     before MIN (see try_dr_points in lib/qualex.cc and
                     lib/dr.cc).  Off by default
QMS_DR_STARTS=<k>    at most k of a cluster's corners for QMS_DR
QMS_DR_CONCUR        run QMS_DR in the symmetric product space of the sphere,
                     the set of the projection and the caller's surfaces
                     (DRTargets of lib/dr.h) instead of between the sphere
                     with the surfaces and the set of the projection
QMS_TARGET=<w>       experimental: the weight of the clique sought, when it is
                     known; the stationary points are then taken at the radius
                     Proposition 7 assigns to a clique of weight w, with the
                     method of version 1.2 (the global maximiser, the interval
                     minima and roots, the corners of the degenerate clusters,
                     all with positive multipliers rather than down to w_min/2)
                     and none of the scans added since; QMS_META_N adds the
                     Meta-NBIW stage on the best of those multipliers

See benchmarks.md for the resulting DIMACS, weighted-instance and uniform random
graph figures; tools/random_graphs.py generates the random graphs, and
bench/README.md describes the tooling that runs and compares the experiments.


4. What is new?

version 1.1:
- the preliminary greedy heuristic is now MIN starting n times
(i.e. from each vertex);
- the quadratic programming formulation is scaled by square roots
of the vertex weights.

version 1.1.1:
- minor code optimization for the degenerative case.

version 1.1.2:
- an empty graph bug fixed.

version 1.2:
- code redesigned to improve readability;
- bool_vector is now 64-bit compliant;
- a new parameter allows numbering of vertices from 1 (not 0) in solution files;
- Windows executable is recompiled with newest MinGW gcc and LAPACK 3.1.1.

unreleased:
- the dense linear algebra has two backends: LAPACK and CBLAS on the CPU, the
default (OpenBLAS, or Intel MKL with make BLAS=mkl), and cuSOLVER/cuBLAS on
the GPU (make GPU=1);
- the solver is split into a library (lib/) and a command line front end, so
that other programs, such as the SAT01 solver, can use MIN and the spectral
stages;
- the trust region radius is scanned rather than fixed, and the best scoring
multipliers are refined by Meta-NBIW (see section 3).
