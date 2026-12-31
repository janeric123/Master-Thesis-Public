"""
Savani & von Stengel Hard Bimatrix Game Generator
===================================================
Generates d×d bimatrix games (A, B) for which the Lemke-Howson algorithm
requires exponentially many steps (Omega(phi^(3d/4))).

All three construction variants produce games with IDENTICAL combinatorial
structure (same Gale-evenness labelling, same LH path lengths in theory)
but different payoff matrices.

References:
  Savani & von Stengel (2006), "Hard-to-Solve Bimatrix Games",
  Econometrica 74(2), 397-429.
  Savani (2006), PhD Thesis, LSE.  Appendix A.

=============================================================================
CONSTRUCTION OVERVIEW
=============================================================================

Given 2d points c_1,...,c_{2d} in R^d whose convex hull has the origin in
its interior, the dual cyclic polytope is:

    P' = { z | c_i^T z <= 1,  i = 1,...,2d }

Splitting into C = (c_1,...,c_d)  [first d rows]
          and D = (c_{d+1},...,c_{2d})  [last d rows]:

Step 1 — Compute B:
    r   =  1 - D C^{-1} 1        (vector; 1 = vector of ones)
    B^T = -S D C^{-1}             (S = diag(1/r_i))

Step 2 — Derive A from B via permutation l' (eq. 3.3 of paper):
    l'(k) = k              if k = 1 or k = d
           = k + (-1)^k    if 2 <= k <= d-1
           = k - (-1)^k    if d+1 <= k <= 2d

    A[ l'(i)-1, l'(j+d)-d-1 ] = B[j-1, i-1]   for 1 <= i,j <= d

=============================================================================
THREE VARIANTS
=============================================================================

VARIANT 1 — Standard moment curve  (exact rational arithmetic)
    Points: mu(t_i) - mean,  mu(t) = (t, t^2, ..., t^d)
    t-values: any strictly increasing sequence (default: 1, 2, ..., 2d).
    Any two sequences related by an affine map give identical games.
    Non-affinely-related sequences (e.g. geometric) give different payoffs.
    Works for all even d >= 2.

VARIANT 2 — Trigonometric moment curve
    Points: nu(t_i) = (cos t, sin t, cos 2t, sin 2t, ..., cos(d/2)t, sin(d/2)t)
    t_i = i*pi/d  for i = 1,...,2d.  Sum of all points is exactly zero.
    For d=6: uses the exact integer approximation from thesis Figure A.1
             -> reproduces the published Econometrica 2006 game exactly.
    For d!=6: uses floating-point (note: may have mild numerical issues for
             large d; the combinatorial structure is preserved for small d).
    Works for all even d >= 2.

VARIANT 3 — Standard moment curve with user-supplied t-values
    Same as Variant 1 but with custom strictly-increasing t-values.
    Allows exploration of different polytope 'shapes' while keeping
    the same Gale-evenness combinatorial structure.
    Use with e.g. geometric spacing: t = 1, 2, 4, 8, ..., 2^{2d-1}

Note on 'rotated polytopes':
    Applying any invertible linear transformation T to all 2d points is
    equivalent to a change of coordinates absorbed by C^{-1} in the formula,
    and leaves B (and A) UNCHANGED.  Only the t-value SPACINGS matter.

=============================================================================
USAGE
=============================================================================

    # Standard moment curve (exact), d=4:
    python savani_vonstengel_games.py --d 4

    # Standard moment curve (exact), d=6:
    python savani_vonstengel_games.py --d 6 --variant standard

    # Trigonometric moment curve (exact integers for d=6):
    python savani_vonstengel_games.py --d 6 --variant trig

    # Custom t-values (geometric spacing):
    python savani_vonstengel_games.py --d 4 --variant custom --t 1 2 4 8 16 32 64 128

    # Verify Nash equilibrium:
    python savani_vonstengel_games.py --d 6 --variant trig --verify

    # Compare all three variants side-by-side:
    python savani_vonstengel_games.py --d 4 --compare

    # Export game matrices to a .npz file:
    python savani_vonstengel_games.py --d 6 --variant trig --save game_d6_trig.npz
"""

import argparse
import sys
from fractions import Fraction
from functools import reduce
from math import lcm, gcd, cos, sin, pi
import numpy as np


# ============================================================================
# Exact rational arithmetic helpers
# ============================================================================

def mat_inv_frac(M):
    """Invert a square matrix of Fractions via Gaussian elimination."""
    n = len(M)
    aug = [[M[i][j] for j in range(n)] +
           [Fraction(1 if i == j else 0) for j in range(n)]
           for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if aug[r][col] != 0), None)
        if pivot is None:
            raise ValueError("Matrix C is singular — check your t-values.")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        s = aug[col][col]
        aug[col] = [x / s for x in aug[col]]
        for row in range(n):
            if row != col:
                f = aug[row][col]
                aug[row] = [aug[row][j] - f * aug[col][j] for j in range(2 * n)]
    return [[aug[i][n + j] for j in range(n)] for i in range(n)]


def mat_mul_frac(A, B):
    """Multiply two matrices of Fractions."""
    ra, ca, cb = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(ca)) for j in range(cb)]
            for i in range(ra)]


def frac_to_int_matrix(M):
    """
    Scale a d×d matrix of Fractions to the smallest equivalent integer matrix.
    Returns (M_int as np.ndarray, integer scale factor used).
    """
    d = len(M)
    denoms = [M[i][j].denominator for i in range(d) for j in range(d)]
    sc = reduce(lcm, denoms)
    M_sc = [[int(M[i][j] * sc) for j in range(d)] for i in range(d)]
    g = gcd(*[abs(M_sc[i][j]) for i in range(d) for j in range(d)
              if M_sc[i][j] != 0])
    return np.array([[M_sc[i][j] // g for j in range(d)] for i in range(d)]), sc // g


# ============================================================================
# Step 1 — Point set construction (three variants)
# ============================================================================

def standard_moment_points(d, t_values=None):
    """
    Exact rational points on the centred standard moment curve.
    mu(t) = (t, t^2, ..., t^d), centred by subtracting the mean.

    t_values: list of 2d strictly increasing integers/rationals.
              Default: 1, 2, ..., 2d.
    Returns list of 2d vectors of Fractions.
    """
    n = 2 * d
    if t_values is None:
        t_values = list(range(1, n + 1))
    if len(t_values) != n:
        raise ValueError(f"Need exactly {n} t-values for d={d}.")
    t_values = [Fraction(t) for t in t_values]
    pts = [[t ** (k + 1) for k in range(d)] for t in t_values]
    mean = [Fraction(sum(pts[i][j] for i in range(n)), n) for j in range(d)]
    return [[pts[i][j] - mean[j] for j in range(d)] for i in range(n)]


def trig_points_d6_exact():
    """
    Exact integer approximation of the trigonometric moment curve for d=6.
    Derived from thesis Figure A.1; reproduces the published Econometrica game.

    The 12 points are 6D vectors from three 2D projections:
      coords 1-2: 12-gon approximation of (cos t,  sin t ) at t=i*pi/6
      coords 3-4: hexagon approximation of (cos 2t, sin 2t)
      coords 5-6: square approximation   of (cos 3t, sin 3t)

    The sum of all 12 points is exactly zero (origin strictly interior).
    """
    outer = [(4,1),(3,3),(1,4),(-1,4),(-3,3),(-4,1),
             (-4,-1),(-3,-3),(-1,-4),(1,-4),(3,-3),(4,-1)]
    hexa  = [(4,1),(1,4),(-3,3),(-4,-1),(-1,-4),(3,-3),
             (4,1),(1,4),(-3,3),(-4,-1),(-1,-4),(3,-3)]
    squa  = [(4,1),(-1,4),(-4,-1),(1,-4),(4,1),(-1,4),
             (-4,-1),(1,-4),(4,1),(-1,4),(-4,-1),(1,-4)]
    pts = [list(outer[i]) + list(hexa[i]) + list(squa[i]) for i in range(12)]
    return [[Fraction(x) for x in row] for row in pts]


def trig_points_float(d):
    """
    Floating-point trigonometric moment curve for general even d.

    nu(t) = (cos t, sin t, cos 2t, sin 2t, ..., cos(d/2)t, sin(d/2)t)
    at t_i = i * pi / d  for i = 1, ..., 2d.

    The sum of all points is exactly zero (up to floating-point rounding).
    Returns list of 2d numpy float vectors.
    """
    n = 2 * d
    pts = []
    for i in range(1, n + 1):
        t = i * pi / d
        row = []
        for k in range(1, d // 2 + 1):
            row.extend([cos(k * t), sin(k * t)])
        pts.append(row)
    return np.array(pts, dtype=float)


# ============================================================================
# Step 2 — Build B (two paths: exact Fraction or float numpy)
# ============================================================================

def build_B_exact(pts_frac):
    """
    Compute payoff matrix B from 2d×d Fraction point matrix.
    B^T = -S D C^{-1},  r = 1 - D C^{-1} 1,  S = diag(1/r_i).
    Returns B as a d×d list of Fractions.
    """
    d = len(pts_frac[0])
    C = pts_frac[:d]
    D = pts_frac[d:]
    C_inv = mat_inv_frac(C)
    DC_inv = mat_mul_frac(D, C_inv)
    r = [Fraction(1) - sum(DC_inv[i][j] for j in range(d)) for i in range(d)]
    if any(ri <= 0 for ri in r):
        raise ValueError(
            f"r not all positive: {[float(x) for x in r]}\n"
            "The origin is not inside the dual cyclic polytope. "
            "Check your t-values or point construction.")
    B_T = [[-DC_inv[i][j] / r[i] for j in range(d)] for i in range(d)]
    return [[B_T[j][i] for j in range(d)] for i in range(d)]


def build_B_float(pts_np):
    """
    Compute payoff matrix B from 2d×d numpy float point matrix.
    Returns B as a d×d numpy float array.
    """
    d = pts_np.shape[1]
    C = pts_np[:d]
    D = pts_np[d:]
    C_inv = np.linalg.inv(C)
    DC_inv = D @ C_inv
    r = 1.0 - DC_inv @ np.ones(d)
    if np.any(r <= 0):
        raise ValueError(
            f"r not all positive: {r}\n"
            "The origin is not inside the dual cyclic polytope.")
    B_T = -np.diag(1.0 / r) @ DC_inv
    return B_T.T


# ============================================================================
# Step 3 — Label permutation l' and derive A from B
# ============================================================================

def label_permutation(d):
    """
    Permutation l' of {1,...,2d} from equation (3.3) of the paper.
    Returns list lp where lp[k-1] = l'(k) (1-indexed).
    """
    lp = []
    for k in range(1, 2 * d + 1):
        if k == 1 or k == d:
            lp.append(k)
        elif 2 <= k <= d - 1:
            lp.append(k + (-1) ** k)
        else:
            lp.append(k - (-1) ** k)
    return lp


def build_A_from_B_exact(B_frac, d):
    """
    Derive A from B (Fraction matrices) via equation (A.6):
      A[ l'(i)-1,  l'(j+d)-d-1 ] = B[j-1, i-1]   for 1 <= i,j <= d.
    Returns A as d×d list of Fractions.
    """
    lp = label_permutation(d)
    A = [[Fraction(0)] * d for _ in range(d)]
    for i in range(1, d + 1):
        for j in range(1, d + 1):
            A[lp[i-1] - 1][lp[d+j-1] - d - 1] = B_frac[j-1][i-1]
    return A


def build_A_from_B_float(B_np, d):
    """
    Derive A from B (numpy arrays) via equation (A.6).
    Returns A as d×d numpy float array.
    """
    lp = label_permutation(d)
    A = np.zeros((d, d))
    for i in range(1, d + 1):
        for j in range(1, d + 1):
            A[lp[i-1] - 1][lp[d+j-1] - d - 1] = B_np[j-1, i-1]
    return A


# ============================================================================
# Top-level game generators
# ============================================================================

def generate_standard(d, t_values=None, verbose=True):
    """
    Variant 1: Standard centred moment curve mu(t)=(t,...,t^d).
    Exact rational arithmetic -> integer payoff matrices.

    t_values: list of 2d strictly increasing values (default 1..2d).
    """
    if t_values is None:
        t_values = list(range(1, 2*d + 1))
    pts = standard_moment_points(d, t_values)
    B_frac = build_B_exact(pts)
    A_frac = build_A_from_B_exact(B_frac, d)
    A, sc_A = frac_to_int_matrix(A_frac)
    B, sc_B = frac_to_int_matrix(B_frac)
    if verbose:
        _print_game(A, B, d, "Standard moment curve", t_values=t_values)
    return A, B


def generate_trig(d, verbose=True):
    """
    Variant 2: Trigonometric moment curve nu(t)=(cos t, sin t,...).
    For d=6: exact integer arithmetic (reproduces published Econometrica game).
    For d!=6: floating-point arithmetic.
    """
    if d == 6:
        pts = trig_points_d6_exact()
        B_frac = build_B_exact(pts)
        A_frac = build_A_from_B_exact(B_frac, d)
        A, _ = frac_to_int_matrix(A_frac)
        B, _ = frac_to_int_matrix(B_frac)
        if verbose:
            _print_game(A, B, d, "Trigonometric moment curve (d=6 exact integers)")
        return A, B
    else:
        pts = trig_points_float(d)
        B_np = build_B_float(pts)
        A_np = build_A_from_B_float(B_np, d)
        if verbose:
            _print_game(A_np, B_np, d, "Trigonometric moment curve (float)")
        return A_np, B_np


def generate_custom_t(d, t_values, verbose=True):
    """
    Variant 3: Standard moment curve with user-supplied t-values.
    t_values must be a list of 2d strictly increasing numbers.
    Uses exact rational arithmetic -> integer payoff matrices.
    """
    if len(t_values) != 2 * d:
        raise ValueError(f"Need exactly {2*d} t-values for d={d}, got {len(t_values)}.")
    return generate_standard(d, t_values=t_values, verbose=verbose)


# ============================================================================
# Utilities
# ============================================================================

def _print_game(A, B, d, label, t_values=None):
    phi = (1 + 5**0.5) / 2
    print(f"\n{'='*60}")
    print(f"  {label}  (d = {d})")
    print(f"{'='*60}")
    if t_values is not None:
        tv = [int(t) if float(t) == int(t) else float(t) for t in t_values]
        print(f"  t-values: {tv}")
    print(f"  Longest  LH path (theory): {fib_path_length(d, 'longest')} steps")
    print(f"  Shortest LH path (theory): {fib_path_length(d, 'shortest')} steps")
    print(f"  phi^(3d/2) = {phi**(1.5*d):.1f},  phi^(3d/4) = {phi**(0.75*d):.1f}")
    np.set_printoptions(suppress=True,
                        formatter={'int': lambda x: f"{x:6d}",
                                   'float': lambda x: f"{x:9.4f}"})
    print(f"\nA =\n{np.array(A)}")
    print(f"\nB =\n{np.array(B)}")


def fib_path_length(d, kind='longest'):
    """Fibonacci-based theoretical LH path lengths for even d."""
    if d % 2 != 0:
        return None
    n = d // 2
    sz = max(3 * n + 1, 4)
    f = [0] * sz
    f[0] = 1
    if sz > 1: f[1] = 2
    for i in range(2, sz):
        f[i] = f[i-1] + f[i-2]
    if kind == 'longest':
        return f[3 * n] - 1
    else:
        half = n // 2
        if n % 2 == 0:
            return 2 * f[3 * half] - 2
        else:
            idx = 3 * (half + 1) - 2
            return 2 * f[idx] if idx >= 0 else 2


def find_nash_fullsupport(A, B):
    """
    Find the full-support Nash equilibrium by solving the linear system.
    Works for both integer and float payoff matrices.
    Returns (x, y) as float arrays, or (None, None) on failure.
    """
    d = A.shape[0] if hasattr(A, 'shape') else len(A)
    A_f = np.array(A, dtype=float)
    B_f = np.array(B, dtype=float)
    try:
        M_y = np.vstack([A_f[0] - A_f[i] for i in range(1, d)] + [np.ones((1, d))])
        rhs_y = np.zeros(d); rhs_y[-1] = 1.0
        y = np.linalg.solve(M_y, rhs_y)
        M_x = np.vstack([B_f.T[0] - B_f.T[i] for i in range(1, d)] + [np.ones((1, d))])
        rhs_x = np.zeros(d); rhs_x[-1] = 1.0
        x = np.linalg.solve(M_x, rhs_x)
        if np.all(x > -1e-9) and np.all(y > -1e-9):
            return x, y
        return None, None
    except np.linalg.LinAlgError:
        return None, None


def verify_nash(A, B, x, y, rtol=1e-7):
    """
    Return True if (x, y) is an approximate Nash equilibrium.
    Uses relative tolerance to handle large payoff values correctly.
    """
    A_f, B_f = np.array(A, float), np.array(B, float)
    v1 = x @ A_f @ y
    v2 = x @ B_f @ y
    scale = max(abs(v1), abs(v2), 1.0)
    tol = rtol * scale
    return (np.max(A_f @ y) <= v1 + tol and np.max(B_f.T @ x) <= v2 + tol)


def compare_variants(d):
    """
    Generate and compare all three variants for dimension d.
    """
    print(f"\n{'#'*60}")
    print(f"#  COMPARISON: all variants for d={d}")
    print(f"{'#'*60}")

    # Standard
    A_s, B_s = generate_standard(d, verbose=True)

    # Trig
    A_t, B_t = generate_trig(d, verbose=True)

    # Custom t-values (geometric spacing as a non-trivially different example)
    t_geo = [2**i for i in range(2*d)]
    try:
        A_c, B_c = generate_custom_t(d, t_geo, verbose=True)
        has_custom = True
    except Exception as e:
        print(f"\n  Custom (geometric) variant failed: {e}")
        has_custom = False

    print(f"\n{'='*60}")
    print(f"  SUMMARY: are the games different?")
    print(f"{'='*60}")
    A_s_f = np.array(A_s, float)
    B_s_f = np.array(B_s, float)
    A_t_f = np.array(A_t, float)
    B_t_f = np.array(B_t, float)

    def norm_game(A, B):
        """Normalise A,B to compare up to a common positive scale."""
        AB = np.concatenate([A.flatten(), B.flatten()])
        mx = np.max(np.abs(AB))
        return A / mx, B / mx

    As_n, Bs_n = norm_game(A_s_f, B_s_f)
    At_n, Bt_n = norm_game(A_t_f, B_t_f)
    same_st = (np.allclose(As_n, At_n, atol=1e-4) and
               np.allclose(Bs_n, Bt_n, atol=1e-4))
    print(f"  Standard == Trig?  {same_st}  (should be False)")

    if has_custom:
        A_c_f = np.array(A_c, float)
        B_c_f = np.array(B_c, float)
        Ac_n, Bc_n = norm_game(A_c_f, B_c_f)
        same_sc = (np.allclose(As_n, Ac_n, atol=1e-4) and
                   np.allclose(Bs_n, Bc_n, atol=1e-4))
        same_tc = (np.allclose(At_n, Ac_n, atol=1e-4) and
                   np.allclose(Bt_n, Bc_n, atol=1e-4))
        print(f"  Standard == Custom? {same_sc}  (should be False for geometric t)")
        print(f"  Trig     == Custom? {same_tc}  (should be False)")

    # Verify Nash for each
    print(f"\n  Nash equilibrium verification:")
    for label, Ag, Bg in [("Standard", A_s_f, B_s_f),
                           ("Trig",     A_t_f, B_t_f)]:
        x, y = find_nash_fullsupport(Ag, Bg)
        if x is not None:
            ok = verify_nash(Ag, Bg, x, y)
            print(f"    {label}: x={np.round(x,4)}, y={np.round(y,4)}  valid={ok}")
        else:
            print(f"    {label}: could not find full-support NE")

    if has_custom:
        x, y = find_nash_fullsupport(A_c_f, B_c_f)
        if x is not None:
            ok = verify_nash(A_c_f, B_c_f, x, y)
            print(f"    Custom:   x={np.round(x,4)}, y={np.round(y,4)}  valid={ok}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Savani-von Stengel hard bimatrix game generator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Variants:
  standard   Standard centred moment curve (exact integers, any even d)
  trig       Trigonometric moment curve (exact integers for d=6, float otherwise)
  custom     Standard curve with custom --t values (exact integers)

Examples:
  python savani_vonstengel_games.py --d 6 --variant trig
  python savani_vonstengel_games.py --d 4 --variant custom --t 1 2 4 8 16 32 64 128
  python savani_vonstengel_games.py --d 4 --compare
  python savani_vonstengel_games.py --d 6 --variant trig --verify --save game.npz
        """)
    parser.add_argument("--d", type=int, default=4,
                        help="Dimension d (even integer >= 2, default 4)")
    parser.add_argument("--variant", choices=["standard", "trig", "custom"],
                        default="standard",
                        help="Which moment-curve variant to use (default: standard)")
    parser.add_argument("--t", type=float, nargs="+",
                        help="Custom t-values for --variant custom (need exactly 2d values)")
    parser.add_argument("--verify", action="store_true",
                        help="Find and verify the Nash equilibrium")
    parser.add_argument("--compare", action="store_true",
                        help="Generate and compare all three variants")
    parser.add_argument("--save", type=str, default=None,
                        help="Save A and B to a .npz file")
    args = parser.parse_args()

    d = args.d
    if d < 2 or d % 2 != 0:
        print("Error: d must be a positive even integer >= 2.")
        sys.exit(1)

    if args.compare:
        compare_variants(d)
        return

    # Single game generation
    if args.variant == "standard":
        A, B = generate_standard(d, verbose=True)
    elif args.variant == "trig":
        A, B = generate_trig(d, verbose=True)
    elif args.variant == "custom":
        if args.t is None:
            print("Error: --variant custom requires --t <values>")
            sys.exit(1)
        A, B = generate_custom_t(d, args.t, verbose=True)

    if args.verify:
        A_f = np.array(A, float)
        B_f = np.array(B, float)
        print(f"\nNash equilibrium (full-support):")
        x, y = find_nash_fullsupport(A_f, B_f)
        if x is not None:
            print(f"  x = {np.round(x, 6)}")
            print(f"  y = {np.round(y, 6)}")
            v1 = x @ A_f @ y
            v2 = x @ B_f @ y
            print(f"  Payoffs: player 1 = {v1:.6f}, player 2 = {v2:.6f}")
            ok = verify_nash(A_f, B_f, x, y)
            print(f"  Verified: {ok}")
        else:
            print("  Full-support NE not found (try --variant with different settings).")

    if args.save:
        A_save = np.array(A)
        B_save = np.array(B)
        np.savez(args.save, A=A_save, B=B_save, d=np.array(d),
                 variant=np.array(args.variant))
        print(f"\nSaved to {args.save}  (keys: 'A', 'B', 'd', 'variant')")

    print()


if __name__ == "__main__":
    main()
