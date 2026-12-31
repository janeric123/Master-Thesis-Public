"""
Lemke-Howson Algorithm for n×n Bimatrix Games
==============================================
Based on: Lemke & Howson (1964), and the formulation in
"Skriptum Mathematische Spieltheorie" (Theobald, 2025), Sections 7-8.

The algorithm finds Nash equilibria of a bimatrix game (A, B) by
pivoting along a path in the product graph G1 × G2 of the polytopes
    P = {x ∈ R^m : x ≥ 0,  x^T B ≤ 1^T}
    Q = {y ∈ R^n : A y ≤ 1,  y ≥ 0}
starting from the artificial equilibrium (0, 0) and a chosen missing
label r ∈ {1, ..., m+n}.
"""

import numpy as np
from fractions import Fraction
np.set_printoptions(precision=2)

# ---------------------------------------------------------------------------
# Tableau helper
# ---------------------------------------------------------------------------

def make_tableau(A, B):
    """
    Build the two initial tableaux for the Lemke-Howson pivot steps.

    System 1 (x-system):  B^T x + s = 1   (s = slack for x^T B ≤ 1^T)
    System 2 (y-system):  t + A y  = 1   (t = slack for A y ≤ 1)

    Variables are labeled 1..m (the x_i) and m+1..m+n (the y_j).
    Slacks in the x-system correspond to labels m+1..m+n.
    Slacks in the y-system correspond to labels 1..m.

    Returns
    -------
    tab1 : list of lists of Fraction  — augmented matrix [B^T | I_n | 1]
    tab2 : list of lists of Fraction  — augmented matrix [I_m | A  | 1]
    basis1 : list of int              — basic variable labels for tab1 rows
    basis2 : list of int              — basic variable labels for tab2 rows
    """
    m, n = A.shape
    # tab1: n rows, variables x1..xm (cols 0..m-1), slacks s_{m+1}..s_{m+n} (cols m..m+n-1), rhs col m+n
    tab1 = []
    BT = B.T  # shape n×m
    for j in range(n):
        row = [Fraction(int(BT[j, k])) for k in range(m)]   # B^T cols
        for k in range(n):
            row.append(Fraction(1) if k == j else Fraction(0))  # identity for slacks
        row.append(Fraction(1))  # rhs
        tab1.append(row)
    # basic variables in tab1: slacks s_{m+1}..s_{m+n}  → labels m+1..m+n
    basis1 = list(range(m + 1, m + n + 1))

    # tab2: m rows, variables t_1..t_m (cols 0..m-1), y_{m+1}..y_{m+n} (cols m..m+n-1), rhs col m+n
    tab2 = []
    for i in range(m):
        row = [Fraction(1) if k == i else Fraction(0) for k in range(m)]  # identity for t_i
        for j in range(n):
            row.append(Fraction(int(A[i, j])))   # A cols
        row.append(Fraction(1))  # rhs
        tab2.append(row)
    # basic variables in tab2: t_1..t_m → labels 1..m
    basis2 = list(range(1, m + 1))

    return tab1, tab2, basis1, basis2


def pivot(tableau, basis, entering_label, m):
    """
    Perform a minimum-ratio pivot to bring `entering_label` into the basis.

    Parameters
    ----------
    tableau     : list of lists of Fraction
    basis       : list of int (labels of basic variables, one per row)
    entering_label : int  (label 1..m+n)
    m           : int    (number of strategies of player 1)

    Returns
    -------
    leaving_label : int  (the label that left the basis)
    """
    n_rows = len(tableau)
    n_cols = len(tableau[0])

    # Map label → column index in the tableau
    # Labels 1..m → cols 0..m-1  (x / t variables)
    # Labels m+1..m+n → cols m..m+n-1  (slack / y variables)
    col = entering_label - 1  # direct 0-based index

    # Minimum ratio test (only rows where the pivot column entry > 0)
    min_ratio = None
    pivot_row = None
    for i in range(n_rows):
        entry = tableau[i][col]
        if entry > 0:
            ratio = tableau[i][-1] / entry
            if min_ratio is None or ratio < min_ratio:
                min_ratio = ratio
                pivot_row = i

    if pivot_row is None:
        raise RuntimeError(f"No valid pivot row for entering label {entering_label}. "
                           "The game may be degenerate.")

    leaving_label = basis[pivot_row]

    # Row operations: make pivot element = 1, then eliminate from other rows
    pivot_elem = tableau[pivot_row][col]
    tableau[pivot_row] = [x / pivot_elem for x in tableau[pivot_row]]

    for i in range(n_rows):
        if i != pivot_row:
            factor = tableau[i][col]
            tableau[i] = [tableau[i][k] - factor * tableau[pivot_row][k]
                          for k in range(n_cols)]

    basis[pivot_row] = entering_label
    return leaving_label


def get_labels(basis1, basis2, m, n):
    """Return the set of *non-basic* labels for each tableau (= 'marks' of the corner)."""
    all_labels = set(range(1, m + n + 1))
    nonbasic1 = all_labels - set(basis1)   # labels of x in P
    nonbasic2 = all_labels - set(basis2)   # labels of y in Q
    return nonbasic1, nonbasic2


def extract_solution(tab1, tab2, basis1, basis2, m, n):
    """
    Read off the (unnormalised) solution (x, y) from the tableaux and
    normalise to probability vectors.
    """
    x = [Fraction(0)] * m
    y = [Fraction(0)] * n

    for row_idx, lbl in enumerate(basis1):
        if 1 <= lbl <= m:          # x_lbl is basic
            x[lbl - 1] = tab1[row_idx][-1]

    for row_idx, lbl in enumerate(basis2):
        if m + 1 <= lbl <= m + n:  # y_lbl is basic
            y[lbl - m - 1] = tab2[row_idx][-1]

    # Normalise to probability vectors
    sx = sum(x)
    sy = sum(y)
    if sx == 0 or sy == 0:
        return None   # degenerate / trivial
    x_prob = [xi / sx for xi in x]
    y_prob = [yj / sy for yj in y]
    return x_prob, y_prob


# ---------------------------------------------------------------------------
# Main Lemke-Howson routine
# ---------------------------------------------------------------------------

def lemke_howson(A, B, r=1, verbose=True):
    """
    Run the Lemke-Howson algorithm on the bimatrix game (A, B).

    Parameters
    ----------
    A, B    : numpy arrays of shape (m, n) with integer entries
    r       : int in {1, ..., m+n}, the initial missing label
    verbose : bool, print pivot steps

    Returns
    -------
    (x, y)  : Nash equilibrium as lists of Fraction
    """
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    m, n = A.shape

    # The tableaux use exact integer arithmetic
    if not (np.all(A == np.round(A)) and np.all(B == np.round(B))):
        raise ValueError("A and B must have integer entries.")

    # alpha used to calculate the homotopy t
    alpha = max(A.max(),B.max())-min(A.min(),B.min())+1

    lemke_path = []  # to store the sequence of (x,y) pairs along the path
    t_path = []      # to store the corresponding t values for homotopy

    # Shift entries so all are strictly positive (does not change Nash equilibria)
    shift_A = max(0, 1 - int(A.min()))
    shift_B = max(0, 1 - int(B.min()))
    A = A + shift_A
    B = B + shift_B

    if verbose:
        print(f"Lemke-Howson algorithm  |  {m}×{n} game  |  missing label r={r}")
        print(f"(Shifted A by {shift_A}, B by {shift_B} to ensure positive entries)")
        print("-" * 60)

    tab1, tab2, basis1, basis2 = make_tableau(A, B)

    step = 0

    def print_state(action=""):
        if verbose:
            nb1, nb2 = get_labels(basis1, basis2, m, n)
            print(f"  Step {step:3d} | {action}")
            print(f"          nonbasic(P)={sorted(nb1)}  nonbasic(Q)={sorted(nb2)}")

    print_state("Start: artificial equilibrium (0,0)")

    # Step 1: drop label r from its current location to start the path
    # At (0,0): nonbasic in P = {m+1,..,m+n}, nonbasic in Q = {1,..,m}
    # Label r ∈ {1..m} is nonbasic in Q → bring r into Q (enter y-system)
    # Label r ∈ {m+1..m+n} is nonbasic in P → bring r into P (enter x-system)

    entering = r
    # Decide which tableau to pivot in
    nb1, nb2 = get_labels(basis1, basis2, m, n)

    if entering in nb1:
        current_tableau, current_basis = tab1, basis1
        in_x = True
    else:
        current_tableau, current_basis = tab2, basis2
        in_x = False

    while True:
        step += 1
        leaving = pivot(current_tableau, current_basis, entering, m)
        print_state(f"Enter {entering} → Leave {leaving}  ({'P' if in_x else 'Q'})")
        
        if extract_solution(tab1, tab2, basis1, basis2, m, n) != None:
            x_curr,y_curr = extract_solution(tab1, tab2, basis1, basis2, m, n)
            if verbose: print(f"Strategies used in Step {step} are x={np.array(x_curr, dtype=float)} and y={np.array(y_curr, dtype=float)}!")
            lemke_path.append(([format(float(frac), ".3f") for frac in x_curr], [format(float(frac), ".3f") for frac in y_curr]))
            t_path.append(find_t(A, B, x_curr, y_curr, alpha, r, verbose=verbose))

        nb1, nb2 = get_labels(basis1, basis2, m, n)
        labels_union = nb1 | nb2

        # Termination: union of non-basic labels = {1..m+n} (fully labelled)
        if labels_union == set(range(1, m + n + 1)):
            print_state("✓ Fully labelled — Nash equilibrium found!")
            break

        # The leaving label is now "doubled" — it appears non-basic in both
        # Switch tableau and enter the doubled label
        entering = leaving
        if entering in nb1 and entering in nb2:
            # doubled: pivot in the *other* tableau
            in_x = not in_x
            current_tableau = tab1 if in_x else tab2
            current_basis   = basis1 if in_x else basis2
        elif entering in nb1:
            in_x = True
            current_tableau, current_basis = tab1, basis1
        else:
            in_x = False
            current_tableau, current_basis = tab2, basis2

    sol = extract_solution(tab1, tab2, basis1, basis2, m, n)
    if sol is None:
        if verbose: print("Warning: solution extraction failed (degenerate game?).")
        return None

    x_prob, y_prob = sol
    if verbose:
        print()
        print("Nash Equilibrium:")
        print(f"  x = [{', '.join(str(v) for v in x_prob)}]")
        print(f"  y = [{', '.join(str(v) for v in y_prob)}]")

    # Compute payoffs (using original unshifted matrices)
    A_orig = A - shift_A
    B_orig = B - shift_B
    x_float = np.array([float(v) for v in x_prob])
    y_float = np.array([float(v) for v in y_prob])
    payoff1 = x_float @ A_orig @ y_float
    payoff2 = x_float @ B_orig @ y_float
    if verbose: print(f"  Payoffs: π1 = {payoff1:.4f},  π2 = {payoff2:.4f}")

    return x_prob, y_prob, lemke_path, t_path


# ---------------------------------------------------------------------------
# Verification helper
# ---------------------------------------------------------------------------

def verify_nash(A, B, x, y, tol=1e-9):
    """
    Check the Nash equilibrium conditions:
      - x is a best response to y  (no profitable deviation for player 1)
      - y is a best response to x  (no profitable deviation for player 2)
    """
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    xf = np.array([float(v) for v in x])
    yf = np.array([float(v) for v in y])

    # Player 1: (Ay)_i ≤ x^T A y  for all pure strategies i with x_i = 0
    payoffs1 = A @ yf
    val1 = xf @ payoffs1
         
    # only optimal strategies are played AND Val1 is actually optimal
    ok1 = all(payoffs1[i] <= val1 + tol for i in range(len(xf))) and \
          all(payoffs1[i] >= val1 - tol for i in range(len(xf)) if xf[i] > tol) 
    
    # Player 2: (x^T B)_j ≤ x^T B y  for all pure strategies j with y_j = 0
    payoffs2 = xf @ B
    val2 = xf @ B @ yf
    ok2 = all(payoffs2[j] <= val2 + tol for j in range(len(yf))) and \
          all(payoffs2[j] >= val2 - tol for j in range(len(yf)) if yf[j] > tol)
    
    return ok1 and ok2


# ---------------------------------------------------------------------------
# homotopy function
# ---------------------------------------------------------------------------

def find_t(A, B, x, y, alpha, r, verbose=False):
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    xf = np.array([float(v) for v in x])
    yf = np.array([float(v) for v in y])

    m, n = A.shape


    t=1
    if 1 <= r <= m: #missing label of player 1
        r1 = r-1
        # Player 1: (Ay)_i ≤ x^T A y  for all pure strategies i with x_i = 0
        payoffs1 = A @ yf
        # if xf[r1] > 0: #t boosted strategy is played
        t = 1- (max(payoffs1)-payoffs1[r1]) / alpha
        if verbose: print(f"Strategies used at t={t:.2f} form a Nash equilibrium!")
    else: #missing label of player 2
        r2 = r-m-1
        # Player 2: (x^T B)_j ≤ x^T B y  for all pure strategies j with y_j = 0
        payoffs2 = xf @ B
        # if yf[r2] > 0: #t boosted strategy is played
        t = 1- (max(payoffs2)-payoffs2[r2]) / alpha
        if verbose: print(f"Strategies used at t={t:.2f} form a Nash equilibrium!")

    return t



# ---------------------------------------------------------------------------
# Beispiel: Spiel aus der Masterarbeit mit maximaler Pfadlaenge
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    A = np.array([[37, 74, 40], [19, 99, 16], [74, 54, 46]])
    B = np.array([[80, 18, 83], [45, 32, 39], [48, 19, 85]])
    for r in range(1, 7):
        x, y, path, t = lemke_howson(A, B, r=r, verbose=False)
        senkungen = sum(t[i] < t[i - 1] for i in range(1, len(t)))
        print(f"r={r}: {len(path) - 1} Schritte nach dem Startpunkt, "
              f"{senkungen} Senkungsschritte, "
              f"Nash-Gleichgewicht geprueft: {verify_nash(A, B, x, y)}")
