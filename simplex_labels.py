"""
simplex_labels.py
=================
Visualise the Lemke-Howson best-reply label regions of a 3×3 bimatrix game
(A, B) as two labelled 2-simplices.

Labelling convention  (n = m = 3  →  6 labels total)
------------------------------------------------------
Labels 1, 2, 3   — Player 1's pure strategies
Labels 4, 5, 6   — Player 2's pure strategies  (= j + n,  j = 1,2,3)

Player 1's simplex  Δ_p  (P1's own mixed-strategy space):
  A point p ∈ Δ_p receives label
    i   ∈ {1,2,3}  if  p_i = 0          (P1 not using strategy i)
    n+j ∈ {4,5,6}  if  col j of B is P2's best reply to p
                        (i.e. (p @ B)_j = max_k (p @ B)_k)

  → Interior 2-D regions carry a single label from {4,5,6}.
  → Each outer edge carries the label of the zero component of p:
      left  edge  (1,0,0)↔(0,0,1)  : p_2 = 0  → label 2
      right edge  (0,1,0)↔(0,0,1)  : p_1 = 0  → label 1
      bottom edge (1,0,0)↔(0,1,0)  : p_3 = 0  → label 3

Player 2's simplex  Δ_q  (P2's own mixed-strategy space):
  A point q ∈ Δ_q receives label
    n+j ∈ {4,5,6}  if  q_j = 0          (P2 not using strategy j)
    i   ∈ {1,2,3}  if  row i of A is P1's best reply to q
                        (i.e. (A @ q)_i = max_k (A @ q)_k)

  → Interior 2-D regions carry a single label from {1,2,3}.
  → Each outer edge carries the label of the zero component of q:
      left  edge  (1,0,0)↔(0,0,1)  : q_2 = 0  → label 5
      right edge  (0,1,0)↔(0,0,1)  : q_1 = 0  → label 4
      bottom edge (1,0,0)↔(0,1,0)  : q_3 = 0  → label 6

Public API
----------
plot_labeled_simplices(A, B, ...)  →  fig, (ax1, ax2)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from scipy.spatial import ConvexHull


# ─────────────────────────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────────────────────────

def _corners():
    """
    Equilateral-triangle corners (Cartesian).
      index 0  →  e1 = (1,0,0)  bottom-left
      index 1  →  e2 = (0,1,0)  bottom-right
      index 2  →  e3 = (0,0,1)  top
    """
    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [0.5, np.sqrt(3) / 2],
    ])


def _bary_to_cart(bary, C=None):
    if C is None:
        C = _corners()
    return np.asarray(bary, dtype=float) @ C


def _make_grid(n=400):
    rows = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            rows.append([i / n, j / n, (n - i - j) / n])
    bary = np.array(rows)
    return bary, _bary_to_cart(bary)


# ─────────────────────────────────────────────────────────────────
# Label computation
# ─────────────────────────────────────────────────────────────────

def _labels_p1_simplex(p_grid, B, n, m, tol=1e-9):
    """
    Full LH label sets for each point p in P1's simplex (Δ_p).
    Labels come from:
      • n+j  if (p @ B)_j is maximal  (P2's best reply)
      • i    if p_i = 0               (P1 not using strategy i)
    """
    payoffs = p_grid @ B                         # (N, m)
    maxv = payoffs.max(axis=1, keepdims=True)
    best = payoffs >= maxv - tol                  # (N, m) bool
    zero = p_grid < tol                           # (N, n) bool

    result = []
    for i in range(len(p_grid)):
        lbl = set()
        lbl.update(np.where(best[i])[0] + n + 1) # P2 labels n+1..n+m
        lbl.update(np.where(zero[i])[0] + 1)     # P1 labels 1..n
        result.append(frozenset(lbl))
    return result


def _labels_p2_simplex(q_grid, A, n, m, tol=1e-9):
    """
    Full LH label sets for each point q in P2's simplex (Δ_q).
    Labels come from:
      • i    if (A @ q)_i is maximal  (P1's best reply)
      • n+j  if q_j = 0               (P2 not using strategy j)
    """
    payoffs = (A @ q_grid.T).T                   # (N, n)
    maxv = payoffs.max(axis=1, keepdims=True)
    best = payoffs >= maxv - tol                  # (N, n) bool
    zero = q_grid < tol                           # (N, m) bool

    result = []
    for i in range(len(q_grid)):
        lbl = set()
        lbl.update(np.where(best[i])[0] + 1)     # P1 labels 1..n
        lbl.update(np.where(zero[i])[0] + n + 1) # P2 labels n+1..n+m
        result.append(frozenset(lbl))
    return result


# ─────────────────────────────────────────────────────────────────
# Region extraction
# ─────────────────────────────────────────────────────────────────

def _group_by_label(cart, labels):
    from collections import defaultdict
    groups = defaultdict(list)
    for pt, lbl in zip(cart, labels):
        groups[lbl].append(pt)
    return {k: np.array(v) for k, v in groups.items()}


def _hull_polygon(pts):
    if len(pts) < 3:
        return None
    try:
        hull = ConvexHull(pts)
        return pts[hull.vertices]
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────
# Colours
# ─────────────────────────────────────────────────────────────────

_REGION_COLORS = {
    1: "#AED6F1",   # blue    – P1 strategy 1
    2: "#A9DFBF",   # green   – P1 strategy 2
    3: "#F9E79F",   # yellow  – P1 strategy 3
    4: "#F1948A",   # salmon  – P2 strategy 1
    5: "#D7BDE2",   # purple  – P2 strategy 2
    6: "#FAD7A0",   # orange  – P2 strategy 3
}
_DEFAULT_COLOR = "#DDDDDD"


# ─────────────────────────────────────────────────────────────────
# Edge-label positions
# ─────────────────────────────────────────────────────────────────

def _edge_label_positions(n):
    """
    Return list of (x, y, text, ha, va) for the three outer-edge labels.

    For P1's simplex the edges carry P1's unused-strategy labels 1,2,3:
      left  edge midpoint  (e1↔e3)  → label 2  (p_2 = 0)
      right edge midpoint  (e2↔e3)  → label 1  (p_1 = 0)
      bottom edge midpoint (e1↔e2)  → label 3  (p_3 = 0)

    For P2's simplex the edges carry P2's unused-strategy labels 4,5,6:
      left  edge midpoint  (e1↔e3)  → label 5  (q_2 = 0  → n+2)
      right edge midpoint  (e2↔e3)  → label 4  (q_1 = 0  → n+1)
      bottom edge midpoint (e1↔e2)  → label 6  (q_3 = 0  → n+3)
    """
    C = _corners()
    # midpoints
    left_mid   = (C[0] + C[2]) / 2   # e1 ↔ e3
    right_mid  = (C[1] + C[2]) / 2   # e2 ↔ e3
    bottom_mid = (C[0] + C[1]) / 2   # e1 ↔ e2

    # outward offsets (normal to each edge, pointing away from interior)
    # left edge: normal points left  → subtract x
    # right edge: normal points right → add x
    # bottom edge: normal points down → subtract y
    off = 0.07
    return [
        (left_mid[0]   - off, left_mid[1],        2 if n == 3 else n+2),  # left
        (right_mid[0]  + off, right_mid[1],        1 if n == 3 else n+1),  # right
        (bottom_mid[0],       bottom_mid[1] - off, 3 if n == 3 else n+3),  # bottom
    ]


# ─────────────────────────────────────────────────────────────────
# Drawing a single simplex
# ─────────────────────────────────────────────────────────────────

def _draw_simplex(ax, grid_bary, grid_cart, label_list,
                  title, interior_label_range,
                  edge_labels,          # list of (x, y, label_int)
                  path_bary=None,
                  path_colors=None):    # list of colors, one per segment
    """
    Draw one labelled simplex.

    interior_label_range : set of ints — the label values that form 2-D
                           interior regions (single-label points).
    edge_labels          : list of (x, y, label_int) for the 3 outer edges.
    """
    C = _corners()
    groups = _group_by_label(grid_cart, label_list)

    # 1. Filled 2-D interior regions  (single label in interior_label_range)
    for lbl, pts in groups.items():
        if len(lbl) != 1:
            continue
        val = next(iter(lbl))
        if val not in interior_label_range:
            continue
        poly = _hull_polygon(pts)
        if poly is None:
            continue
        color = _REGION_COLORS.get(val, _DEFAULT_COLOR)
        patch = MplPolygon(poly, closed=True,
                           facecolor=color, edgecolor='none', alpha=0.55, zorder=1)
        ax.add_patch(patch)

    # 2. Interior boundary lines  (2-label regions that are NOT on the outer edge)
    #    A 2-label region is on the outer edge if one of its labels comes from
    #    the zero-component (outer-edge) label set for this simplex.
    #    We draw ALL 2-label regions as thin lines; the outer triangle will
    #    overdraw the outer edge ones.
    for lbl, pts in groups.items():
        if len(lbl) != 2:
            continue
        poly = _hull_polygon(pts)
        if poly is None:
            continue
        patch = MplPolygon(poly, closed=True,
                           facecolor='none', edgecolor='#333333',
                           linewidth=0.9, alpha=0.85, zorder=2)
        ax.add_patch(patch)

    # 3. Outer triangle
    tri = MplPolygon(C, closed=True,
                     facecolor='none', edgecolor='black', linewidth=1.8, zorder=3)
    ax.add_patch(tri)

    # 4. Interior region number labels
    for lbl, pts in groups.items():
        if len(lbl) != 1:
            continue
        val = next(iter(lbl))
        if val not in interior_label_range:
            continue
        centroid = pts.mean(axis=0)
        ax.text(centroid[0], centroid[1], str(val),
                ha='center', va='center',
                fontsize=13, fontweight='bold', color='#1a1a2e', zorder=5)

    # 5. Outer edge labels  (the "unplayed strategy" numbers)
    for (x, y, lval) in edge_labels:
        ax.text(x, y, str(lval),
                ha='center', va='center',
                fontsize=12, fontweight='bold',
                color='#333333', zorder=5)

    # 6. Corner coordinates
    corner_texts = ["$(1,0,0)$", "$(0,1,0)$", "$(0,0,1)$"]
    offsets = [(-0.12, -0.07), (0.12, -0.07), (0.00, 0.07)]
    for corner, off, ct in zip(C, offsets, corner_texts):
        ax.text(corner[0] + off[0], corner[1] + off[1], ct,
                ha='center', va='center', fontsize=8, color='#666666', zorder=5)

    # 7. Optional algorithm path with directed, t-colored segments
    if path_bary is not None and path_colors is not None:
        pts = _bary_to_cart(np.asarray(path_bary, dtype=float), C)
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            col = path_colors[i]
            # Draw segment
            ax.plot([x0, x1], [y0, y1], '-', color=col,
                    linewidth=2.2, solid_capstyle='round', zorder=6)
            # Arrowhead at midpoint pointing toward end
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            dx, dy = x1 - x0, y1 - y0
            length = np.hypot(dx, dy)
            if length > 1e-6:
                ax.annotate('',
                    xy=(mx + dx * 0.01, my + dy * 0.01),
                    xytext=(mx - dx * 0.01, my - dy * 0.01),
                    arrowprops=dict(arrowstyle='->', color=col,
                                   lw=2.0, mutation_scale=14),
                    zorder=7)
        # Draw dots at each waypoint
        for i, pt in enumerate(pts):
            col = path_colors[min(i, len(path_colors) - 1)]
            ax.plot(pt[0], pt[1], 'o', color=col,
                    markersize=5, zorder=8, markeredgecolor='white',
                    markeredgewidth=0.8)

    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(-0.18, 1.08)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)


# ─────────────────────────────────────────────────────────────────
# Path parsing helpers
# ─────────────────────────────────────────────────────────────────

def _parse_lh_path(path, t_values):
    """
    Parse the LH algorithm output into per-simplex barycentric point lists
    and per-segment colors based on the direction of t.

    Parameters
    ----------
    path : list of 2-tuples  (p_str_tuple, q_str_tuple)
        Each element is a step: p = P1's strategy, q = P2's strategy.
        Coordinates may be strings or floats.
    t_values : list of float
        Homotopy parameter t at each step (same length as path).

    Returns
    -------
    p_points  : (K,3) float array  — P1's simplex points (one per step)
    q_points  : (K,3) float array  — P2's simplex points (one per step)
    seg_colors_p : list of K-1 colors  — color for each P1 segment
    seg_colors_q : list of K-1 colors  — color for each P2 segment

    Color rule
    ----------
    Segment i connects step i → step i+1.
    If t[i+1] > t[i]  → GREEN  (#2ecc71)  (t increasing)
    If t[i+1] < t[i]  → RED   (#e74c3c)  (t decreasing)
    If t[i+1] == t[i] → GREY  (#888888)
    """
    GREEN = '#2ecc71'
    RED   = '#e74c3c'
    GREY  = '#888888'

    p_points = np.array([[float(x) for x in step[0]] for step in path])
    q_points = np.array([[float(x) for x in step[1]] for step in path])
    t = list(t_values)

    seg_colors = []
    for i in range(len(t) - 1):
        if t[i + 1] > t[i] + 1e-12:
            seg_colors.append(GREEN)
        elif t[i + 1] < t[i] - 1e-12:
            seg_colors.append(RED)
        else:
            seg_colors.append(GREY)

    return p_points, q_points, seg_colors, seg_colors


# ─────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────

def plot_labeled_simplices(
    A, B,
    figsize=(13, 6),
    grid_resolution=400,
    title=None,
    show=True,
    lh_path=None,
    t_values=None,
    ax1_title="Spieler 1",
    ax2_title="Spieler 2",
):
    """
    Plot the Lemke-Howson labelled best-reply simplices for a 3×3 bimatrix
    game  (A, B).

    Parameters
    ----------
    A, B            : (3,3) array-like  — payoff matrix of P1 and P2
    figsize         : tuple
    grid_resolution : int   — grid fineness (higher → smoother boundaries)
    title           : str   — optional figure suptitle
    show            : bool  — call plt.show()
    lh_path : list of 2-tuples or None
        Output of the LH algorithm. Each element is
            (p_coords, q_coords)
        where p_coords and q_coords are 3-tuples/lists of floats (or
        strings that can be cast to float) giving the barycentric
        coordinates on P1's and P2's simplex respectively.
        Example:
            [(['0.000','1.000','0.000'], ['0.000','0.000','1.000']),
             (['0.000','1.000','0.000'], ['0.000','0.333','0.667']),
             (['1.000','0.000','0.000'], ['0.000','0.333','0.667']),
             (['1.000','0.000','0.000'], ['0.000','1.000','0.000'])]
    t_values : list of float or None
        Homotopy parameter t at each step of lh_path (same length).
        Segment i→i+1 is drawn GREEN if t increases, RED if t decreases.
        Example:  [0.714, 0.714, 0.143, 1.0]
    ax1_title, ax2_title : str

    Returns
    -------
    fig, (ax1, ax2)

    Simplex assignment
    ------------------
    *Player 1's simplex* = Δ_p  (P1's own strategy space).
        Interior regions coloured by P2's best-reply label (4, 5, or 6).
        Outer edges labelled by P1's unplayed strategy (1, 2, or 3).

    *Player 2's simplex* = Δ_q  (P2's own strategy space).
        Interior regions coloured by P1's best-reply label (1, 2, or 3).
        Outer edges labelled by P2's unplayed strategy (4, 5, or 6).
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n, m = A.shape
    assert A.shape == B.shape == (3, 3), \
        "plot_labeled_simplices currently supports only 3×3 games."

    grid_bary, grid_cart = _make_grid(grid_resolution)

    # P1's simplex: labels from B (P2's best replies) + P1 zero components
    labels_p = _labels_p1_simplex(grid_bary, B, n, m)
    # P2's simplex: labels from A (P1's best replies) + P2 zero components
    labels_q = _labels_p2_simplex(grid_bary, A, n, m)

    # Parse LH path
    p_pts = q_pts = seg_col_p = seg_col_q = None
    if lh_path is not None and t_values is not None:
        p_pts, q_pts, seg_col_p, seg_col_q = _parse_lh_path(lh_path, t_values)
    elif lh_path is not None:
        # No t_values: draw everything in a neutral dark color
        p_pts = np.array([[float(x) for x in step[0]] for step in lh_path])
        q_pts = np.array([[float(x) for x in step[1]] for step in lh_path])
        seg_col_p = ['#444444'] * (len(lh_path) - 1)
        seg_col_q = ['#444444'] * (len(lh_path) - 1)

    # Edge label positions
    C = _corners()
    off = 0.075
    left_mid   = (C[0] + C[2]) / 2
    right_mid  = (C[1] + C[2]) / 2
    bottom_mid = (C[0] + C[1]) / 2

    edge_labels_p1 = [
        (left_mid[0]   - off, left_mid[1],        2),   # p_2=0 → label 2
        (right_mid[0]  + off, right_mid[1],        1),   # p_1=0 → label 1
        (bottom_mid[0],       bottom_mid[1] - off, 3),   # p_3=0 → label 3
    ]
    edge_labels_p2 = [
        (left_mid[0]   - off, left_mid[1],        n+2), # q_2=0 → label 5
        (right_mid[0]  + off, right_mid[1],        n+1), # q_1=0 → label 4
        (bottom_mid[0],       bottom_mid[1] - off, n+3), # q_3=0 → label 6
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    fig.patch.set_facecolor('white')

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.01)

    _draw_simplex(
        ax1, grid_bary, grid_cart, labels_p,
        title=ax1_title,
        interior_label_range=set(range(n + 1, n + m + 1)),  # {4,5,6}
        edge_labels=edge_labels_p1,
        path_bary=p_pts,
        path_colors=seg_col_p,
    )

    _draw_simplex(
        ax2, grid_bary, grid_cart, labels_q,
        title=ax2_title,
        interior_label_range=set(range(1, n + 1)),           # {1,2,3}
        edge_labels=edge_labels_p2,
        path_bary=q_pts,
        path_colors=seg_col_q,
    )

    # Region legend
    region_handles = [
        mpatches.Patch(facecolor=_REGION_COLORS.get(k, _DEFAULT_COLOR),
                       edgecolor='#888', alpha=0.7,
                       label=f"Label {k}  (P{'1' if k <= n else '2'} strat. {k if k <= n else k-n})")
        for k in range(1, n + m + 1)
    ]
    # Path legend (only if path was given)
    path_handles = []
    if lh_path is not None and t_values is not None:
        from matplotlib.lines import Line2D
        path_handles = [
            Line2D([0], [0], color='#2ecc71', lw=2.2, label='t wächst  ↑'),
            Line2D([0], [0], color='#e74c3c', lw=2.2, label='t sinkt   ↓'),
        ]

    fig.legend(handles=region_handles + path_handles,
               loc='lower center',
               ncol=min(4, len(region_handles + path_handles)),
               fontsize=9, framealpha=0.85,
               bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout()
    if show:
        plt.show()
    return fig, (ax1, ax2)


def plot_full_homotopy_path(A, B, r, lh_path, t_values):

    alpha = max(A.max(),B.max())-min(A.min(),B.min())+1
    prev_t = 10
    for i in range(1, len(lh_path)):
        if t_values[i] != prev_t:
            prev_t = t_values[i]
            t_mat = np.zeros((3, 3))
            if 1 <= r <= 3:
                t_mat[r-1, 0] = (1-t_values[i]) * alpha
                t_mat[r-1, 1] = (1-t_values[i]) * alpha
                t_mat[r-1, 2] = (1-t_values[i]) * alpha
                A_t=A+np.array(t_mat)
                plot_labeled_simplices(A=A_t, B=B, lh_path=lh_path, t_values=t_values)
            else:
                t_mat[0, r-4] = (1-t_values[i]) * alpha
                t_mat[1, r-4] = (1-t_values[i]) * alpha
                t_mat[2, r-4] = (1-t_values[i]) * alpha
                B_t=B+np.array(t_mat)
                plot_labeled_simplices(A=A, B=B_t, lh_path=lh_path, t_values=t_values)




# ─────────────────────────────────────────────────────────────────
# Beispiel: Spiel aus der Masterarbeit mit maximaler Pfadlaenge
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from lemke_howson import lemke_howson

    A = np.array([[37, 74, 40], [19, 99, 16], [74, 54, 46]])
    B = np.array([[80, 18, 83], [45, 32, 39], [48, 19, 85]])
    _, _, lh_path, t_values = lemke_howson(A, B, r=5, verbose=False)

    fig, axes = plot_labeled_simplices(
        A, B, lh_path=lh_path, t_values=t_values, show=False)
    fig.savefig("simplex_labels.png", dpi=150, bbox_inches="tight")
    print("Gespeichert: simplex_labels.png")
