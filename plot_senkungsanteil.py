"""
Anteil der Senkungsschritte im längsten Lemke-Howson-Pfad der
Savani-von-Stengel-Spiele in Abhängigkeit von der Dimension d.

Senkungsschritt: Schritt i des Pfades mit t_path[i] < t_path[i-1]
Anteil         : Anzahl Senkungsschritte / Länge des Pfades (len(t_path))
                 (gleiche Definition wie in Tabelle 1 der Masterarbeit)

Benötigt lemke_howson.py und savani_vonstengel_games.py im selben Ordner.
"""
import io
import contextlib
import matplotlib.pyplot as plt

from lemke_howson import lemke_howson
from savani_vonstengel_games import generate_standard

DIMENSIONS = [2, 4, 6, 8, 10, 12, 14]
ALL_LABELS_UP_TO = 10         # bis hierhin werden ALLE Startlabels r=1..2d getestet
                              # darüber nur r=1 und r=d (dort liegt der längste Pfad)


def run_path(A, B, r):
    """Lemke-Howson mit Label r (Ausgaben unterdrückt) -> t_path."""
    with contextlib.redirect_stdout(io.StringIO()):
        res = lemke_howson(A, B, r=r, verbose=False)
    return res[3]


def count_decreases(t_path):
    return sum(1 for i in range(1, len(t_path)) if t_path[i] < t_path[i - 1])


def longest_path_stats(d):
    A, B = generate_standard(d, verbose=False)
    labels = range(1, 2 * d + 1) if d <= ALL_LABELS_UP_TO else [1, d]
    best = None                                   # (Länge, r, Senkungen)
    for r in labels:
        tp = run_path(A, B, r)
        cand = (len(tp), r, count_decreases(tp))
        # bei gleicher Länge: größerer Anteil gewinnt nicht, erstes Maximum zählt
        if best is None or cand[0] > best[0]:
            best = cand
    return best


if __name__ == "__main__":
    ds, fractions = [], []
    for d in DIMENSIONS:
        length, r, dec = longest_path_stats(d)
        frac = dec / length
        ds.append(d)
        fractions.append(frac)
        print(f"d={d:2d}  längster Pfad: r={r:2d}, {length:6d} Schritte, "
              f"{dec:5d} Senkungen, Anteil = {frac:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ds, fractions, "o-", lw=2)
    ax.set_xlabel("Dimension d")
    ax.set_ylabel("Anteil Senkungsschritte im längsten Pfad")
    ax.set_title("Savani–von Stengel Spiele (standard)")
    ax.set_xticks(ds)
    ax.set_ylim(0, 0.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("senkungsanteil.png", dpi=150)
    plt.show()
