# Homotopiepfade bei der Bestimmung von Nash-Gleichgewichten

Python-Code zu meiner Masterarbeit in Mathematik an der Goethe-Universität Frankfurt (2026), betreut von Prof. Dr. Thorsten Theobald.

## Worum es geht

In einem Nash-Gleichgewicht kann sich kein Spieler verbessern, indem er allein seine Strategie ändert. Der Lemke-Howson-Algorithmus berechnet ein solches Gleichgewicht für Spiele mit zwei Spielern und läuft dabei Schritt für Schritt einen Pfad entlang. Die Arbeit untersucht zwei Fragen:

1. Wie lang kann dieser Pfad in kleinen Spielen höchstens werden?
2. Der Algorithmus lässt sich auch als Homotopie mit einem Parameter t auffassen. Wann läuft t rückwärts (*Senkungsschritt*)?

## Ergebnisse

**In nicht-degenerierten 3×3-Spielen hat ein Pfad höchstens 9 Schritte, und dieser Wert wird erreicht.** Gezählt wird ab dem ersten Punkt nach dem künstlichen Gleichgewicht. Der Beweis verbindet ein theoretisches Argument mit einer vollständigen Enumeration am Computer (`lh_graph.py`).

![Lemke-Howson-Pfad mit 9 Schritten in den Graphen beider Spieler](bilder/graph_longest.png)

**In einer bekannten Familie schwerer Spiele nähert sich der Anteil der Senkungsschritte 25 %.** Das ist eine Beobachtung für die Dimensionen 2 bis 14, kein Beweis. Die Spiele stammen aus der Konstruktion von Savani und von Stengel.

![Anteil der Senkungsschritte nach Dimension](bilder/senkungsanteil.png)

## Dateien

| Datei | Inhalt | Entstehung |
|---|---|---|
| `lh_graph.py` | Enumeration aller Kandidaten für 3×3-Spiele und Simulation der Pfade | selbst entwickelt |
| `lemke_howson.py` | Lemke-Howson-Algorithmus mit exakten Brüchen, Berechnung von t | mit KI-Hilfe |
| `savani_vonstengel_games.py` | Erzeugt die schweren Spiele nach Savani und von Stengel | mit KI-Hilfe |
| `plot_senkungsanteil.py` | Berechnet und zeichnet den Anteil der Senkungsschritte | mit KI-Hilfe |
| `simplex_labels.py` | Zeichnet die Strategiesimplexe mit Pfad | mit KI-Hilfe |

Auch das Aufräumen für diese Veröffentlichung und der Entwurf dieser README entstanden mit KI-Hilfe (Claude).

## Ausführen

```
pip install -r requirements.txt

python lh_graph.py              # Enumeration, braucht nur Python
python lemke_howson.py          # Beispielspiel mit 9 Schritten
python simplex_labels.py        # zeichnet dieses Spiel
python plot_senkungsanteil.py   # Anteil der Senkungsschritte, dauert etwa eine Minute
```

`lh_graph.py` findet unter 5670 Kombinationen 171 Kandidaten und darin keinen Pfad mit 10 oder mehr Punkten, also mit 9 oder mehr Schritten. Die übrigen Fälle deckt das theoretische Argument ab. Zum Schluss gibt das Skript ein Beispiel mit 10 Punkten aus, also mit 9 Schritten.

`lemke_howson.py` erwartet ganzzahlige Auszahlungsmatrizen und nicht-degenerierte Spiele.

## Literatur

- C. E. Lemke, J. T. Howson: *Equilibrium Points of Bimatrix Games*, 1964
- P. J.-J. Herings, R. Peeters: *Homotopy methods to compute equilibria in game theory*, Economic Theory 42, 2010
- R. Savani, B. von Stengel: *Hard-to-Solve Bimatrix Games*, Econometrica 74(2), 2006
- R. Savani: *Finding Nash Equilibria of Bimatrix Games*, Dissertation, LSE, 2006
