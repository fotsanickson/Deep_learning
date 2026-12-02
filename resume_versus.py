"""Résume versus_results.csv (écrit par game.py) : parties, victoires, nuls, win ratio par modèle.
    python3 resume_versus.py
"""
import csv
from collections import defaultdict

stat = defaultdict(lambda: {"parties": 0, "victoires": 0, "nuls": 0, "pions": 0})
for r in csv.DictReader(open("versus_results.csv", encoding="utf-8")):
    black, white = int(r["black_stones"]), int(r["white_stones"])
    a_pions, b_pions = (black, white) if r["color_a"] == "black" else (white, black)
    for m, pions, res in ((r["model_a"], a_pions, "A"), (r["model_b"], b_pions, "B")):
        s = stat[m]
        s["parties"] += 1
        s["pions"] += pions - (b_pions if m == r["model_a"] else a_pions)
        s["victoires"] += r["winner"] == res
        s["nuls"] += r["winner"] == "draw"
print(f"{'modèle':45s} parties  vict  nuls  win_ratio  écart_pions_moy")
for m, s in sorted(stat.items(), key=lambda kv: -kv[1]["victoires"] / kv[1]["parties"]):
    n = s["parties"]
    print(f"{m:45s} {n:7d} {s['victoires']:5d} {s['nuls']:5d}  {s['victoires'] / n:8.2f}  {s['pions'] / n:8.1f}")
