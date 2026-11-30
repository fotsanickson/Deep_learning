"""Procédure 4.10 : vérifier les conventions et le calcul du gagnant sur le fichier HDF5.

Le rejeu part du plateau initial DU FICHIER et teste les deux hypothèses sur le joueur qui commence
(valeur -1 ou +1), sans supposer la convention de utile.py.

    python verifier_gagnant.py ../dataset/othelo.h5 train.txt 300
(fichier HDF5, liste de parties, nombre de parties à contrôler ; utile.py d'origine à côté)
"""
import copy
import sys

import h5py
import numpy as np

from utile import has_tile_to_flip, initialze_board, isBlackWinner

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def jouer(board, move, player):
    """Pose le pion de `player` en `move` et retourne les pions (règles de utile.py)."""
    flips = []
    for d in DIRS:
        if has_tile_to_flip(move, d, board, player):
            i = 1
            while board[move[0] + d[0] * i, move[1] + d[1] * i] != player:
                flips.append((move[0] + d[0] * i, move[1] + d[1] * i))
                i += 1
    board[move] = player
    for f in flips:
        board[f] = player


path, liste, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
noms = [l.strip() for l in open(liste) if l.strip()][:n]
h5 = h5py.File(path, "r")
init = initialze_board()

stats = dict(forme=0, init_utile=0, init_inverse=0, c63=0, hors_regles=0)
coherent = {-1: 0, 1: 0}                     # nb de parties rejouées à l'identique selon le 1er joueur
desaccord = {-1: 0, 1: 0}                    # appel isBlackWinner(player=...) contre la somme du plateau final
egalites = n_ok = 0
for k, nom in enumerate(noms):
    g = np.array(h5[nom.replace(".h5", "")])
    if k == 0:
        print("Plateau initial de la 1re partie (g[0][0]) :\n", g[0][0].astype(int))
        print("Premier coup (ligne, colonne) :", tuple(np.argwhere(g[1][0] == 1)[0]))
    stats["forme"] += g.shape == (2, 60, 8, 8)
    stats["init_utile"] += bool((g[0][0] == init).all())
    stats["init_inverse"] += bool((g[0][0] == -init).all())
    stats["c63"] += int(np.count_nonzero(g[0][-1])) == 63

    bons = []
    for premier in (-1, 1):                  # hypothèse : la valeur du joueur qui joue le coup 0
        b = g[0][0].copy()
        ok = True
        for t in range(60):
            ok &= bool((b == g[0][t]).all())             # plateau rejoué = plateau stocké (avant le coup t)
            jouer(b, tuple(np.argwhere(g[1][t] == 1)[0]), premier if t % 2 == 0 else -premier)
        if ok:
            coherent[premier] += 1
            bons.append((premier, b.sum()))
    if len(bons) != 1:
        stats["hors_regles"] += 1
        continue
    n_ok += 1
    somme = bons[0][1]
    egalites += somme == 0
    for player in (-1, 1):                   # le 60e coup est joué par -premier : seul un des deux appels est juste
        if isBlackWinner(g[1][-1], copy.copy(g[0][-1]), player=player) != (somme < 0):
            desaccord[player] += 1

N = len(noms)
print(f"\nparties contrôlées                              : {N}")
print(f"forme (2,60,8,8)                                : {stats['forme']}/{N}")
print(f"plateau initial = celui de utile.py             : {stats['init_utile']}/{N}")
print(f"plateau initial = l'inverse de utile.py (x -1)  : {stats['init_inverse']}/{N}")
print(f"63 cases non nulles avant le 60e coup           : {stats['c63']}/{N}")
print(f"rejeu fidèle si le coup 0 est joué par -1       : {coherent[-1]}/{N}")
print(f"rejeu fidèle si le coup 0 est joué par +1       : {coherent[1]}/{N}")
print(f"parties non rejouables avec les règles          : {stats['hors_regles']}/{N}")
if n_ok:
    print(f"égalités (somme finale = 0)                     : {egalites}/{n_ok}")
    print(f"désaccords avec player=-1 (code d'origine)      : {desaccord[-1]}/{n_ok} = {100 * desaccord[-1] / n_ok:.1f}%")
    print(f"désaccords avec player=+1                       : {desaccord[1]}/{n_ok} = {100 * desaccord[1] / n_ok:.1f}%")
