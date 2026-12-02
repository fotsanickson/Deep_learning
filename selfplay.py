"""Génère des parties de self-play du MEILLEUR modèle et les ajoute au jeu de données.

    python3 selfplay.py <model.pt> <nb_parties> <othello_games.h5> [tau=1.0] [nb_coups_aleatoires=4]

Sorties (le fichier d'origine n'est pas modifié) :
  othello_plus.h5      parties d'origine + parties de self-play (clés sp_000001, ...), même format
  train_plus.txt       train.txt + parties de self-play
  train_dev_plus.txt   train.txt + dev.txt + parties de self-play   (réentraînement final)

Principe : le modèle joue contre lui-même avec les règles de game.py (noir = -1 joue en premier) ;
les coups sont tirés au hasard selon softmax(logits/tau) parmi les coups légaux, et les
`nb_coups_aleatoires` premiers coups sont uniformes, sinon on referait toujours la même partie.
On garde seulement les parties de 60 coups sans passe (format du fichier d'origine), converties
dans la convention du fichier : couleurs inversées (1er joueur = +1), plateau AVANT chaque coup.
"""
import copy
import sys

import numpy as np

from utile import get_legal_moves, has_tile_to_flip, initialze_board

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def apply_move(board, move, player):
    for d in DIRS:
        if has_tile_to_flip(move, d, board, player):
            i = 1
            while board[move[0] + d[0] * i, move[1] + d[1] * i] != player:
                board[move[0] + d[0] * i, move[1] + d[1] * i] = player
                i += 1
    board[move] = player


def input_seq(seq, length):                      # identique à game.py
    init = initialze_board()
    if len(seq) >= length:
        return seq[-length:]
    return [init] * (length - len(seq)) + list(seq)


def play_game(policy, length, rng, tau=1.0, n_random=4):
    """policy(entrée (1,L,8,8) vue du joueur courant) -> 64 scores. Retourne (boards, moves, passes, somme_finale)."""
    board = initialze_board()
    seq, boards, moves = [], [], []
    player, passes_in_row, passes = -1, 0, 0
    while not np.all(board) and passes_in_row < 2:
        seq.append(copy.copy(board))
        legal = get_legal_moves(board, player)
        if not legal:
            passes += 1
            passes_in_row += 1
            player = -player
            continue
        passes_in_row = 0
        if len(moves) < n_random:
            move = legal[rng.integers(len(legal))]
        else:
            x = np.array([input_seq(seq, length)]) * player      # noir : x -1, blanc : x +1 (comme game.py)
            scores = np.asarray(policy(x), dtype=float).reshape(8, 8)
            s = np.array([scores[m] for m in legal]) / tau
            p = np.exp(s - s.max())
            move = legal[rng.choice(len(legal), p=p / p.sum())]
        boards.append(copy.copy(board))
        moves.append(move)
        apply_move(board, move, player)
        player = -player
    return boards, moves, passes, int(board.sum())


def to_dataset_format(boards, moves):
    """-> tableau (2,60,8,8) : [0] plateaux avant chaque coup, [1] coups one-hot, couleurs inversées (1er joueur = +1)."""
    g = np.zeros((2, 60, 8, 8))
    for t in range(60):
        g[0, t] = -boards[t]
        g[1, t][moves[t]] = 1
    return g


def load_policy(path):
    import torch
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(path, map_location=dev)
    model.eval()

    def policy(x):
        with torch.no_grad():
            return model(torch.tensor(x).float().to(dev)).cpu().numpy()
    return policy, int(model.len_inpout_seq)


def main():
    import h5py
    pt, n_games, h5_in = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tau = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    n_random = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    policy, length = load_policy(pt)
    rng = np.random.default_rng(0)

    kept, tried, with_pass = [], 0, 0
    while len(kept) < n_games and tried < 4 * n_games:
        tried += 1
        boards, moves, passes, total = play_game(policy, length, rng, tau, n_random)
        if passes or len(moves) != 60:
            with_pass += 1
            continue
        kept.append(to_dataset_format(boards, moves))
    print(f"{len(kept)} parties gardées sur {tried} jouées ({with_pass} écartées : passe ou moins de 60 coups)")

    names = []
    with h5py.File(h5_in, "r") as src, h5py.File("othello_plus.h5", "w") as out:
        first = next(iter(src))
        dtype = src[first].dtype
        for k in src:
            src.copy(k, out)
        for i, g in enumerate(kept, 1):
            name = f"sp_{i:06d}"
            out.create_dataset(name, data=g.astype(dtype), compression="gzip")
            names.append(name)

    def lines(f):
        return [l.strip() for l in open(f) if l.strip()]
    open("train_plus.txt", "w").write("\n".join(lines("train.txt") + names) + "\n")
    open("train_dev_plus.txt", "w").write("\n".join(lines("train.txt") + lines("dev.txt") + names) + "\n")
    print("-> othello_plus.h5, train_plus.txt, train_dev_plus.txt")


if __name__ == "__main__":
    main()
