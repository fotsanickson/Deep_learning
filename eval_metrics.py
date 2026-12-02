"""Métriques de jeu sur le DEV pour un .pt déjà entraîné (version >= v1) : accuracy masquée,
legal move ratio, top-2. Ne modifie ni networks_.py ni les scripts d'entraînement.

    python3 eval_metrics.py models/MLP_v3/model_157.pt ../dataset/othello_games.h5
    python3 eval_metrics.py models/LSTM_v4/model_11.pt ../dataset/othello_games.h5
    python3 eval_metrics.py models/CNN_v2/model_110.pt ../dataset/othello_games.h5 test.txt   (test final)

A lancer depuis le dossier du projet (data.py, utile.py, dev.txt à côté).
Si experiments/<MODELE>_<version>.json existe, y écrit legal_move_ratio et dev_metrics.
Ne pas utiliser sur les .pt v0 : leur perspective est inversée (legal ratio non interprétable).
"""
import json
import os
import sys

import numpy as np

DIRS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def legal_masks(boards):
    """boards (N,8,8), joueur courant = +1 -> masque booléen (N,64) des coups légaux."""
    b = np.asarray(boards)
    n = b.shape[0]
    pad = np.zeros((n, 22, 22), dtype=b.dtype)
    pad[:, 7:15, 7:15] = b
    legal = np.zeros((n, 8, 8), dtype=bool)
    for dr, dc in DIRS:
        def shifted(k):
            return pad[:, 7 + k * dr:15 + k * dr, 7 + k * dc:15 + k * dc]
        alive = shifted(1) == -1
        ok = np.zeros((n, 8, 8), dtype=bool)
        for k in range(2, 8):
            v = shifted(k)
            ok |= alive & (v == 1)
            alive = alive & (v == -1)
        legal |= ok
    legal &= (b == 0)
    return legal.reshape(n, 64)


def metrics(logits, y, boards):
    """logits/probabilités (N,64), y (N,) indice du coup humain, boards (N,8,8) vus du joueur courant."""
    n = len(y)
    mask = legal_masks(boards)
    pred = logits.argmax(1)
    masked_pred = np.where(mask, logits, -np.inf).argmax(1)
    return {"n": n,
            "acc": float((pred == y).mean()),
            "acc_masked": float((masked_pred == y).mean()),
            "legal_move_ratio": float(mask[np.arange(n), pred].mean()),
            "top2_acc": float((np.argsort(-logits, axis=1)[:, :2] == y[:, None]).any(axis=1).mean()),
            "target_legal_ratio": float(mask[np.arange(n), y].mean())}   # contrôle : doit valoir 1.0


def main():
    import torch
    from torch.utils.data import DataLoader
    from data import CustomDatasetOne, CustomDatasetMany

    pt, h5 = sys.argv[1], sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "dev.txt"        # "test.txt" pour l'évaluation finale
    exp_id = os.path.basename(os.path.dirname(pt))                 # ex. MLP_v3
    if exp_id.endswith("_v0"):
        print("ATTENTION : v0 = perspective inversée, les métriques de légalité ne sont pas interprétables.")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(pt, map_location=device)
    model.eval()
    L = int(model.len_inpout_seq)
    Dataset = CustomDatasetOne if L == 1 else CustomDatasetMany   # MLP et CNN : L=1 ; LSTM et CNN-LSTM : L=5
    conf = {"filelist": split, "len_samples": L, "path_dataset": h5, "batch_size": 1000}
    loader = DataLoader(Dataset(conf, load_data_once4all=True), batch_size=1000)

    outs, ys, boards = [], [], []
    with torch.no_grad():
        for batch, labels, _ in loader:
            x = batch.float()
            outs.append(model(x.to(device)).reshape(len(x), 64).cpu().numpy())
            ys.append((labels.argmax(dim=-1) if labels.ndim > 1 else labels).numpy())
            boards.append(x.reshape(len(x), L, 8, 8)[:, -1].numpy())   # plateau courant = dernier de la séquence
    res = metrics(np.concatenate(outs), np.concatenate(ys), np.concatenate(boards))
    for k, v in res.items():
        print(f"{k:20s}: {v:.4f}" if isinstance(v, float) else f"{k:20s}: {v}")

    path = os.path.join("experiments", exp_id + ".json")
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        if split == "test.txt":
            d["test_results"] = {"checkpoint": pt, **res}          # évaluation finale (une seule fois)
        else:
            d["legal_move_ratio"] = res["legal_move_ratio"]
            d["dev_metrics"] = {"checkpoint": pt, **res}
        json.dump(d, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        print("->", path, "mis à jour")


if __name__ == "__main__":
    main()
