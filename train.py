"""Entraînement MLP / LSTM avec suivi automatique (experiments.json + models/<MODELE>_V<version>/).

Remplace training_One2One.py et training_Many2One.py (originaux dans original/).

Exemples :
    python train.py --model MLP  --version V0.1 --h5 othelo.h5 --activation none   # baseline linéaire (gagnant corrigé)
    python train.py --model MLP  --version V0.2 --h5 othelo.h5                     # + ReLU
    python train.py --model LSTM --version V0.1 --h5 othelo.h5 --len-samples 5 --lr 0.005
    python train.py --model MLP  --version V0.3 --h5 othelo.h5 --moves all        # tous les coups
Relancer la même commande (même version) crée un nouveau run, sans écraser le précédent.
"""
import argparse
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data import OthelloDataset, read_names
from experiment_tracker import Tracker
from networks_ import MLP, LSTMs
from utile import BOARD_SIZE


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["MLP", "LSTM"], required=True)
    p.add_argument("--version", required=True, help="ex. V0.1")
    p.add_argument("--note", default=None, help="courte note libre pour experiments.json")
    p.add_argument("--h5", default="othelo.h5")
    p.add_argument("--train-lists", nargs="+", default=["train.txt"])
    p.add_argument("--dev-lists", nargs="+", default=["dev.txt"])
    p.add_argument("--moves", choices=["winner", "all"], default="winner")
    p.add_argument("--len-samples", type=int, default=None, help="défaut : 1 (MLP), 5 (LSTM)")
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd", "rmsprop"], default="adam")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--momentum", type=float, default=0.0, help="SGD / RMSprop")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--select-metric", choices=["acc", "acc_masked"], default="acc",
                   help="métrique dev pour early stopping et meilleur checkpoint")
    p.add_argument("--hidden", type=int, nargs="+", default=[128, 128], help="MLP : tailles des couches cachées")
    p.add_argument("--activation", choices=["relu", "none"], default="relu", help="MLP")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--hidden-dim", type=int, default=128, help="LSTM")
    p.add_argument("--num-layers", type=int, default=1, help="LSTM")
    p.add_argument("--train-eval-size", type=int, default=30000,
                   help="taille du sous-ensemble fixe du train évalué à chaque epoch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-overlap", action="store_true")
    return p.parse_args()


def make_optimizer(a, params):
    if a.optimizer == "adam":
        return torch.optim.Adam(params, lr=a.lr, weight_decay=a.weight_decay)
    if a.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    if a.optimizer == "sgd":
        return torch.optim.SGD(params, lr=a.lr, momentum=a.momentum, weight_decay=a.weight_decay)
    return torch.optim.RMSprop(params, lr=a.lr, momentum=a.momentum, weight_decay=a.weight_decay)


def main():
    a = get_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Running on", device)
    L = a.len_samples or (1 if a.model == "MLP" else 5)

    # fuite de données : aucune partie ne doit être à la fois dans le train et le dev
    overlap = set(read_names(a.train_lists)) & set(read_names(a.dev_lists))
    if overlap and not a.allow_overlap:
        raise SystemExit(f"{len(overlap)} parties communes entre train et dev (fuite). Utiliser --allow-overlap pour forcer.")

    ds_train = OthelloDataset(a.train_lists, a.h5, L, a.moves)
    ds_dev = OthelloDataset(a.dev_lists, a.h5, L, a.moves)
    train = DataLoader(ds_train, batch_size=a.batch_size, shuffle=True)       # A4 : shuffle
    dev = DataLoader(ds_dev, batch_size=a.batch_size)
    idx = np.sort(np.random.RandomState(a.seed).choice(len(ds_train), min(a.train_eval_size, len(ds_train)), replace=False))
    train_eval = DataLoader(Subset(ds_train, idx), batch_size=a.batch_size)

    tracker = Tracker()
    conf = {"board_size": BOARD_SIZE, "earlyStopping": a.patience, "len_inpout_seq": L,
            "select_metric": a.select_metric,
            "MLP_conf": {"hidden": a.hidden, "activation": None if a.activation == "none" else "relu", "dropout": a.dropout},
            "LSTM_conf": {"hidden_dim": a.hidden_dim, "num_layers": a.num_layers, "dropout": a.dropout}}
    # le dossier de sortie dépend de l'expérience (id + run) : on crée le modèle après tracker.start
    cls = MLP if a.model == "MLP" else LSTMs
    conf["path_save"] = "_tmp"
    model = cls(conf).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of parameters:", n_params)

    config = {"optimizer": a.optimizer, "lr": a.lr, "momentum": a.momentum, "weight_decay": a.weight_decay,
              "batch_size": a.batch_size, "max_epochs": a.epochs, "early_stopping_patience": a.patience,
              "len_samples": L, "moves": a.moves, "select_metric": a.select_metric, "grad_clip": a.grad_clip,
              "dropout": a.dropout, "seed": a.seed, "h5": a.h5,
              "train_lists": a.train_lists, "dev_lists": a.dev_lists,
              "n_train_samples": len(ds_train), "n_dev_samples": len(ds_dev), "train_eval_size": len(train_eval.dataset)}
    config.update({"hidden": a.hidden, "activation": a.activation} if a.model == "MLP"
                  else {"hidden_dim": a.hidden_dim, "num_layers": a.num_layers})
    exp = tracker.start(a.model, a.version, config, n_params, model_file="networks_.py", note=a.note)
    model.path_save = tracker.model_dir(exp)
    print("Experiment:", exp, "->", model.path_save)

    def on_epoch(epoch, rec, saved):
        tracker.log_epoch(exp, epoch, rec["train_loss"], rec["dev_loss"], rec["train_acc"], rec["dev_acc"],
                          saved=saved, train_loss_running=rec["train_loss_running"],
                          dev_acc_masked=rec["dev_acc_masked"], dev_legal_ratio=rec["dev_legal_ratio"])

    opt = make_optimizer(a, model.parameters())
    try:
        best_epoch, _ = model.train_all(train, dev, a.epochs, device, opt, train_eval=train_eval,
                                        on_epoch=on_epoch, grad_clip=a.grad_clip)
    except BaseException:
        tracker.finish(exp, status="interrompue")
        raise
    tracker.finish(exp, best_epoch=best_epoch)
    print(tracker.compare())


if __name__ == "__main__":
    main()
