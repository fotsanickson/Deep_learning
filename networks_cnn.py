"""CNN et CNN-LSTM pour Othello. Réutilisent train_all / evaluate de networks_.py (MLP et LSTMs).

Contrat de modèle jouable (game.py) : entrée (B, L, 8, 8) vue du joueur courant (+1), attribut entier
`len_inpout_seq`, sortie = 64 LOGITS (le double softmax est déjà corrigé, comme dans MLP_v3 / LSTM_v3+).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks_e2508372 import MLP, LSTMs


class CNN(MLP):
    """3 convolutions 3x3 (padding 1, on garde 8x8) puis une convolution 1x1 qui donne un score par case.
    L plateaux de l'entrée = L canaux. Avec L=1 : 55 809 paramètres.
    Options facultatives : conf["CNN_conf"] = {"c1": 32, "c2": 64}."""

    def __init__(self, conf):
        nn.Module.__init__(self)
        self.board_size = conf["board_size"]
        self.path_save = conf["path_save"]
        self.earlyStopping = conf["earlyStopping"]
        self.len_inpout_seq = conf["len_inpout_seq"]
        cc = conf.get("CNN_conf", {})
        c1 = cc.get("c1", 32)
        c2 = cc.get("c2", 64)

        self.conv1 = nn.Conv2d(self.len_inpout_seq, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(c2, c2, kernel_size=3, padding=1)
        self.head = nn.Conv2d(c2, 1, kernel_size=1)

    def forward(self, seq):
        x = F.relu(self.conv1(seq))            # (B, c1, 8, 8)
        x = F.relu(self.conv2(x))              # (B, c2, 8, 8)
        x = F.relu(self.conv3(x))              # (B, c2, 8, 8)
        x = self.head(x)                       # (B, 1, 8, 8)
        return x.reshape(x.shape[0], -1)       # (B, 64) logits


class CNNLSTM(LSTMs):
    """Une petite CNN extrait les caractéristiques de chaque plateau, puis un LSTM lit la séquence.
    Avec L=5, hidden_dim=128 : 407 424 paramètres.
    Options facultatives : conf["LSTM_conf"]["hidden_dim"], conf["CNN_conf"] = {"c1": 16, "c2": 32}."""

    def __init__(self, conf):
        nn.Module.__init__(self)
        self.board_size = conf["board_size"]
        self.path_save = conf["path_save"]
        self.earlyStopping = conf["earlyStopping"]
        self.len_inpout_seq = conf["len_inpout_seq"]
        self.hidden_dim = conf["LSTM_conf"]["hidden_dim"]
        cc = conf.get("CNN_conf", {})
        c1 = cc.get("c1", 16)
        c2 = cc.get("c2", 32)

        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.fc = nn.Linear(c2 * self.board_size * self.board_size, self.hidden_dim)
        self.lstm = nn.LSTM(self.hidden_dim, self.hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(p=0.3)
        self.hidden2output = nn.Linear(self.hidden_dim, self.board_size * self.board_size)

    def forward(self, seq):
        b = seq.shape[0]
        l = seq.shape[1]
        x = seq.reshape(b * l, 1, 8, 8)        # chaque plateau passe dans la CNN
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.reshape(b * l, -1)
        x = F.relu(self.fc(x))
        x = x.reshape(b, l, -1)                # (B, L, hidden_dim)
        out, _ = self.lstm(x)
        return self.hidden2output(self.dropout(out[:, -1, :]))   # logits (B, 64)
