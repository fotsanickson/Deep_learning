# CORRECTIONS_CODE.md — Anomalies du dépôt initial et traitement

Seules les anomalies du code fourni sont suivies ici (les performances sont dans `experiments/`).
**État actuel : le code d'entraînement est celui du prof, sans correction.** Les numéros « avant »
renvoient aux fichiers d'origine (dossier `original/`). Une première série de corrections (A1, A2, A4, A5, A7, A13)
a été écrite puis mise de côté dans `archive_corrigee/` : elle n'est **pas** à réutiliser avant d'avoir résolu le point A1 ci-dessous.

Statuts : `à vérifier` · `corrigée` · `non applicable` · `non traitée`.

## Modifications de suivi apportées au code du prof (ce ne sont pas des corrections)
Le comportement de l'entraînement est inchangé ; on ajoute seulement l'enregistrement par version.
- `networks_.py` : fonction `log_experiment` (écrit `experiments/<MODELE>_<version>.json`) ; `evaluate` renvoie aussi la loss (`perf_rep["loss"]`) ; `train_all` mémorise les loss/accuracies par époque et appelle `log_experiment` avant `return best_epoch`.
- `networks_.py` : le dossier de sauvegarde est donné tel quel par le script (le suffixe `_MLP/` / `_LSTM/` n'est plus ajouté par la classe) ; `os.makedirs` sans test : **erreur volontaire si la version existe déjà**, pour ne jamais écraser une version.
- `training_One2One.py`, `training_Many2One.py` : une variable `version="v1"` à changer à chaque version ; dossier `models/<MODELE>_<version>/` (tous les `model_<epoch>.pt` y restent).

## Points à traiter plus tard

### A1 — Gagnant : **non confirmé, à re-vérifier avant toute correction**
- **Fichier** : `data.py` ; `utile.py`
- **Lignes avant** : `data.py` 88, 124, 211, 247 (`isBlackWinner(game_log[1][-1], last_board_state)`) ; `utile.py` 90 (`player=-1` par défaut)
- **Hypothèse du dossier** : le 60ᵉ coup est joué par Blanc (+1) mais rejoué comme Noir (−1) → gagnant faux (≈ 35 % des parties).
- **Résultat du contrôle sur `othello_games.h5` (300 parties)** : forme et « 63 cases non nulles » corrects, mais **plateau initial différent de celui de `utile.py` (0/300)** et rejeu impossible (0/300). La première version du script supposait la convention de `utile.py`, donc le « 100 % de désaccord » obtenu n'est pas interprétable.
- **Suite** : relancer la nouvelle version de `verifier_gagnant.py` (elle rejoue depuis le plateau initial du fichier et teste « le coup 0 est joué par −1 » ou « par +1 »). Selon le résultat, l'appel d'origine (`player=-1`) peut être juste, ou la convention des couleurs du fichier est inversée (ce qui toucherait aussi le signe de perspective de `data.py` et `game.py`).
- **Indice** : le MLP « corrigé » (A1 + A2) a donné 11,4 % de dev contre 15,4 % avant corrections.
- **Statut** : à vérifier

### A2 — Double softmax (élevée)
`networks_.py` lignes 56 (MLP), 204 et 208 (LSTMs) : le `forward` renvoie un softmax puis `CrossEntropyLoss` en applique un second → loss bornée (≈ 3,185 au minimum), gradients atténués. Correction prévue : renvoyer les logits (`loss_fnc` inchangée avec PyTorch ≥ 1.10). **Statut : à vérifier**

### A3 — MLP linéaire (élevée)
`networks_.py` lignes 53-55 : trois `Linear` sans activation. Correction prévue : ReLU après `lin1` et `lin2`. **Statut : à vérifier**

### A4 — DataLoader sans shuffle (moyenne)
`training_One2One.py` ligne 29, `training_Many2One.py` ligne 28. Correction : `shuffle=True` sur le train. **Statut : à vérifier**

### Autres (non traitées)
- **A5** historiques non retournés (`networks_.py` 63-64, 88, 92 ; 217-218, 242, 246) : traité par le suivi ci-dessus pour les loss/accuracies.
- **A6** `seq.squeeze()` (`networks_.py` 48, 188) : risque si un lot final n'a qu'un échantillon.
- **A7** `evaluate` (128-147, 282-301) : pas de `torch.no_grad()`, pas d'accuracy masquée ni de legal move ratio.
- **A8** passage à « tous les coups » (`data.py` 81-94, 205-217).
- **A9** pas d'évaluation sur `test.txt`.
- **A10** classes `data.py` dupliquées, HDF5 ouvert dans `__init__`.
- **A11** renommer `networks_.py` avec le numéro étudiant et mettre à jour les imports.
- **A12** `game.py` / `ENSIM_champions_league.py` (modèle rechargé à chaque coup, `sys.argv` à l'import).
- **A13** checkpoints : résolu par l'organisation `models/<MODELE>_<version>/` (tous les checkpoints conservés).
