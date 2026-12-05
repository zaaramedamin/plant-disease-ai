"""Boucle d'entraînement commune aux deux modèles (le jeu de test n'est jamais utilisé ici)."""

import time

import torch
from torch import nn
from tqdm.auto import tqdm


def une_epoque(modele, chargeur, fonction_perte, appareil, optimiseur=None, titre=""):
    """Un passage sur un jeu. Avec un optimiseur le modèle apprend, sinon on mesure seulement.

    Retourne (perte moyenne, accuracy).
    """
    apprend = optimiseur is not None
    modele.train(apprend)

    somme_pertes, nb_corrects, nb_images = 0.0, 0, 0
    for images, etiquettes in tqdm(chargeur, desc=titre, leave=False):
        images = images.to(appareil, non_blocking=True)
        etiquettes = etiquettes.to(appareil, non_blocking=True)

        with torch.set_grad_enabled(apprend):
            scores = modele(images)
            perte = fonction_perte(scores, etiquettes)

        if apprend:
            optimiseur.zero_grad()
            perte.backward()
            optimiseur.step()

        somme_pertes += perte.item() * len(etiquettes)
        nb_corrects += (scores.argmax(dim=1) == etiquettes).sum().item()
        nb_images += len(etiquettes)

    return somme_pertes / nb_images, nb_corrects / nb_images


def entrainer(modele, chargeurs, nb_epoques, taux_apprentissage=0.001, chemin_sauvegarde=None, classes=None,
              historique=None):
    """Entraîne le modèle et garde la version qui a la meilleure accuracy de validation.

    historique : celui d'un entraînement précédent, pour le continuer (phase 2 de MobileNet).
    """
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    print("Entraînement sur :", appareil)
    modele.to(appareil)

    fonction_perte = nn.CrossEntropyLoss()
    # seulement les poids non gelés
    optimiseur = torch.optim.Adam((p for p in modele.parameters() if p.requires_grad), lr=taux_apprentissage)

    if historique is None:
        historique = {"perte_train": [], "acc_train": [], "perte_val": [], "acc_val": [], "duree": []}
    meilleure_acc = max(historique["acc_val"], default=0.0)
    deja_faites = len(historique["acc_val"])

    for epoque in range(deja_faites + 1, deja_faites + nb_epoques + 1):
        debut = time.perf_counter()
        perte_train, acc_train = une_epoque(modele, chargeurs["train"], fonction_perte, appareil,
                                            optimiseur, titre=f"Époque {epoque} (train)")
        perte_val, acc_val = une_epoque(modele, chargeurs["val"], fonction_perte, appareil,
                                        titre=f"Époque {epoque} (validation)")
        duree = time.perf_counter() - debut

        for cle, valeur in zip(historique, (perte_train, acc_train, perte_val, acc_val, duree)):
            historique[cle].append(valeur)

        message = (f"Époque {epoque:>2}/{deja_faites + nb_epoques} |train : perte {perte_train:.3f}, accuracy {acc_train:.1%}"
                   f" | val : perte {perte_val:.3f}, accuracy {acc_val:.1%} | {duree:.0f} s")

        if acc_val > meilleure_acc:
            meilleure_acc = acc_val
            if chemin_sauvegarde is not None:
                torch.save({"poids": modele.state_dict(), "classes": classes,
                            "epoque": epoque, "acc_val": acc_val}, chemin_sauvegarde)
                message += "  <- sauvegardé"
        print(message)

        if chemin_sauvegarde is not None:
            torch.save(historique, str(chemin_sauvegarde).replace(".pt", "_historique.pt"))

    print(f"Durée totale : {sum(historique['duree']) / 60:.1f} minutes | meilleure accuracy val : {meilleure_acc:.1%}")
    return historique
