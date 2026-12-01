"""Évaluation d'un modèle déjà entraîné (CNN maison ou MobileNet)."""

import time

import torch

from modele_cnn import CNNMaison
from modele_mobilenet import MobileNetTomates


def charger_mobilenet(chemin):
    """Même principe que charger_cnn, pour MobileNet."""
    sauvegarde = torch.load(chemin, map_location="cpu")
    # pre_entraine=False : inutile de reprendre les poids ImageNet, on charge les nôtres juste après
    modele = MobileNetTomates(nb_classes=len(sauvegarde["classes"]), pre_entraine=False)
    modele.load_state_dict(sauvegarde["poids"])
    modele.eval()
    return modele, sauvegarde


def temps_par_image(modele, appareil, repetitions=100):
    """Temps moyen (en millisecondes) pour prédire UNE image, sans compter la lecture du fichier."""
    modele.to(appareil)
    modele.eval()
    image = torch.zeros(1, 3, 224, 224, device=appareil)
    with torch.no_grad():
        for _ in range(10):        # « échauffement » : les premiers calculs sont plus lents
            modele(image)
        if appareil == "cuda":
            torch.cuda.synchronize()   # attendre que le GPU ait fini avant de chronométrer
        debut = time.perf_counter()
        for _ in range(repetitions):
            modele(image)
        if appareil == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - debut) / repetitions


def charger_cnn(chemin):
    """Reconstruit le CNN puis y remet les poids appris.

    Retourne (modèle, contenu du fichier .pt).
    """
    sauvegarde = torch.load(chemin, map_location="cpu")
    modele = CNNMaison(nb_classes=len(sauvegarde["classes"]))   # 1) l'architecture (vide)
    modele.load_state_dict(sauvegarde["poids"])                 # 2) les poids appris
    modele.eval()                                               # mode évaluation
    return modele, sauvegarde


def predire(modele, chargeur):
    """Fait prédire le modèle sur tout un jeu, sans rien apprendre.

    Retourne trois tableaux, dans le même ordre que le jeu :
    vraies classes, classes prédites, confiance de chaque prédiction.
    À utiliser avec « val » ou « test » (ces jeux ne sont pas mélangés).
    """
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele.to(appareil)
    modele.eval()

    vraies, predites, confiances = [], [], []
    with torch.no_grad():
        for images, etiquettes in chargeur:
            scores = modele(images.to(appareil))
            probabilites = torch.softmax(scores, dim=1)   # scores -> 10 valeurs dont la somme vaut 1
            confiance, numero = probabilites.max(dim=1)   # la classe la plus probable
            vraies.append(etiquettes)
            predites.append(numero.cpu())
            confiances.append(confiance.cpu())

    return torch.cat(vraies).numpy(), torch.cat(predites).numpy(), torch.cat(confiances).numpy()
