"""Rechargement et évaluation des modèles sauvegardés."""

import time

import torch

from modele_cnn import CNNMaison
from modele_mobilenet import MobileNetTomates


def _charger(chemin, construire):
    sauvegarde = torch.load(chemin, map_location="cpu")
    modele = construire(len(sauvegarde["classes"]))
    modele.load_state_dict(sauvegarde["poids"])
    modele.eval()
    return modele, sauvegarde


def charger_cnn(chemin):
    """Retourne (modèle, contenu du fichier .pt)."""
    return _charger(chemin, lambda n: CNNMaison(nb_classes=n))


def charger_mobilenet(chemin):
    """Retourne (modèle, contenu du fichier .pt)."""
    return _charger(chemin, lambda n: MobileNetTomates(nb_classes=n, pre_entraine=False))


def predire(modele, chargeur):
    """Retourne (vraies classes, classes prédites, confiances) pour un jeu non mélangé."""
    appareil = "cuda" if torch.cuda.is_available() else "cpu"
    modele.to(appareil)
    modele.eval()

    vraies, predites, confiances = [], [], []
    with torch.no_grad():
        for images, etiquettes in chargeur:
            probabilites = torch.softmax(modele(images.to(appareil)), dim=1)
            confiance, numero = probabilites.max(dim=1)
            vraies.append(etiquettes)
            predites.append(numero.cpu())
            confiances.append(confiance.cpu())

    return torch.cat(vraies).numpy(), torch.cat(predites).numpy(), torch.cat(confiances).numpy()


def temps_par_image(modele, appareil, repetitions=100):
    """Temps moyen de prédiction d'une image, en millisecondes."""
    modele.to(appareil)
    modele.eval()
    image = torch.zeros(1, 3, 224, 224, device=appareil)
    with torch.no_grad():
        for _ in range(10):  # échauffement
            modele(image)
        if appareil == "cuda":
            torch.cuda.synchronize()
        debut = time.perf_counter()
        for _ in range(repetitions):
            modele(image)
        if appareil == "cuda":
            torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - debut) / repetitions
