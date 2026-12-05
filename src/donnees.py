"""Chargement des images (même préparation pour les deux modèles et pour l'API)."""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

RACINE = Path(__file__).resolve().parent.parent
FICHIER_SPLIT = RACINE / "data" / "split.csv"

SEED = 42
TAILLE_IMAGE = 224
TAILLE_BATCH = 32  # passer à 16 en cas de "out of memory"

# Statistiques d'ImageNet (attendues par MobileNet pré-entraîné)
MOYENNE = [0.485, 0.456, 0.406]
ECART_TYPE = [0.229, 0.224, 0.225]

# Augmentation sur le train uniquement. Pas de changement de teinte : la couleur des taches est un indice.
transformation_train = transforms.Compose([
    transforms.RandomResizedCrop(TAILLE_IMAGE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MOYENNE, ECART_TYPE),
])

transformation_eval = transforms.Compose([
    transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
    transforms.ToTensor(),
    transforms.Normalize(MOYENNE, ECART_TYPE),
])


def lire_split():
    with open(FICHIER_SPLIT, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lire_classes():
    """Classes triées : l'indice dans la liste est le numéro de la classe."""
    return sorted({ligne["classe"] for ligne in lire_split()})


class DatasetTomates(Dataset):
    def __init__(self, jeu, transformation):
        numero_de = {classe: i for i, classe in enumerate(lire_classes())}
        self.exemples = [(RACINE / l["chemin"], numero_de[l["classe"]])
                         for l in lire_split() if l["jeu"] == jeu]
        self.transformation = transformation

    def __len__(self):
        return len(self.exemples)

    def __getitem__(self, i):
        chemin, numero = self.exemples[i]
        with Image.open(chemin) as image:
            image = image.convert("RGB")
        return self.transformation(image), numero


def creer_dataloaders(taille_batch=TAILLE_BATCH, num_workers=4):
    chargeurs = {}
    for jeu in ("train", "val", "test"):
        est_train = jeu == "train"
        dataset = DatasetTomates(jeu, transformation_train if est_train else transformation_eval)
        chargeurs[jeu] = DataLoader(
            dataset,
            batch_size=taille_batch,
            shuffle=est_train,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            generator=torch.Generator().manual_seed(SEED),
        )
    return chargeurs
