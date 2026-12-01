"""Chargement des images de tomates.

Ce fichier est utilisé par les DEUX modèles (CNN maison et MobileNet) :
ils reçoivent ainsi des images préparées de la même façon.
"""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Dossier du projet (le parent de src/), pour trouver les fichiers quel que soit le dossier de lancement
RACINE = Path(__file__).resolve().parent.parent
FICHIER_SPLIT = RACINE / "data" / "split.csv"

SEED = 42
TAILLE_IMAGE = 224   # les images font 256x256 sur le disque
TAILLE_BATCH = 32    # à baisser à 16 en cas d'erreur « out of memory »

# Moyenne et écart-type des couleurs (rouge, vert, bleu) d'ImageNet,
# le dataset sur lequel MobileNet a été pré-entraîné
MOYENNE = [0.485, 0.456, 0.406]
ECART_TYPE = [0.229, 0.224, 0.225]

# Transformations du TRAIN : avec augmentation (tirée au hasard à chaque lecture de l'image)
transformation_train = transforms.Compose([
    # zoom : on découpe une zone (80 % à 100 % de la surface), puis on la redimensionne
    transforms.RandomResizedCrop(TAILLE_IMAGE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),          # miroir gauche-droite (une fois sur deux)
    transforms.RandomVerticalFlip(),            # miroir haut-bas (une fois sur deux)
    transforms.RandomRotation(20),              # rotation entre -20 et +20 degrés (coins noirs)
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # luminosité et contraste
    transforms.ToTensor(),                      # image -> tenseur de nombres entre 0 et 1
    transforms.Normalize(MOYENNE, ECART_TYPE),  # (valeur - moyenne) / écart-type
])

# Transformations de VALIDATION et TEST : aucun hasard, l'image est toujours préparée pareil
transformation_eval = transforms.Compose([
    transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),
    transforms.ToTensor(),
    transforms.Normalize(MOYENNE, ECART_TYPE),
])


def lire_split():
    """Lit data/split.csv : une ligne (un dictionnaire) par image."""
    with open(FICHIER_SPLIT, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def lire_classes():
    """Liste triée des classes. La position dans la liste est le numéro de la classe."""
    return sorted({ligne["classe"] for ligne in lire_split()})


class DatasetTomates(Dataset):
    """Les images d'un jeu (« train », « val » ou « test »).

    PyTorch a besoin de deux méthodes : combien d'images (__len__)
    et comment obtenir l'image numéro i (__getitem__).
    """

    def __init__(self, jeu, transformation):
        classes = lire_classes()
        numero_de = {classe: numero for numero, classe in enumerate(classes)}
        # On garde seulement le chemin et le numéro de classe : les images ne sont PAS chargées ici
        self.exemples = [(RACINE / l["chemin"], numero_de[l["classe"]])
                         for l in lire_split() if l["jeu"] == jeu]
        self.transformation = transformation

    def __len__(self):
        return len(self.exemples)

    def __getitem__(self, i):
        chemin, numero = self.exemples[i]
        with Image.open(chemin) as image:   # l'image est lue seulement quand on la demande
            image = image.convert("RGB")
        return self.transformation(image), numero


def creer_dataloaders(taille_batch=TAILLE_BATCH, num_workers=4):
    """Crée les trois DataLoader (train, val, test).

    num_workers : nombre de processus qui préparent les images en parallèle.
    """
    chargeurs = {}
    for jeu in ("train", "val", "test"):
        est_train = jeu == "train"
        dataset = DatasetTomates(jeu, transformation_train if est_train else transformation_eval)
        chargeurs[jeu] = DataLoader(
            dataset,
            batch_size=taille_batch,
            shuffle=est_train,   # on mélange seulement le train
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),   # accélère la copie vers le GPU
            persistent_workers=num_workers > 0,     # évite de relancer les processus à chaque époque
            generator=torch.Generator().manual_seed(SEED),  # même hasard à chaque lancement
        )
    return chargeurs
