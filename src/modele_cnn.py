"""Le CNN fait maison (modèle de base), entraîné de zéro."""

from torch import nn


def bloc_convolution(canaux_entree, canaux_sortie):
    """Un bloc : convolution -> normalisation -> ReLU -> réduction de taille."""
    return nn.Sequential(
        # filtres de 3x3 pixels ; padding=1 garde la même hauteur et largeur
        nn.Conv2d(canaux_entree, canaux_sortie, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(canaux_sortie),   # stabilise l'apprentissage
        nn.ReLU(),                       # remplace les valeurs négatives par 0
        nn.MaxPool2d(2),                 # divise la hauteur et la largeur par 2
    )


class CNNMaison(nn.Module):
    def __init__(self, nb_classes=10):
        super().__init__()
        # Partie 1 : trouver des motifs. Taille de l'image : 224 -> 112 -> 56 -> 28 -> 14
        self.extracteur = nn.Sequential(
            bloc_convolution(3, 32),      # entrée : 3 couleurs
            bloc_convolution(32, 64),
            bloc_convolution(64, 128),
            bloc_convolution(128, 256),
        )
        # Partie 2 : décider de la classe
        self.classifieur = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),      # moyenne de chacune des 256 cartes -> 256 nombres
            nn.Flatten(),
            nn.Dropout(0.3),              # éteint 30 % des valeurs au hasard (contre le surapprentissage)
            nn.Linear(256, nb_classes),   # un score par classe
        )

    def forward(self, images):
        """Le chemin que suivent les images dans le réseau."""
        return self.classifieur(self.extracteur(images))
