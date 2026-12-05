"""CNN entraîné de zéro (modèle de base)."""

from torch import nn


def bloc_convolution(canaux_entree, canaux_sortie):
    return nn.Sequential(
        nn.Conv2d(canaux_entree, canaux_sortie, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(canaux_sortie),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class CNNMaison(nn.Module):
    def __init__(self, nb_classes=10):
        super().__init__()
        # 224 -> 112 -> 56 -> 28 -> 14
        self.extracteur = nn.Sequential(
            bloc_convolution(3, 32),
            bloc_convolution(32, 64),
            bloc_convolution(64, 128),
            bloc_convolution(128, 256),
        )
        self.classifieur = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, nb_classes),
        )

    def forward(self, images):
        return self.classifieur(self.extracteur(images))
