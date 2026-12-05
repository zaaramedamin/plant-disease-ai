"""MobileNetV3-Small pré-entraîné sur ImageNet, adapté à nos classes."""

from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetTomates(nn.Module):
    def __init__(self, nb_classes=10, pre_entraine=True):
        # pre_entraine=False sert seulement à recharger un modèle déjà sauvegardé
        super().__init__()
        poids = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pre_entraine else None
        self.reseau = mobilenet_v3_small(weights=poids)
        self.reseau.classifier[-1] = nn.Linear(self.reseau.classifier[-1].in_features, nb_classes)
        self.extracteur_gele = False

    def geler_extracteur(self):
        self.extracteur_gele = True
        for parametre in self.reseau.features.parameters():
            parametre.requires_grad = False

    def degeler_extracteur(self):
        self.extracteur_gele = False
        for parametre in self.reseau.features.parameters():
            parametre.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        if self.extracteur_gele:
            # sinon les BatchNorm de l'extracteur continuent de mettre à jour leurs statistiques
            self.reseau.features.eval()
        return self

    def forward(self, images):
        return self.reseau(images)
