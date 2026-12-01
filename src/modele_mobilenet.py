"""MobileNetV3-Small avec transfer learning."""

from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class MobileNetTomates(nn.Module):
    def __init__(self, nb_classes=10, pre_entraine=True):
        """pre_entraine=True : on part des poids appris sur ImageNet.

        pre_entraine=False : réseau vide, utilisé pour recharger notre modèle sauvegardé.
        """
        super().__init__()
        poids = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pre_entraine else None
        self.reseau = mobilenet_v3_small(weights=poids)

        # La dernière couche donnait 1000 classes (ImageNet) : on la remplace par nos 10 classes
        nb_entrees = self.reseau.classifier[-1].in_features
        self.reseau.classifier[-1] = nn.Linear(nb_entrees, nb_classes)

        self.extracteur_gele = False

    def geler_extracteur(self):
        """Phase 1 : l'extracteur n'apprend pas, seule la partie « décision » apprend."""
        self.extracteur_gele = True
        for parametre in self.reseau.features.parameters():
            parametre.requires_grad = False

    def degeler_extracteur(self):
        """Phase 2 : tout le réseau apprend."""
        self.extracteur_gele = False
        for parametre in self.reseau.features.parameters():
            parametre.requires_grad = True

    def train(self, mode=True):
        """PyTorch appelle cette méthode pour passer en mode entraînement ou évaluation."""
        super().train(mode)
        if self.extracteur_gele:
            # Sans cela, les couches BatchNorm de l'extracteur changeraient même gelé
            self.reseau.features.eval()
        return self

    def forward(self, images):
        return self.reseau(images)
