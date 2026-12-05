# Docteur Tomate

Diagnostic des maladies de la tomate à partir d'une photo de feuille, avec explication et conseils de lutte.

## Sommaire

- [Principe](#principe)
- [Résultats](#résultats)
- [Limites](#limites)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Lancer l'application](#lancer-lapplication)
- [Réentraîner les modèles](#réentraîner-les-modèles)
- [Tests](#tests)
- [Fonctionnement du RAG](#fonctionnement-du-rag)

## Principe

1. **Classification** : un modèle de vision reconnaît la maladie (9 maladies + feuille saine) et donne un niveau de confiance. Si la confiance est faible (< 70 %), l'interface le dit clairement.
2. **RAG** : un assistant explique la maladie et les gestes de lutte à partir de fiches techniques agricoles, en citant ses sources.
3. **Interface web** : envoi de la photo, choix du modèle, résultat, et chat pour poser des questions.

Deux modèles sont entraînés sur les mêmes données avec la même séparation train / validation / test, puis comparés :

- un **CNN fait maison**, entraîné de zéro ;
- **MobileNetV3-Small**, avec transfer learning.

## Résultats

Jeu de test : 1622 images.

| | CNN maison | MobileNetV3-Small |
|---|---|---|
| Accuracy | 95,01 % | 98,58 % |
| F1-score macro | 0,950 | 0,986 |
| Erreurs | 81 | 23 |
| Paramètres | 391 466 | 1 528 106 |
| Entraînement (RTX 4050) | 8,6 min, 25 époques | 3,7 min, 5 + 10 époques |

Matrices de confusion, courbes et exemples d'erreurs : `main.ipynb` et dossier `rapport/`.

## Limites

- Les images viennent de PlantVillage : photos de laboratoire sur fond uni. Ces scores ne garantissent rien sur des photos prises au champ.
- Le modèle choisit toujours l'une des 10 classes, même si la photo n'est pas une feuille de tomate.
- Les fiches du RAG ne donnent aucune dose de produit : elles renvoient vers un technicien agricole.

## Structure du projet

```
src/
  donnees.py            chargement des images et transformations
  modele_cnn.py         CNN maison
  modele_mobilenet.py   MobileNetV3-Small (extracteur gelable)
  entrainement.py       boucle d'entraînement commune
  evaluation.py         rechargement des modèles et prédiction
  rag_indexation.py     construction de l'index des fiches
  rag.py                recherche + réponse du LLM
  api.py                API FastAPI
frontend/               interface React (Vite)
documents/              fiches techniques (une par classe)
rag_index/              index du RAG
models/                 modèles entraînés (.pt)
data/split.csv          séparation train / validation / test (70 / 15 / 15)
rapport/                figures et tableaux de la comparaison
tests/                  tests de l'API et du RAG
main.ipynb              exploration, entraînement, comparaison
```

## Installation

Prérequis : Python 3.13 et Node.js 18 ou plus.

```bash
python -m venv venv
venv\Scripts\activate        # Linux / macOS : source venv/bin/activate

# PyTorch avec GPU NVIDIA (CUDA 12.8)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt

cd frontend
npm install
```

Ensuite, copier `.env.example` en `.env` et renseigner une clé API Gemini ou Groq (utilisée par le RAG).

## Lancer l'application

Les modèles entraînés sont déjà dans `models/`. Dans deux terminaux :

```bash
# 1. API (depuis src/)
cd src
uvicorn api:app --reload

# 2. Interface (depuis frontend/)
cd frontend
npm run dev
```

- Interface : http://localhost:5173
- Documentation de l'API : http://127.0.0.1:8000/docs

Pour essayer l'interface sans l'API, mettre `VITE_MODE_DEMO=true` dans `frontend/.env.development` (réponses simulées).

## Réentraîner les modèles

1. Télécharger le dataset de tomates PlantVillage (Kaggle : 10 classes, dossiers `train/` et `val/`) dans `data/tomato/`.
2. Ouvrir `main.ipynb` et mettre `REENTRAINER = True`.

`data/split.csv` fixe la séparation utilisée. Elle se fait par feuille d'origine : une photo et ses copies augmentées restent dans le même jeu, pour éviter qu'une image de test ressemble à une image d'entraînement.

Après une modification des fiches de `documents/`, reconstruire l'index du RAG :

```bash
python src/rag_indexation.py
```

## Tests

```bash
python -m unittest discover -s tests -v
```

Le LLM est simulé dans les tests : aucune clé API ni connexion n'est nécessaire.

## Fonctionnement du RAG

1. Chaque fiche est découpée par section (cause, symptômes, traitement…), puis encodée avec `intfloat/multilingual-e5-small`.
2. La recherche se limite à la fiche de la maladie détectée. Un seuil de similarité écarte les questions sans rapport.
3. Le LLM répond uniquement à partir des extraits retrouvés et cite ses sources.
4. Si un modèle LLM est saturé ou hors quota, l'API passe automatiquement au modèle de secours suivant.
