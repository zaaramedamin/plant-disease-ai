"""Construit l'index du RAG à partir des fiches de documents/.

À relancer après chaque modification des fiches :
    python src/rag_indexation.py
"""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_FICHES = RACINE / "documents"
DOSSIER_INDEX = RACINE / "rag_index"

# Multilingue et jusqu'à 512 tokens (paraphrase-multilingual-MiniLM coupait 13 sections sur 43 à 128 tokens)
MODELE_EMBEDDING = "intfloat/multilingual-e5-small"
# Préfixes attendus par les modèles e5
PREFIXE_PASSAGE = "passage: "
PREFIXE_QUESTION = "query: "


def lire_fiche(chemin):
    """Une fiche : un en-tête (classe, nom, sources), une ligne '---', puis des sections '## '."""
    entete, corps = chemin.read_text(encoding="utf-8").split("\n---\n", 1)
    meta = {"classe": "", "nom": "", "sources": []}
    for ligne in entete.splitlines():
        cle, valeur = ligne.split(":", 1)
        valeur = valeur.strip()
        if cle == "source":
            titre, url = valeur.rsplit(" | ", 1)
            meta["sources"].append({"titre": titre.strip(), "url": url.strip()})
        else:
            meta[cle] = valeur
    return meta, corps


def decouper_en_morceaux(meta, corps):
    """Un morceau par section. Le nom de la maladie est répété dans chaque morceau,
    sinon une section « Traitement » seule ne dit pas de quelle maladie elle parle."""
    morceaux = []
    for section in corps.split("## ")[1:]:
        titre, _, texte = section.partition("\n")
        morceaux.append({
            "classe": meta["classe"],
            "nom": meta["nom"],
            "section": titre.strip(),
            "sources": meta["sources"],
            "texte": f"{meta['nom']} - {titre.strip()}\n{texte.strip()}",
        })
    return morceaux


def construire_index():
    morceaux = []
    for chemin in sorted(DOSSIER_FICHES.glob("*.md")):
        morceaux += decouper_en_morceaux(*lire_fiche(chemin))
    print(f"{len(morceaux)} morceaux lus dans {DOSSIER_FICHES.name}/")

    modele = SentenceTransformer(MODELE_EMBEDDING, device="cpu")
    # vecteurs normalisés : la similarité cosinus devient un simple produit scalaire
    embeddings = modele.encode([PREFIXE_PASSAGE + m["texte"] for m in morceaux], normalize_embeddings=True)

    DOSSIER_INDEX.mkdir(exist_ok=True)
    np.save(DOSSIER_INDEX / "embeddings.npy", embeddings)
    (DOSSIER_INDEX / "morceaux.json").write_text(
        json.dumps(morceaux, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Index sauvegardé dans {DOSSIER_INDEX.name}/ {embeddings.shape}")


if __name__ == "__main__":
    construire_index()
