"""RAG : recherche dans les fiches, puis réponse rédigée par un LLM à partir des extraits trouvés.

Le fournisseur, la clé et le modèle du LLM sont lus dans le fichier .env (voir .env.example).
"""

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from rag_indexation import DOSSIER_INDEX, MODELE_EMBEDDING, PREFIXE_QUESTION

RACINE = Path(__file__).resolve().parent.parent
load_dotenv(RACINE / ".env")

# Les deux fournisseurs exposent une API compatible OpenAI
FOURNISSEURS = {
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "modele": "llama-3.3-70b-versatile",
        "secours": [],
    },
    "gemini": {
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "modele": "gemini-flash-latest",
        "secours": ["gemini-3.5-flash", "gemini-flash-lite-latest", "gemini-3.5-flash-lite"],
    },
}

# Mesuré avec e5 : questions sur la tomate entre 0,805 et 0,892, hors sujet entre 0,73 et 0,84.
# Le seuil écarte les cas évidents ; le LLM refuse les autres (HORS_SUJET).
SEUIL_PERTINENCE = 0.80

PAUSE_MODELE_EN_PANNE = 120  # s
DELAI_REPONSE_LLM = 12       # s

MARQUEUR_HORS_SUJET = "HORS_SUJET"
MESSAGE_HORS_SUJET = ("Je n'ai pas trouvé d'information fiable sur ce sujet dans mes fiches. "
                      "Je ne peux répondre qu'aux questions sur les maladies de la tomate. "
                      "Pour le reste, demandez conseil à un technicien agricole.")

MESSAGE_SYSTEME = """Tu es un assistant agricole qui aide des agriculteurs tunisiens à comprendre les maladies de la tomate.
Règles :
- Réponds en français, avec des mots simples et des phrases courtes.
- Appuie-toi UNIQUEMENT sur les extraits de fiches fournis. N'invente rien : pas de produit, de dose ou de conseil absent des extraits.
- Si la question n'a aucun rapport avec les maladies ou les ravageurs de la tomate, réponds uniquement par le mot HORS_SUJET (rien d'autre).
- Si la question parle de la tomate mais que les extraits ne contiennent pas la réponse, dis-le clairement et conseille de demander à un technicien agricole.
- Ne mets aucun numéro entre crochets : les sources sont affichées automatiquement sous ta réponse.
- Écris en texte simple : des phrases courtes ou une liste à puces. Pas de titres.
- Si les extraits parlent de produits (fongicides, etc.), rappelle de vérifier qu'ils sont autorisés en Tunisie et de lire l'étiquette."""


class RAG:
    # modèle LLM -> instant jusqu'auquel on ne l'essaie plus (partagé par toute l'API)
    modeles_en_pause = {}

    def __init__(self):
        self.embeddings = np.load(DOSSIER_INDEX / "embeddings.npy")
        self.morceaux = json.loads((DOSSIER_INDEX / "morceaux.json").read_text(encoding="utf-8"))
        self.modele = SentenceTransformer(MODELE_EMBEDDING, device="cpu")
        self.dernier_modele = None

    def chercher(self, question, classe=None, k=4):
        """Les k morceaux les plus proches de la question (dans la fiche de `classe` si elle est donnée)."""
        vecteur = self.modele.encode([PREFIXE_QUESTION + question], normalize_embeddings=True)[0]
        scores = self.embeddings @ vecteur
        if classe is not None:
            masque = np.array([m["classe"] == classe for m in self.morceaux])
            scores = np.where(masque, scores, -1.0)
        meilleurs = np.argsort(scores)[::-1][:k]
        return [{**self.morceaux[i], "score": float(scores[i])}
                for i in meilleurs if scores[i] > -1.0]

    def nom_maladie(self, classe):
        return next((m["nom"] for m in self.morceaux if m["classe"] == classe), classe)

    def repondre(self, question, classe=None, k=4):
        passages = [p for p in self.chercher(question, classe, k) if p["score"] >= SEUIL_PERTINENCE]
        if not passages:
            return self._hors_sujet()

        contexte = "\n\n".join(f"[{i}] {p['texte']}" for i, p in enumerate(passages, 1))
        reponse = self._appeler_llm(f"Extraits des fiches :\n{contexte}\n\nQuestion : {question}")
        if MARQUEUR_HORS_SUJET in reponse:
            return self._hors_sujet()

        # les renvois [n] désignent des extraits que l'utilisateur ne voit pas
        reponse = re.sub(r"\s*\[\d+\]", "", reponse).strip()
        return {"reponse": reponse, "sources": self._sources_uniques(passages),
                "passages": passages, "mode": "llm", "modele_llm": self.dernier_modele}

    def expliquer_maladie(self, classe):
        nom = self.nom_maladie(classe)
        question = (f"Explique simplement : {nom}. Quels sont les symptômes, "
                    f"les causes, le traitement et la prévention ?")
        return self.repondre(question, classe=classe, k=5)

    @staticmethod
    def _hors_sujet():
        return {"reponse": MESSAGE_HORS_SUJET, "sources": [], "passages": [], "mode": "hors_sujet"}

    @staticmethod
    def _sources_uniques(passages):
        vues, resultat = set(), []
        for p in passages:
            for s in p["sources"]:
                if s["url"] not in vues:
                    vues.add(s["url"])
                    resultat.append(s)
        return resultat

    def _modeles_a_essayer(self, config):
        principal = os.getenv("LLM_MODELE") or config["modele"]
        secours = os.getenv("LLM_MODELES_SECOURS")
        secours = [m.strip() for m in secours.split(",") if m.strip()] if secours else config["secours"]
        tous = list(dict.fromkeys([principal, *secours]))
        maintenant = time.time()
        disponibles = [m for m in tous if self.modeles_en_pause.get(m, 0) <= maintenant]
        return disponibles or tous

    def _appeler_llm(self, message):
        cle = os.getenv("LLM_CLE_API")
        if not cle:
            raise RuntimeError("LLM_CLE_API est vide : ajoute ta clé API dans le fichier .env")
        nom = os.getenv("LLM_FOURNISSEUR", "groq").lower()
        if nom not in FOURNISSEURS:
            raise ValueError(f"LLM_FOURNISSEUR doit être parmi {list(FOURNISSEURS)}")
        config = FOURNISSEURS[nom]
        messages = [{"role": "system", "content": MESSAGE_SYSTEME},
                    {"role": "user", "content": message}]

        # Modèle saturé (503), quota dépassé (429) ou retiré (404) : on passe tout de suite au suivant
        # et on le met en pause, pour ne pas le réessayer à chaque question.
        derniere_erreur = None
        for modele in self._modeles_a_essayer(config):
            try:
                reponse = requests.post(config["url"], headers={"Authorization": f"Bearer {cle}"},
                                        json={"model": modele, "temperature": 0.2, "messages": messages},
                                        timeout=DELAI_REPONSE_LLM)
            except (requests.Timeout, requests.ConnectionError) as erreur:
                derniere_erreur = erreur
                self._mettre_en_pause(modele, type(erreur).__name__)
                continue
            if reponse.status_code in (404, 429, 503):
                derniere_erreur = requests.HTTPError(f"{reponse.status_code} pour {modele}", response=reponse)
                self._mettre_en_pause(modele, reponse.status_code)
                continue
            reponse.raise_for_status()  # autre erreur (clé invalide...) : inutile d'essayer les autres
            self.dernier_modele = modele
            return reponse.json()["choices"][0]["message"]["content"]
        raise derniere_erreur

    def _mettre_en_pause(self, modele, raison):
        print(f"[LLM] {modele} indisponible ({raison}), modèle suivant")
        self.modeles_en_pause[modele] = time.time() + PAUSE_MODELE_EN_PANNE


if __name__ == "__main__":
    rag = RAG()
    resultat = rag.expliquer_maladie("Tomato___Late_blight")
    print(resultat["reponse"])
    for s in resultat["sources"]:
        print(f"- {s['titre']} : {s['url']}")
