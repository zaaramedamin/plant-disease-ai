"""API du diagnostic. Lancer depuis src/ : uvicorn api:app --reload  (doc : http://127.0.0.1:8000/docs)"""

import io
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from donnees import RACINE, transformation_eval
from evaluation import charger_cnn, charger_mobilenet
from rag import RAG

# id -> (nom affiché, chargement, fichier, description). Scores : rapport/comparaison_tableau.csv
MODELES = {
    "mobilenet": ("MobileNet", charger_mobilenet, RACINE / "models" / "mobilenet.pt",
                  "Transfer learning · 98,6 % sur le test"),
    "cnn": ("CNN fait maison", charger_cnn, RACINE / "models" / "cnn_maison.pt",
            "Entraîné de zéro · 95,0 % sur le test"),
}

CONFIANCE_MIN = 0.70
TAILLE_MAX_PHOTO = 10 * 1024 * 1024
MESSAGE_INDISPONIBLE = "momentanément indisponible (service de réponse saturé ou hors ligne). Réessayez dans un instant."

etat = {}


@asynccontextmanager
async def cycle_de_vie(app):
    etat["modeles"] = {}
    for identifiant, (_, charger, chemin, _) in MODELES.items():
        modele, sauvegarde = charger(chemin)
        etat["modeles"][identifiant] = modele
        if etat.setdefault("classes", sauvegarde["classes"]) != sauvegarde["classes"]:
            raise RuntimeError("Les modèles n'ont pas été entraînés avec les mêmes classes")
    etat["rag"] = RAG()
    yield
    etat.clear()


app = FastAPI(title="Diagnostic des maladies de la tomate", lifespan=cycle_de_vie)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def lire_image(photo):
    contenu = photo.file.read(TAILLE_MAX_PHOTO + 1)
    if len(contenu) > TAILLE_MAX_PHOTO:
        raise HTTPException(413, "Photo trop lourde (maximum 10 Mo).")
    try:
        image = Image.open(io.BytesIO(contenu))
        # photos de téléphone : appliquer l'orientation EXIF, sinon l'image arrive couchée
        return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Le fichier n'est pas une image valide.")


@app.get("/modeles")
def liste_modeles():
    return [{"id": identifiant, "nom": nom, "detail": detail}
            for identifiant, (nom, _, _, detail) in MODELES.items()]


@app.post("/predire")
def predire(photo: UploadFile = File(...), modele: str = Form("mobilenet"),
            avec_explication: bool = Form(True)):
    if modele not in MODELES:
        raise HTTPException(400, f"Modèle inconnu. Choix possibles : {list(MODELES)}")

    tenseur = transformation_eval(lire_image(photo)).unsqueeze(0)
    with torch.no_grad():
        probabilites = torch.softmax(etat["modeles"][modele](tenseur), dim=1)[0]

    rag, classes = etat["rag"], etat["classes"]
    top3 = [{"classe": classes[i], "nom": rag.nom_maladie(classes[i]), "confiance": round(float(p), 4)}
            for p, i in zip(*probabilites.topk(3))]
    resultat = {"modele": modele, "prediction": top3[0], "top3": top3,
                "confiance_faible": top3[0]["confiance"] < CONFIANCE_MIN,
                "message": None, "explication": None}

    if resultat["confiance_faible"]:
        # pas d'explication : on n'affiche pas avec assurance un résultat incertain
        resultat["message"] = (
            f"Attention : le modèle n'est sûr qu'à {top3[0]['confiance']:.0%}. Le résultat est "
            "incertain. Reprenez une photo plus nette (une seule feuille, bien éclairée, sur fond "
            "simple) ou demandez l'avis d'un technicien agricole.")
    elif avec_explication:
        try:
            resultat["explication"] = rag.expliquer_maladie(top3[0]["classe"])
        except Exception as erreur:
            print(f"[RAG] explication indisponible : {type(erreur).__name__}: {erreur}")
            resultat["message"] = "La prédiction est faite, mais l'explication est " + MESSAGE_INDISPONIBLE
    return resultat


class QuestionChat(BaseModel):
    question: str
    classe: str | None = None  # limite la recherche à la fiche de cette maladie


@app.post("/chat")
def chat(corps: QuestionChat):
    if not corps.question.strip():
        raise HTTPException(400, "La question est vide.")
    if corps.classe is not None and corps.classe not in etat["classes"]:
        raise HTTPException(400, "Classe inconnue.")
    try:
        return etat["rag"].repondre(corps.question, classe=corps.classe)
    except Exception as erreur:
        print(f"[RAG] chat indisponible : {type(erreur).__name__}: {erreur}")
        raise HTTPException(502, "Le service de réponse est " + MESSAGE_INDISPONIBLE)
