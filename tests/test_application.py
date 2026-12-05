"""Tests de l'API et du RAG. Le LLM est simulé : aucun appel réseau.

    python -m unittest discover -s tests -v
"""

import csv
import io
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "src"))

from fastapi.testclient import TestClient   # noqa: E402
from PIL import Image                       # noqa: E402

import api                                  # noqa: E402
import rag as module_rag                    # noqa: E402

LATE_BLIGHT = "Tomato___Late_blight"
FAUSSE_REPONSE_BRUTE = "Réponse de test [1] avec renvois [2]."
FAUSSE_REPONSE = "Réponse de test avec renvois."  # renvois [n] retirés


def une_image_par_classe():
    """{classe: chemin} d'une image du jeu de test par classe."""
    resultat = {}
    with open(RACINE / "data" / "split.csv", newline="", encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            if ligne["jeu"] == "test" and ligne["classe"] not in resultat:
                resultat[ligne["classe"]] = RACINE / ligne["chemin"]
    return resultat


def envoyer(client, chemin, modele="mobilenet", **options):
    with open(chemin, "rb") as f:
        return client.post("/predire", files={"photo": ("feuille.jpg", f, "image/jpeg")},
                           data={"modele": modele, **options})


class TestAvecModeles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contexte = TestClient(api.app)
        cls.client = cls.contexte.__enter__()
        cls.images = une_image_par_classe()

    @classmethod
    def tearDownClass(cls):
        cls.contexte.__exit__(None, None, None)

    def setUp(self):
        patch = mock.patch.object(module_rag.RAG, "_appeler_llm", return_value=FAUSSE_REPONSE_BRUTE)
        self.faux_llm = patch.start()
        self.addCleanup(patch.stop)

    def test_liste_des_modeles(self):
        r = self.client.get("/modeles")
        self.assertEqual(r.status_code, 200)
        self.assertEqual({m["id"] for m in r.json()}, {"mobilenet", "cnn"})
        for m in r.json():
            self.assertTrue(m["nom"] and m["detail"])

    def test_les_deux_modeles_reconnaissent_une_photo_par_classe(self):
        attendu = {"mobilenet": 9, "cnn": 8}
        for modele, minimum in attendu.items():
            with self.subTest(modele=modele):
                bons = 0
                for classe, chemin in self.images.items():
                    r = envoyer(self.client, chemin, modele, avec_explication="false")
                    self.assertEqual(r.status_code, 200)
                    corps = r.json()
                    self.assertEqual(len(corps["top3"]), 3)
                    self.assertLessEqual(sum(t["confiance"] for t in corps["top3"]), 1.0001)
                    bons += corps["prediction"]["classe"] == classe
                self.assertGreaterEqual(bons, minimum, f"{modele} : {bons}/10")

    def test_reponse_avec_explication(self):
        r = envoyer(self.client, self.images[LATE_BLIGHT])
        corps = r.json()
        self.assertEqual(corps["prediction"]["classe"], LATE_BLIGHT)
        self.assertFalse(corps["confiance_faible"])
        self.assertEqual(corps["explication"]["reponse"], FAUSSE_REPONSE)
        self.assertGreaterEqual(len(corps["explication"]["sources"]), 1)
        self.assertTrue(all(s["url"].startswith("http") for s in corps["explication"]["sources"]))

    def test_sans_explication_le_llm_nest_pas_appele(self):
        envoyer(self.client, self.images[LATE_BLIGHT], avec_explication="false")
        self.faux_llm.assert_not_called()

    def test_confiance_faible_pas_d_explication_et_message_clair(self):
        with mock.patch.object(api, "CONFIANCE_MIN", 1.01):
            corps = envoyer(self.client, self.images[LATE_BLIGHT]).json()
        self.assertTrue(corps["confiance_faible"])
        self.assertIsNone(corps["explication"])
        self.assertIn("incertain", corps["message"])
        self.faux_llm.assert_not_called()

    def test_llm_en_panne_la_prediction_reste_disponible(self):
        self.faux_llm.side_effect = TimeoutError("hors ligne")
        r = envoyer(self.client, self.images[LATE_BLIGHT])
        corps = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(corps["prediction"]["classe"], LATE_BLIGHT)
        self.assertIsNone(corps["explication"])
        self.assertIn("indisponible", corps["message"])

    def test_modele_inconnu(self):
        self.assertEqual(envoyer(self.client, self.images[LATE_BLIGHT], modele="inconnu").status_code, 400)

    def test_fichier_qui_n_est_pas_une_image(self):
        r = self.client.post("/predire", files={"photo": ("a.jpg", b"ceci n'est pas une image", "image/jpeg")})
        self.assertEqual(r.status_code, 400)

    def test_photo_trop_lourde(self):
        gros = b"\xff\xd8" + b"0" * (api.TAILLE_MAX_PHOTO + 10)
        r = self.client.post("/predire", files={"photo": ("gros.jpg", gros, "image/jpeg")})
        self.assertEqual(r.status_code, 413)

    def test_photo_de_telephone_avec_rotation_exif(self):
        # On vérifie l'image reçue par le modèle, pas la prédiction : entraîné avec des rotations,
        # il reconnaît souvent une feuille couchée, ce qui cacherait le défaut.
        droite = Image.open(self.images[LATE_BLIGHT]).convert("RGB").crop((0, 0, 256, 160))
        couchee = droite.rotate(90, expand=True)
        exif = Image.Exif()
        exif[0x0112] = 8  # orientation : rotation de 90°
        tampon = io.BytesIO()
        couchee.save(tampon, format="JPEG", quality=95, exif=exif)

        tailles_vues = []
        vraie_transformation = api.transformation_eval

        def espionne(image):
            tailles_vues.append(image.size)
            return vraie_transformation(image)

        with mock.patch.object(api, "transformation_eval", espionne):
            r = self.client.post("/predire", files={"photo": ("f.jpg", tampon.getvalue(), "image/jpeg")},
                                 data={"modele": "mobilenet", "avec_explication": "false"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(tailles_vues, [(256, 160)])

    def test_image_png_avec_transparence(self):
        tampon = io.BytesIO()
        Image.open(self.images[LATE_BLIGHT]).convert("RGBA").save(tampon, format="PNG")
        r = self.client.post("/predire", files={"photo": ("f.png", tampon.getvalue(), "image/png")},
                             data={"avec_explication": "false"})
        self.assertEqual(r.status_code, 200)

    def test_chat_repond_avec_sources(self):
        r = self.client.post("/chat", json={"question": "Comment traiter cette maladie ?", "classe": LATE_BLIGHT})
        corps = r.json()
        self.assertEqual(r.status_code, 200)
        self.assertEqual(corps["reponse"], FAUSSE_REPONSE)
        self.assertGreaterEqual(len(corps["sources"]), 1)
        self.assertTrue(all(p["classe"] == LATE_BLIGHT for p in corps["passages"]))

    def test_chat_question_vide(self):
        self.assertEqual(self.client.post("/chat", json={"question": "   "}).status_code, 400)

    def test_chat_classe_inconnue(self):
        self.assertEqual(self.client.post("/chat", json={"question": "a ?", "classe": "n'importe quoi"}).status_code, 400)

    def test_chat_question_evidemment_hors_sujet_sans_appeler_le_llm(self):
        r = self.client.post("/chat", json={"question": "Quelle est la capitale de la France ?", "classe": LATE_BLIGHT})
        self.assertEqual(r.json()["mode"], "hors_sujet")
        self.assertEqual(r.json()["sources"], [])
        self.faux_llm.assert_not_called()

    def test_chat_le_llm_juge_la_question_hors_sujet(self):
        self.faux_llm.return_value = "HORS_SUJET"
        r = self.client.post("/chat", json={"question": "Comment soigner la grippe ?", "classe": LATE_BLIGHT})
        corps = r.json()
        self.assertEqual(corps["mode"], "hors_sujet")
        self.assertEqual(corps["sources"], [])
        self.assertNotIn("HORS_SUJET", corps["reponse"])

    def test_chat_llm_en_panne(self):
        self.faux_llm.side_effect = TimeoutError("hors ligne")
        r = self.client.post("/chat", json={"question": "Comment traiter cette maladie ?", "classe": LATE_BLIGHT})
        self.assertEqual(r.status_code, 502)
        self.assertIn("indisponible", r.json()["detail"])


class TestRecherche(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = module_rag.RAG()

    def test_la_bonne_fiche_sort_en_premier(self):
        cas = [
            ("Comment traiter le mildiou ?", "Tomato___Late_blight"),
            ("Mes feuilles jaunissent et s'enroulent en cuillère", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
            ("taches brunes avec des anneaux concentriques", "Tomato___Early_blight"),
            ("feutrage brun olive sous les feuilles", "Tomato___Leaf_Mold"),
            ("petites taches rondes au centre gris avec des points noirs", "Tomato___Septoria_leaf_spot"),
            ("je vois de fines toiles sous les feuilles", "Tomato___Spider_mites Two-spotted_spider_mite"),
            ("feuilles avec une mosaïque vert clair et vert foncé", "Tomato___Tomato_mosaic_virus"),
            ("maladie causée par Xanthomonas", "Tomato___Bacterial_spot"),
            ("Phytoseiulus contre les acariens", "Tomato___Spider_mites Two-spotted_spider_mite"),
            ("bonnes pratiques pour garder mes plants sains", "Tomato___healthy"),
        ]
        for question, attendu in cas:
            with self.subTest(question=question):
                self.assertEqual(self.rag.chercher(question, k=1)[0]["classe"], attendu)

    def test_la_recherche_limitee_a_une_classe_ne_sort_que_cette_classe(self):
        for p in self.rag.chercher("Comment traiter ?", classe=LATE_BLIGHT, k=5):
            self.assertEqual(p["classe"], LATE_BLIGHT)

    def test_questions_evidentes_hors_sujet_sous_le_seuil(self):
        for q in ["Quelle est la capitale de la France ?", "Qui a gagné la coupe du monde ?",
                  "Écris un programme Python", "Donne-moi une blague"]:
            with self.subTest(question=q):
                meilleur = self.rag.chercher(q, classe=LATE_BLIGHT, k=1)[0]["score"]
                self.assertLess(meilleur, module_rag.SEUIL_PERTINENCE)

    def test_questions_normales_au_dessus_du_seuil(self):
        for q in ["Comment traiter cette maladie ?", "Comment l'éviter la prochaine fois ?",
                  "Quel fongicide et quelle dose ?", "Puis-je manger les tomates ?", "Est-ce contagieux ?"]:
            with self.subTest(question=q):
                meilleur = self.rag.chercher(q, classe=LATE_BLIGHT, k=1)[0]["score"]
                self.assertGreaterEqual(meilleur, module_rag.SEUIL_PERTINENCE)


class TestCoherence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(RACINE / "data" / "split.csv", newline="", encoding="utf-8") as f:
            cls.classes = sorted({l["classe"] for l in csv.DictReader(f)})

    def test_dix_classes(self):
        self.assertEqual(len(self.classes), 10)

    def test_chaque_classe_a_une_fiche_avec_des_sources(self):
        rag = module_rag.RAG()
        for classe in self.classes:
            with self.subTest(classe=classe):
                morceaux = [m for m in rag.morceaux if m["classe"] == classe]
                self.assertGreaterEqual(len(morceaux), 2)
                self.assertGreaterEqual(len(morceaux[0]["sources"]), 1)
                self.assertTrue(all(s["url"].startswith("http") for s in morceaux[0]["sources"]))

    def test_l_index_correspond_aux_fiches(self):
        # échoue si une fiche a été modifiée sans relancer rag_indexation.py
        from rag_indexation import DOSSIER_FICHES, decouper_en_morceaux, lire_fiche
        attendus = sum(len(decouper_en_morceaux(*lire_fiche(c))) for c in DOSSIER_FICHES.glob("*.md"))
        rag = module_rag.RAG()
        self.assertEqual(len(rag.morceaux), attendus)
        self.assertEqual(rag.embeddings.shape[0], attendus)

    def test_le_front_connait_les_dix_classes(self):
        texte = (RACINE / "frontend" / "src" / "maladies.js").read_text(encoding="utf-8")
        bloc = texte[texte.index("MALADIES = {"):texte.index("};")]
        cles = set(re.findall(r'^\s*"?(Tomato___[^":]+)"?\s*:', bloc, flags=re.M))
        self.assertEqual(cles, set(self.classes))

    def test_les_modeles_ont_ete_entraines_avec_les_memes_classes(self):
        import torch
        for fichier in ("mobilenet.pt", "cnn_maison.pt"):
            with self.subTest(modele=fichier):
                sauvegarde = torch.load(RACINE / "models" / fichier, map_location="cpu")
                self.assertEqual(sauvegarde["classes"], self.classes)


class TestSecoursLLM(unittest.TestCase):
    def setUp(self):
        self.rag = module_rag.RAG.__new__(module_rag.RAG)  # sans charger l'index
        env = {"LLM_CLE_API": "cle-de-test", "LLM_FOURNISSEUR": "gemini", "LLM_MODELE": "modele-A",
               "LLM_MODELES_SECOURS": "modele-B,modele-C"}
        patch = mock.patch.dict("os.environ", env)
        patch.start()
        self.addCleanup(patch.stop)
        module_rag.RAG.modeles_en_pause.clear()
        self.addCleanup(module_rag.RAG.modeles_en_pause.clear)

    @staticmethod
    def reponse(code, texte="ok"):
        r = mock.Mock(status_code=code)
        r.json.return_value = {"choices": [{"message": {"content": texte}}]}
        r.raise_for_status.side_effect = None if code == 200 else module_rag.requests.HTTPError(str(code))
        return r

    def modeles_appeles(self, faux_post):
        return [appel.kwargs["json"]["model"] for appel in faux_post.call_args_list]

    def test_modele_sature_on_passe_au_suivant(self):
        with mock.patch.object(module_rag.requests, "post",
                               side_effect=[self.reponse(503), self.reponse(429), self.reponse(200, "réponse de C")]) as post:
            self.assertEqual(self.rag._appeler_llm("question"), "réponse de C")
        self.assertEqual(self.modeles_appeles(post), ["modele-A", "modele-B", "modele-C"])
        self.assertEqual(self.rag.dernier_modele, "modele-C")

    def test_pas_de_reponse_on_passe_au_suivant(self):
        with mock.patch.object(module_rag.requests, "post",
                               side_effect=[module_rag.requests.Timeout(), self.reponse(200, "réponse de B")]) as post:
            self.assertEqual(self.rag._appeler_llm("question"), "réponse de B")
        self.assertEqual(self.modeles_appeles(post), ["modele-A", "modele-B"])

    def test_le_premier_modele_suffit(self):
        with mock.patch.object(module_rag.requests, "post", return_value=self.reponse(200, "réponse de A")) as post:
            self.assertEqual(self.rag._appeler_llm("question"), "réponse de A")
        self.assertEqual(self.modeles_appeles(post), ["modele-A"])

    def test_tous_satures_erreur_claire(self):
        with mock.patch.object(module_rag.requests, "post", return_value=self.reponse(503)) as post:
            with self.assertRaises(module_rag.requests.HTTPError):
                self.rag._appeler_llm("question")
        self.assertEqual(len(post.call_args_list), 3)

    def test_un_modele_en_panne_est_saute_aux_questions_suivantes(self):
        with mock.patch.object(module_rag.requests, "post",
                               side_effect=[self.reponse(503), self.reponse(200, "B")]):
            self.rag._appeler_llm("question 1")
        with mock.patch.object(module_rag.requests, "post", return_value=self.reponse(200, "B")) as post:
            self.rag._appeler_llm("question 2")
        self.assertEqual(self.modeles_appeles(post), ["modele-B"])

    def test_cle_invalide_on_n_essaie_pas_les_autres(self):
        with mock.patch.object(module_rag.requests, "post", return_value=self.reponse(401)) as post:
            with self.assertRaises(module_rag.requests.HTTPError):
                self.rag._appeler_llm("question")
        self.assertEqual(len(post.call_args_list), 1)


if __name__ == "__main__":
    unittest.main()
