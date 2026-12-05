import { useEffect, useState } from "react";
import { listerModeles, predire, MODE_DEMO, TAILLE_MAX_PHOTO } from "./api.js";
import Planche from "./Planche.jsx";
import Diagnostic from "./Diagnostic.jsx";
import Chat from "./Chat.jsx";
import { MALADIES, AGENTS } from "./maladies.js";

export default function App() {
  const [fichier, setFichier] = useState(null);
  const [apercu, setApercu] = useState(null);
  const [modeles, setModeles] = useState([]);
  const [modele, setModele] = useState("");
  const [numeroAnalyse, setNumeroAnalyse] = useState(0); // nouvelle analyse = nouveau chat
  const [etat, setEtat] = useState("attente"); // attente | analyse | resultat | erreur
  const [resultat, setResultat] = useState(null);
  const [erreur, setErreur] = useState("");

  useEffect(() => () => apercu && URL.revokeObjectURL(apercu), [apercu]);
  useEffect(() => { chargerModeles(); }, []);

  function afficherErreur(message) {
    setErreur(message);
    setEtat("erreur");
  }

  function chargerModeles() {
    listerModeles()
      .then((liste) => { setModeles(liste); setModele((m) => m || liste[0].id); })
      .catch((e) => afficherErreur(e.message));
  }

  function choisirPhoto(f) {
    if (!f) return;
    if (!f.type.startsWith("image/")) return afficherErreur("Ce fichier n'est pas une image. Choisissez une photo au format JPG ou PNG.");
    if (f.size > TAILLE_MAX_PHOTO) return afficherErreur("Photo trop lourde (maximum 10 Mo).");
    if (!modeles.length) chargerModeles(); // l'API n'était peut-être pas encore démarrée
    setFichier(f);
    setApercu(URL.createObjectURL(f));
    setResultat(null);
    setErreur("");
    setEtat("attente");
  }

  async function analyser() {
    setEtat("analyse");
    setErreur("");
    try {
      setResultat({ ...(await predire(fichier, modele)), modele });
      setNumeroAnalyse((n) => n + 1);
      setEtat("resultat");
    } catch (e) {
      afficherErreur(e.message);
    }
  }

  function recommencer() {
    setFichier(null);
    setApercu(null);
    setResultat(null);
    setEtat("attente");
  }

  return (
    <>
      {MODE_DEMO && <p className="bandeau-demo">Mode démonstration : les résultats sont simulés.</p>}
      <header className="entete">
        <div className="entete-contenu">
          <svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
            <path d="M16 3c7 3 11 9 9 16-2 6-8 9-9 10-1-1-7-4-9-10C5 12 9 6 16 3z" fill="#CFE3C8" />
            <path d="M16 8v19M16 15l-5-3M16 20l5-4" stroke="#1F4630" strokeWidth="1.6" fill="none" strokeLinecap="round" />
          </svg>
          <span className="marque">Docteur Tomate</span>
          <span className="sous-titre">Diagnostic des maladies de la tomate</span>
        </div>
      </header>

      <main className="page">
        <div className="intro">
          <h1>Une photo de feuille, un diagnostic, des conseils.</h1>
          <p>Le modèle reconnaît la maladie. Les explications viennent de fiches techniques agricoles, avec leurs sources.</p>
        </div>

        <div className="colonnes">
          <Planche
            apercu={apercu}
            analyse={etat === "analyse"}
            resultat={etat === "resultat" ? resultat : null}
            modeles={modeles}
            modele={modele}
            onModele={setModele}
            onPhoto={choisirPhoto}
            onAnalyser={analyser}
            onRecommencer={recommencer}
          />

          <div className="droite">
            {etat === "erreur" && (
              <div className="message erreur" role="alert">
                <strong>L'analyse n'a pas abouti.</strong>
                <span>{erreur}</span>
              </div>
            )}
            {(etat === "attente" || etat === "erreur") && <Accueil />}
            {etat === "analyse" && (
              <div className="feuillet statut" role="status">
                <p className="statut-titre">Analyse de la feuille en cours…</p>
                <p className="aide">Le modèle examine la photo, puis l'assistant prépare l'explication. Cela peut prendre quelques secondes.</p>
              </div>
            )}
            {etat === "resultat" && resultat && (
              <>
                <Diagnostic resultat={resultat} />
                <Chat key={numeroAnalyse} classe={resultat.classe} />
              </>
            )}
          </div>
        </div>
      </main>

      <footer className="pied">
        <p>
          Les modèles sont entraînés sur des photos de laboratoire (PlantVillage) : sur une photo prise au champ, le
          résultat peut être moins fiable. En cas de doute, demandez l'avis d'un technicien agricole.
        </p>
      </footer>
    </>
  );
}

function Accueil() {
  return (
    <>
      <section className="feuillet">
        <h2>Pour une photo exploitable</h2>
        <ul className="conseils">
          <li>Une seule feuille, bien au centre de l'image.</li>
          <li>Lumière du jour, sans ombre forte ni flash.</li>
          <li>Photo nette, prise de près, face au dessus de la feuille.</li>
          <li>Une feuille qui montre les taches ou la déformation.</li>
        </ul>
      </section>

      <section className="feuillet">
        <h2>Ce que l'outil reconnaît</h2>
        <p className="aide">Neuf problèmes courants de la tomate, et la feuille saine.</p>
        <ul className="catalogue">
          {Object.entries(MALADIES).map(([classe, nom]) => (
            <li key={classe}>
              <span>{nom}</span>
              {AGENTS[classe] && <em>{AGENTS[classe].latin}</em>}
            </li>
          ))}
        </ul>
      </section>
    </>
  );
}
