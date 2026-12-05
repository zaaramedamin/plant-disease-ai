import { useRef, useState } from "react";
import { MALADIES, AGENTS } from "./maladies.js";

const DATE = new Date().toLocaleDateString("fr-FR", { day: "numeric", month: "long", year: "numeric" });

export default function Planche({ apercu, analyse, resultat, modeles, modele, onModele, onPhoto, onAnalyser, onRecommencer }) {
  const entree = useRef(null);
  const [survol, setSurvol] = useState(false);
  const choix = modeles.find((m) => m.id === modele);

  function deposer(e) {
    e.preventDefault();
    setSurvol(false);
    onPhoto(e.dataTransfer.files[0]);
  }

  function choisir(e) {
    onPhoto(e.target.files[0]);
    e.target.value = ""; // sinon choisir à nouveau le même fichier ne déclenche rien
  }

  return (
    <section className="planche" aria-label="Photo de la feuille">
      <div className="herbier">
        <div
          className={`cadre ${survol ? "survol" : ""} ${apercu ? "rempli" : ""}`}
          onDragOver={(e) => { e.preventDefault(); setSurvol(true); }}
          onDragLeave={() => setSurvol(false)}
          onDrop={deposer}
        >
          {apercu ? (
            <img src={apercu} alt="Feuille de tomate à analyser" />
          ) : (
            <button type="button" className="depot" onClick={() => entree.current.click()}>
              <svg viewBox="0 0 48 48" width="40" height="40" aria-hidden="true">
                <path d="M24 6c10 4 15 13 12 22-3 8-11 12-12 13-1-1-9-5-12-13C9 19 14 10 24 6z" fill="none" stroke="currentColor" strokeWidth="2" />
                <path d="M24 14v26" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              </svg>
              <strong>Déposer une photo de feuille</strong>
              <span>ou cliquer pour la choisir (JPG, PNG, 10 Mo max.)</span>
            </button>
          )}
          {analyse && <div className="ligne-scan" aria-hidden="true" />}
        </div>

        <Etiquette resultat={resultat} modele={modeles.find((m) => m.id === (resultat?.modele ?? modele))?.nom} />
      </div>

      <input ref={entree} type="file" accept="image/*" hidden onChange={choisir} />

      <div className="commandes">
        <label htmlFor="modele">Modèle de reconnaissance</label>
        <select id="modele" value={modele} onChange={(e) => onModele(e.target.value)} disabled={analyse || !modeles.length}>
          {modeles.map((m) => <option key={m.id} value={m.id}>{m.nom}</option>)}
        </select>
        {choix?.detail && <p className="aide">{choix.detail}</p>}

        <div className="boutons">
          <button type="button" className="principal" onClick={onAnalyser} disabled={!apercu || analyse || !modele}>
            {analyse ? "Analyse en cours…" : "Analyser la feuille"}
          </button>
          {apercu && !analyse && (
            <button type="button" className="secondaire" onClick={onRecommencer}>Changer de photo</button>
          )}
        </div>
      </div>
    </section>
  );
}

// Étiquette d'herbier : se remplit avec le résultat de l'analyse
function Etiquette({ resultat, modele }) {
  const agent = resultat && AGENTS[resultat.classe];
  const vide = <span className="vide">en attente</span>;
  return (
    <dl className={`etiquette ${resultat ? "remplie" : ""}`}>
      <div><dt>Plante</dt><dd><em>Solanum lycopersicum</em> (tomate)</dd></div>
      <div>
        <dt>Diagnostic</dt>
        <dd>{resultat ? (resultat.faible ? "Incertain" : MALADIES[resultat.classe] ?? resultat.classe) : vide}</dd>
      </div>
      {agent && !resultat.faible && <div><dt>Agent</dt><dd>{agent.type}, <em>{agent.latin}</em></dd></div>}
      <div><dt>Confiance</dt><dd>{resultat ? `${Math.round(resultat.confiance * 100)} %` : vide}</dd></div>
      <div><dt>Modèle</dt><dd>{modele ?? "—"}</dd></div>
      <div><dt>Date</dt><dd>{DATE}</dd></div>
    </dl>
  );
}
