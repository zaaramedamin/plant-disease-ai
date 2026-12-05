import { MALADIES, AGENTS, estSaine } from "./maladies.js";

const pct = (x) => `${Math.round(x * 100)} %`;

function Jauge({ valeur }) {
  const allumes = Math.round(valeur * 20);
  return (
    <div className="jauge" role="img" aria-label={`Confiance : ${pct(valeur)}`}>
      {Array.from({ length: 20 }, (_, i) => <span key={i} className={i < allumes ? "on" : ""} />)}
    </div>
  );
}

export default function Diagnostic({ resultat }) {
  const { classe, confiance, top, faible, message, explication, sources } = resultat;
  const ton = faible ? "doute" : estSaine(classe) ? "sain" : "malade";
  const nom = MALADIES[classe] ?? classe;

  const agent = AGENTS[classe];

  return (
    <section className={`feuillet diagnostic ${ton}`} aria-live="polite">
      <p className="verdict">
        <i aria-hidden="true" />
        {faible ? "Diagnostic incertain" : estSaine(classe) ? "Aucune maladie détectée" : "Maladie détectée"}
      </p>
      <h2>{faible ? `Peut-être : ${nom}` : nom}</h2>
      {agent && <p className="agent">{agent.type}, <em>{agent.latin}</em></p>}

      <div className="confiance">
        <Jauge valeur={confiance} />
        <span>Confiance du modèle : <strong>{pct(confiance)}</strong></span>
      </div>
      <p className="code-classe">Classe prédite : <code>{classe}</code></p>

      {faible && (
        <div className="message alerte">
          <strong>Confiance trop faible pour décider.</strong>
          <span>{message} Vous pouvez aussi essayer l'autre modèle.</span>
        </div>
      )}

      <div className="alternatives">
        <h3>Autres possibilités</h3>
        <ol>
          {top.slice(1).map((t) => (
            <li key={t.classe}>
              <span>{MALADIES[t.classe] ?? t.nom} <code className="code-petit">{t.classe}</code></span>
              <span className="piste"><i style={{ width: `${t.confiance * 100}%` }} /></span>
              <span className="valeur">{pct(t.confiance)}</span>
            </li>
          ))}
        </ol>
      </div>

      {!faible && message && <div className="message alerte"><span>{message}</span></div>}
      {explication && (
        <div className="explication">
          <h3>Ce qu'il faut savoir</h3>
          <Texte texte={explication} />
          <Sources sources={sources} />
        </div>
      )}
    </section>
  );
}

// Mise en forme minimale du texte du LLM (paragraphes, puces, **gras**, *italique*),
// construite en éléments React : aucun HTML du serveur n'est injecté.
export function Texte({ texte }) {
  const blocs = [];
  for (const ligne of texte.split("\n")) {
    const l = ligne.trim();
    if (!l) continue;
    const puce = l.match(/^[*\-•]\s+(.*)$/);
    const dernier = blocs[blocs.length - 1];
    if (puce && dernier?.type === "ul") dernier.lignes.push(puce[1]);
    else blocs.push({ type: puce ? "ul" : "p", lignes: [puce ? puce[1] : l] });
  }
  return (
    <div className="texte">
      {blocs.map((b, i) =>
        b.type === "ul"
          ? <ul key={i}>{b.lignes.map((l, j) => <li key={j}>{enLigne(l)}</li>)}</ul>
          : <p key={i}>{enLigne(b.lignes[0])}</p>)}
    </div>
  );
}

function enLigne(ligne) {
  return ligne.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).map((m, i) =>
    m.startsWith("**") && m.length > 4 ? <strong key={i}>{m.slice(2, -2)}</strong>
    : m.startsWith("*") && m.length > 2 ? <em key={i}>{m.slice(1, -1)}</em>
    : m);
}

export function Sources({ sources }) {
  if (!sources?.length) return null;
  return (
    <p className="sources">
      Sources :{" "}
      {sources.map((s, i) => (
        <span key={s.url}>
          <a href={s.url} target="_blank" rel="noreferrer">{s.titre}</a>
          {i < sources.length - 1 ? ", " : ""}
        </span>
      ))}
    </p>
  );
}
