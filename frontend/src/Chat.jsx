import { useEffect, useRef, useState } from "react";
import { poserQuestion } from "./api.js";
import { Sources, Texte } from "./Diagnostic.jsx";
import { estSaine } from "./maladies.js";

const SUGGESTIONS = ["Comment traiter cette maladie ?", "Comment l'éviter la prochaine fois ?", "Est-elle dangereuse pour les autres plants ?"];
const SUGGESTIONS_SAINE = ["Comment garder mes plants sains ?", "Comment arroser sans favoriser les maladies ?", "Quels signes doivent m'alerter ?"];

// App.jsx recrée ce composant à chaque analyse (prop key) : une réponse tardive ne s'affiche pas dans le nouveau chat.
export default function Chat({ classe }) {
  const [messages, setMessages] = useState([]);
  const [texte, setTexte] = useState("");
  const [attente, setAttente] = useState(false);
  const fin = useRef(null);
  const saine = estSaine(classe);

  useEffect(() => {
    if (messages.length) fin.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, attente]);

  async function envoyer(question) {
    const q = question.trim();
    if (!q || attente) return;
    setMessages((m) => [...m, { role: "moi", texte: q }]);
    setTexte("");
    setAttente(true);
    try {
      const r = await poserQuestion(q, classe);
      setMessages((m) => [...m, { role: "bot", texte: r.reponse, sources: r.sources }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "bot", erreur: true, texte: e.message }]);
    }
    setAttente(false);
  }

  return (
    <section className="feuillet chat">
      <h2>Poser une question à l'assistant</h2>
      <p className="aide">Les réponses viennent de fiches techniques agricoles et citent leurs sources.</p>

      {messages.length === 0 && (
        <div className="suggestions">
          {(saine ? SUGGESTIONS_SAINE : SUGGESTIONS).map((s) => (
            <button key={s} type="button" onClick={() => envoyer(s)}>{s}</button>
          ))}
        </div>
      )}

      <div className="fil" aria-live="polite">
        {messages.map((m, i) => (
          <div key={i} className={`bulle ${m.role} ${m.erreur ? "erreur" : ""}`}>
            {m.role === "bot" ? <Texte texte={m.texte} /> : <p>{m.texte}</p>}
            <Sources sources={m.sources} />
          </div>
        ))}
        {attente && <div className="bulle bot"><p className="points" aria-label="Réponse en cours"><i /><i /><i /></p></div>}
        <div ref={fin} />
      </div>

      <form onSubmit={(e) => { e.preventDefault(); envoyer(texte); }}>
        <label htmlFor="question" className="cache">Votre question</label>
        <input
          id="question"
          value={texte}
          onChange={(e) => setTexte(e.target.value)}
          placeholder={saine ? "Votre question sur vos plants" : "Votre question sur cette maladie"}
          autoComplete="off"
        />
        <button type="submit" className="principal" disabled={!texte.trim() || attente}>Envoyer</button>
      </form>
    </section>
  );
}
