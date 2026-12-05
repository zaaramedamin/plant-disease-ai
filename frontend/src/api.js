// Appels à l'API FastAPI. En développement, Vite redirige /api vers http://127.0.0.1:8000.
import { MALADIES } from "./maladies.js";

export const MODE_DEMO = import.meta.env.VITE_MODE_DEMO === "true";
export const TAILLE_MAX_PHOTO = 10 * 1024 * 1024; // même limite que l'API

async function appeler(adresse, options) {
  let reponse;
  try {
    reponse = await fetch(adresse, options);
  } catch {
    throw new Error("Impossible de joindre le serveur. Vérifiez qu'il est démarré.");
  }
  if (reponse.ok) return reponse.json();
  const corps = await reponse.json().catch(() => ({}));
  throw new Error(corps.detail || "Le serveur a renvoyé une erreur.");
}

export async function listerModeles() {
  if (MODE_DEMO) return MODELES_DEMO;
  return appeler("/api/modeles");
}

export async function predire(fichier, modele) {
  let brut;
  if (MODE_DEMO) {
    brut = await predireDemo(modele);
  } else {
    const form = new FormData();
    form.append("photo", fichier);
    form.append("modele", modele);
    brut = await appeler("/api/predire", { method: "POST", body: form });
  }
  return {
    classe: brut.prediction.classe,
    confiance: brut.prediction.confiance,
    top: brut.top3,
    faible: brut.confiance_faible,
    message: brut.message,
    explication: brut.explication?.reponse ?? null,
    sources: brut.explication?.sources ?? [],
  };
}

export async function poserQuestion(question, classe) {
  if (MODE_DEMO) return chatDemo(question);
  return appeler("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, classe }),
  });
}

// --- Mode démonstration (VITE_MODE_DEMO=true) : interface utilisable sans l'API ---

const attendre = (ms) => new Promise((r) => setTimeout(r, ms));
const SOURCE_DEMO = { titre: "Ephytia INRAE", url: "https://ephytia.inrae.fr" };

const MODELES_DEMO = [
  { id: "mobilenet", nom: "MobileNet", detail: "Transfer learning · démonstration" },
  { id: "cnn", nom: "CNN fait maison", detail: "Entraîné de zéro · démonstration" },
];

async function predireDemo(modele) {
  await attendre(1500);
  const classes = Object.keys(MALADIES);
  const melange = [...classes].sort(() => Math.random() - 0.5);
  const confiance = modele === "cnn" ? 0.5 + Math.random() * 0.45 : 0.75 + Math.random() * 0.24;
  const reste = 1 - confiance;
  const top3 = [confiance, reste * 0.65, reste * 0.25].map((c, i) => ({
    classe: melange[i], nom: MALADIES[melange[i]], confiance: c,
  }));
  const faible = confiance < 0.7;
  return {
    prediction: top3[0],
    top3,
    confiance_faible: faible,
    message: faible ? "Le résultat est incertain (démonstration)." : null,
    explication: faible ? null : { reponse: "Explication de démonstration.", sources: [SOURCE_DEMO] },
  };
}

async function chatDemo(question) {
  await attendre(1000);
  return { reponse: `Réponse de démonstration à : « ${question} ».`, sources: [SOURCE_DEMO] };
}
