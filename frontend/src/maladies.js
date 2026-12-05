// Noms affichés des classes (clés = dossiers du dataset, dans l'ordre des modèles)
export const MALADIES = {
  Tomato___Bacterial_spot: "Bactériose (tache bactérienne)",
  Tomato___Early_blight: "Alternariose",
  Tomato___Late_blight: "Mildiou",
  Tomato___Leaf_Mold: "Cladosporiose (moisissure des feuilles)",
  Tomato___Septoria_leaf_spot: "Septoriose",
  "Tomato___Spider_mites Two-spotted_spider_mite": "Acariens (tétranyques)",
  Tomato___Target_Spot: "Corynesporiose (tache cible)",
  Tomato___Tomato_Yellow_Leaf_Curl_Virus: "Virus de l'enroulement jaune (TYLCV)",
  Tomato___Tomato_mosaic_virus: "Virus de la mosaïque",
  Tomato___healthy: "Feuille saine",
};

// Agent responsable, d'après la section « Cause » des fiches de documents/
export const AGENTS = {
  Tomato___Bacterial_spot: { type: "Bactérie", latin: "Xanthomonas spp." },
  Tomato___Early_blight: { type: "Champignon", latin: "Alternaria solani" },
  Tomato___Late_blight: { type: "Oomycète", latin: "Phytophthora infestans" },
  Tomato___Leaf_Mold: { type: "Champignon", latin: "Passalora fulva" },
  Tomato___Septoria_leaf_spot: { type: "Champignon", latin: "Septoria lycopersici" },
  "Tomato___Spider_mites Two-spotted_spider_mite": { type: "Acarien", latin: "Tetranychus urticae" },
  Tomato___Target_Spot: { type: "Champignon", latin: "Corynespora cassiicola" },
  Tomato___Tomato_Yellow_Leaf_Curl_Virus: { type: "Virus", latin: "Tomato yellow leaf curl virus" },
  Tomato___Tomato_mosaic_virus: { type: "Virus", latin: "Tomato mosaic virus" },
};

export const estSaine = (classe) => classe === "Tomato___healthy";
