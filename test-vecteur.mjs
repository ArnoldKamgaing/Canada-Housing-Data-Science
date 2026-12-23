/*
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
*/
import { pipeline } from "@huggingface/transformers";
import { MongoClient } from "mongodb";

const reponse = await fetch("http://localhost:3000/api/logement-test");

if (!reponse.ok) {
    throw new Error("Impossible de récupérer l’annonce de test.");
}

const annonce = await reponse.json();
console.log("Description reçue :", annonce.description);

console.log("Chargement du modèle...");
const encodeur = await pipeline(
    "feature-extraction",
    "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
    { dtype: "q8" }
);

const vecteur = await encodeur(annonce.description, {
    pooling: "mean",
    normalize: true
});

console.log("Référence :", annonce.reference);
console.log("Nombre de valeurs :", vecteur.data.length);
console.log("Cinq premières valeurs :", Array.from(vecteur.data.slice(0, 5)));
const recherche = "Je cherche un sous-sol de deux chambres à Airdrie";

const vecteurRecherche = await encodeur(recherche, {
    pooling: "mean",
    normalize: true
});

console.log("Recherche :", recherche);
console.log("Nombre de valeurs pour la recherche :", vecteurRecherche.data.length);
let similarite = 0;

for (let i = 0; i < vecteur.data.length; i++) {
    similarite += vecteur.data[i] * vecteurRecherche.data[i];
}

console.log("Similarité cosinus :", similarite.toFixed(4));
const scoreAtlas = (1 + similarite) / 2;
console.log("Score Atlas attendu :", scoreAtlas.toFixed(4));
const client = new MongoClient(process.env.MONGODB_URI);

try {
    const logements = client.db("immobilier_canada").collection("logements");
    const annoncesAEncoder = logements.find({
         embedding: { $exists: false }
    });

    let nombreEncode = 0;

    for await (const logement of annoncesAEncoder) {
         const description = [
            logement.type,
            logement.beds,
            logement.city,
            logement.province,
            logement.furnishing,
            logement.smoking
        ].filter(Boolean).join(", ");

        const vecteurLogement = await encodeur(description, {
            pooling: "mean",
            normalize: true
        });

        const miseAJour = await logements.updateOne(
            { _id: logement._id, embedding: { $exists: false } },
            { $set: { embedding: Array.from(vecteurLogement.data) } }
        );

        nombreEncode += miseAJour.modifiedCount;
        if (miseAJour.modifiedCount === 1 && nombreEncode % 100 === 0) {
           console.log(`${nombreEncode} nouvelles annonces encodées`);
        }
    }

    console.log("Nouvelles annonces encodées :", nombreEncode);
    const resultats = await logements.aggregate([
        {
            $vectorSearch: {
                index: "logements_vector_index",
                path: "embedding",
                queryVector: Array.from(vecteurRecherche.data),
                numCandidates: 100,
                limit: 5
            }
        },

        {
            $project: {
                 _id: 0,
                rentfaster_id: 1,
                type: 1,
                city: 1,
                beds: 1,
                price: 1,
                score: { $meta: "vectorSearchScore" }
            }
        }
    ]).toArray();

    console.table(resultats);
} finally {
    await client.close();
}