/*
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
*/
const { MongoClient } = require("mongodb");
const { createWriteStream } = require("node:fs");
const { rename, rm } = require("node:fs/promises");
const { pipeline } = require("node:stream/promises");
const path = require("node:path");

function convertirChambres(valeur) {
    if (typeof valeur === "number") {
        return Number.isInteger(valeur) && valeur >= 0 ? valeur : null;
    }

    const texte = String(valeur ?? "").trim();

    if (texte.toLowerCase() === "studio") return 0;

    // Accepte les formats observés : "1 Bed", "2 Beds", etc.
    const resultat = texte.match(/^(\d+)\s+Beds?$/i);
    return resultat ? Number(resultat[1]) : null;
}

async function preparerDonnees() {
    if (!process.env.MONGODB_URI) {
        throw new Error("MONGODB_URI est absente du fichier .env.");
    }

    const client = new MongoClient(process.env.MONGODB_URI);
    const destination = path.join(__dirname, "logements-regression.jsonl");
    const temporaire = `${destination}.${process.pid}.tmp`;

    let nombreAnnonces = 0;
    let chambresManquantes = 0;
    let bainsManquants = 0;

    try {
        await client.connect();

        const logements = client.db("immobilier_canada").collection("logements");

        const curseur = logements.find(
            { price: { $gt: 0 } },
            {
                projection: {
                    _id: 1,
                    rentfaster_id: 1,
                    type: 1,
                    city: 1,
                    province: 1,
                    beds: 1,
                    baths: 1,
                    price: 1
                }
            }
        );

        async function* preparerLignes() {
            for await (const annonce of curseur) {
                const beds = convertirChambres(annonce.beds);

                // Conserve les nombres, y compris 0, 1.5 et 2.5.
                // Les valeurs absentes et le texte "none" deviennent null.
                const baths = Number.isFinite(annonce.baths)
                    ? annonce.baths
                    : null;

                if (beds === null) chambresManquantes++;
                if (baths === null) bainsManquants++;

                const ligne = {
                    id_document: String(annonce._id),
                    rentfaster_id: annonce.rentfaster_id ?? null,
                    type: annonce.type ?? null,
                    city: annonce.city ?? null,
                    province: annonce.province ?? null,
                    beds,
                    baths,
                    price: annonce.price
                };

                nombreAnnonces++;
                yield JSON.stringify(ligne) + "\n";
            }
        }

        await pipeline(preparerLignes(), createWriteStream(temporaire));
        await rename(temporaire, destination);

        console.log(`Annonces exportées : ${nombreAnnonces}`);
        console.log(`Nombre de chambres inconnu : ${chambresManquantes}`);
        console.log(`Nombre de salles de bains inconnu : ${bainsManquants}`);
        console.log(`Fichier créé : ${destination}`);
    } finally {
        await client.close();
        await rm(temporaire, { force: true });
    }
}

preparerDonnees().catch(erreur => {
    console.error("Préparation impossible :", erreur.message);
    process.exitCode = 1;
});