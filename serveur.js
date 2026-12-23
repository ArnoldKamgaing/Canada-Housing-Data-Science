/*
============================================================
DEVOIR FAIT PAR :
KAMGAING KOUDJOU ARNOLD ULRICH 
============================================================
*/

// Importation des bibliothèques

const express = require("express");
const path = require("node:path");
const { randomUUID } = require("node:crypto");
const { MongoClient, ObjectId } = require("mongodb");

// Vérification de la chaîne de connexion MongoDB

if (!process.env.MONGODB_URI) {
    throw new Error(
        "La variable MONGODB_URI est absente du fichier de configuration."
    );
}

// Création du serveur Express

const app = express();

// Connexion à MongoDB Atlas

const client = new MongoClient(process.env.MONGODB_URI);

const logements = client
    .db("immobilier_canada")
    .collection("logements");

// Paramètres de la recherche vectorielle

const INDEX_VECTORIEL = "logements_vector_index";
const SCORE_MINIMUM = 0.60;
const DUREE_VERIFICATION = 15 * 60 * 1000;

// Conservation du modèle d'encodage en mémoire

let chargementEncodeur;

// Conservation temporaire des annonces avant leur création

const brouillons = new Map();

// Configuration du serveur Express

app.use(express.json({ limit: "32kb" }));

app.use(
    "/public",
    express.static(path.join(__dirname, "public"))
);

// Affichage de la page d'accueil

app.get("/", (req, res) => {
    res.sendFile(path.join(__dirname, "index.html"));
});

// ========================================================
// FONCTIONS DE VALIDATION ET DE GESTION DES ERREURS
// ========================================================

// Création d'une erreur HTTP personnalisée

function erreurHttp(statut, message) {

    const erreur = new Error(message);

    erreur.statut = statut;

    return erreur;
}

// Gestion des erreurs des routes asynchrones

function routeAsync(action) {

    return (req, res, next) => {

        Promise.resolve(action(req, res)).catch(next);
    };
}

// Vérification de l'identifiant MongoDB

function lireId(valeur) {

    if (!/^[0-9a-f]{24}$/i.test(valeur)) {

        throw erreurHttp(
            400,
            "Identifiant de fiche invalide."
        );
    }

    return new ObjectId(valeur);
}

// Validation des champs textuels

function lireTexte(valeur, libelle) {

    if (
        typeof valeur !== "string" ||
        valeur.trim() === ""
    ) {

        throw erreurHttp(
            400,
            `Le champ « ${libelle} » est obligatoire.`
        );
    }

    return valeur.trim();
}

// Validation des champs numériques

function lireNombre(valeur, libelle, minimum, entier = false) {

    if (
        (typeof valeur !== "string" &&
         typeof valeur !== "number") ||
        String(valeur).trim() === ""
    ) {

        throw erreurHttp(
            400,
            `Renseigne le champ « ${libelle} ».`
        );
    }

    const nombre = Number(
        String(valeur).trim().replace(",", ".")
    );

    if (
        !Number.isFinite(nombre) ||
        nombre < minimum ||
        (entier && !Number.isSafeInteger(nombre))
    ) {

        throw erreurHttp(
            400,
            `Valeur incorrecte pour « ${libelle} ».`
        );
    }

    return nombre;
}

// Validation des informations lors de la création

function lireAnnonce(corps) {

    return {

        type: lireTexte(
            corps.type,
            "Type de logement"
        ),

        city: lireTexte(
            corps.city,
            "Ville"
        ),

        province: lireTexte(
            corps.province,
            "Province ou territoire"
        ),

        price: lireNombre(
            corps.price,
            "Loyer",
            0.01
        ),

        beds: lireNombre(
            corps.beds,
            "Chambres",
            0,
            true
        ),

        baths: lireNombre(
            corps.baths,
            "Salles de bains",
            0
        )
    };
}

// ========================================================
// TRAITEMENT ET ENCODAGE DES DONNÉES
// ========================================================

// Conversion du nombre de chambres en valeur numérique

function nombreChambres(valeur) {

    if (typeof valeur === "number") {
        return valeur;
    }

    const texte = String(valeur ?? "").trim();

    // Un studio possède zéro chambre séparée

    if (/studio|bachelor/i.test(texte)) {
        return 0;
    }

    // Extraction du nombre dans les valeurs comme "2 Beds"

    const correspondance = texte.match(/^\d+/);

    if (correspondance) {
        return Number(correspondance[0]);
    }

    return null;
}

// Construction de la description du logement

function decrireLogement(annonce) {

    const chambres = nombreChambres(annonce.beds);

    let pieces;

    if (chambres === 0) {

        pieces = "studio";

    } else if (chambres === null) {

        pieces = annonce.beds;

    } else {

        pieces = `${chambres} chambres`;
    }

    const description = [

        annonce.type,

        pieces,

        annonce.city,

        annonce.province,

        annonce.baths == null
            ? null
            : `${annonce.baths} salle(s) de bains`,

        annonce.price == null
            ? null
            : `${annonce.price} dollars par mois`
    ];

    return description
        .filter(valeur => valeur != null && valeur !== "")
        .join(", ");
}

// Encodage d'un texte en vecteur de 384 dimensions

async function encoderTexte(texte) {

    // Chargement du modèle une seule fois

    if (!chargementEncodeur) {

        chargementEncodeur = import("@huggingface/transformers")

            .then(({ pipeline }) => {

                return pipeline(

                    "feature-extraction",

                    "Xenova/paraphrase-multilingual-MiniLM-L12-v2",

                    {
                        dtype: "q8"
                    }
                );
            })

            .catch(erreur => {

                chargementEncodeur = undefined;

                throw erreur;
            });
    }

    const encodeur = await chargementEncodeur;

    const resultat = await encodeur(texte, {

        pooling: "mean",

        normalize: true
    });

    const vecteur = Array.from(resultat.data);

    // Vérification du vecteur produit

    if (
        vecteur.length !== 384 ||
        !vecteur.every(Number.isFinite)
    ) {

        throw erreurHttp(
            500,
            "Le vecteur généré est invalide."
        );
    }

    return vecteur;
}

// ========================================================
// RECHERCHE VECTORIELLE MONGODB ATLAS
// ========================================================

async function rechercherParVecteur(vecteur, province = "") {

    const options = {

        index: INDEX_VECTORIEL,

        path: "embedding",

        queryVector: vecteur,

        numCandidates: 100,

        limit: 5
    };

    // Application du filtre provincial

    if (province) {

        options.filter = {

            province: {
                $eq: province
            }
        };
    }

    // Pipeline d'agrégation MongoDB

    return logements.aggregate([

        {
            $vectorSearch: options
        },

        {
            $project: {

                _id: 1,

                type: 1,

                city: 1,

                province: 1,

                price: 1,

                beds: 1,

                baths: 1,

                score: {
                    $meta: "vectorSearchScore"
                }
            }
        },

        {
            $match: {

                score: {
                    $gte: SCORE_MINIMUM
                }
            }
        }

    ]).toArray();
}

// ========================================================
// ROUTES DE TEST
// ========================================================

// Recherche d'un logement à partir de son identifiant RentFaster

app.get("/api/logement-test", routeAsync(async (req, res) => {

    const annonce = await logements.findOne({

        rentfaster_id: 571493
    });

    if (!annonce) {

        throw erreurHttp(
            404,
            "Annonce introuvable."
        );
    }

    res.json({

        reference: annonce.rentfaster_id,

        description: [

            annonce.type,

            annonce.beds,

            annonce.city,

            annonce.province,

            annonce.furnishing,

            annonce.smoking

        ].filter(Boolean).join(", ")
    });
}));

// Recherche classique utilisée dans les premiers essais

app.get("/api/logements", routeAsync(async (req, res) => {

    const annonces = await logements.find(

        {
            city: "Airdrie",

            price: {
                $lte: 1800
            },

            beds: "2 Beds"
        },

        {
            projection: {
                embedding: 0
            }
        }

    ).toArray();

    res.json({

        nombre: annonces.length,

        annonces: annonces
    });
}));

// Récupération des provinces disponibles dans MongoDB

app.get("/api/provinces", routeAsync(async (req, res) => {

    const valeurs = await logements.distinct("province");

    const provinces = valeurs

        .filter(valeur =>

            typeof valeur === "string" &&
            valeur.trim() !== ""
        )

        .sort((a, b) =>

            a.localeCompare(b, "fr-CA")
        );

    res.json(provinces);
}));

// ========================================================
// READ : RECHERCHE VECTORIELLE ET LECTURE DES ANNONCES
// ========================================================

app.get("/api/recherche", routeAsync(async (req, res) => {

    // Récupération du texte saisi par l'utilisateur

    const texte = lireTexte(
        req.query.texte,
        "Recherche"
    );

    // Récupération de la province sélectionnée

    const province = typeof req.query.province === "string"
        ? req.query.province.trim()
        : "";

    // Encodage de la saisie entière

    const vecteur = await encoderTexte(texte);

    // Recherche des annonces les plus similaires

    const annonces = await rechercherParVecteur(
        vecteur,
        province
    );

    // Envoi des résultats au navigateur

    res.json({

        nombre: annonces.length,

        annonces: annonces
    });
}));

// ========================================================
// CREATE : VÉRIFICATION AVANT LA CRÉATION
// ========================================================

app.post("/api/annonces/verifier", routeAsync(async (req, res) => {

    // Validation des informations reçues

    const annonce = lireAnnonce(req.body ?? {});

    // Construction de la description

    const description = decrireLogement(annonce);

    // Calcul du vecteur

    const embedding = await encoderTexte(description);

    // Recherche des annonces similaires

    const annonces = await rechercherParVecteur(

        embedding,

        annonce.province
    );

    // Création d'un identifiant temporaire

    const jeton = randomUUID();

    // Conservation temporaire de l'annonce

    brouillons.set(jeton, {

        document: {

            _id: new ObjectId(),

            ...annonce,

            description: description,

            embedding: embedding
        },

        expire: Date.now() + DUREE_VERIFICATION,

        creation: null
    });

    // Suppression automatique du brouillon après 15 minutes

    const minuterie = setTimeout(

        () => brouillons.delete(jeton),

        DUREE_VERIFICATION
    );

    minuterie.unref();

    // Envoi des annonces similaires au navigateur

    res.json({

        jeton: jeton,

        nombre: annonces.length,

        annonces: annonces
    });
}));

// ========================================================
// CREATE : ENREGISTREMENT DE LA NOUVELLE ANNONCE
// ========================================================

app.post("/api/annonces", routeAsync(async (req, res) => {

    const brouillon = brouillons.get(req.body?.jeton);

    // Vérification de la validité du brouillon

    if (
        !brouillon ||
        brouillon.expire <= Date.now()
    ) {

        throw erreurHttp(

            409,

            "Relance la vérification avant de créer l’annonce."
        );
    }

    // Éviter une double insertion en cas de double clic

    if (!brouillon.creation) {

        const { _id, ...champs } = brouillon.document;

        brouillon.creation = logements.updateOne(

            {
                _id: _id
            },

            {
                $setOnInsert: champs
            },

            {
                upsert: true
            }

        ).catch(erreur => {

            brouillon.creation = null;

            throw erreur;
        });
    }

    await brouillon.creation;

    res.status(201).json({

        message: "Annonce enregistrée dans MongoDB.",

        id: brouillon.document._id,

        dimensions: brouillon.document.embedding.length
    });
}));

// ========================================================
// UPDATE : MODIFICATION DES CINQ CHAMPS
// ========================================================

// Définition des cinq champs modifiables et de leurs validations

const validations = {

    price: valeur => lireNombre(
        valeur,
        "Loyer",
        0.01
    ),

    type: valeur => lireTexte(
        valeur,
        "Type de logement"
    ),

    city: valeur => lireTexte(
        valeur,
        "Ville"
    ),

    beds: valeur => lireNombre(
        valeur,
        "Chambres",
        0,
        true
    ),

    baths: valeur => lireNombre(
        valeur,
        "Salles de bains",
        0
    )
};

// Fonction permettant de modifier une annonce

async function modifierAnnonce(id, corps, chambresSeules = false) {

    // Récupération de l'identifiant MongoDB

    const _id = lireId(id);

    // Récupération des modifications envoyées par le navigateur

    let modifications;

    if (chambresSeules) {

        modifications = {
            beds: corps.chambres
        };

    } else {

        modifications = corps.changements;
    }

    // Vérification des modifications reçues

    if (
        !modifications ||
        typeof modifications !== "object" ||
        Array.isArray(modifications)
    ) {

        throw erreurHttp(
            400,
            "Modifications invalides."
        );
    }

    // Recherche de l'annonce dans MongoDB

    const annonce = await logements.findOne({

        _id: _id
    });

    if (!annonce) {

        throw erreurHttp(
            404,
            "Cette annonce est introuvable."
        );
    }

    // Liste des champs utilisés pour construire le vecteur

    const champsEncodes = [

        "price",

        "type",

        "city",

        "beds",

        "baths",

        "province"
    ];

    // Vérification des modifications concurrentes

    if (chambresSeules) {

        if (
            nombreChambres(annonce.beds) !==
            corps.anciennesChambres
        ) {

            throw erreurHttp(
                409,
                "La fiche a changé. Relance la recherche."
            );
        }

    } else {

        if (
            !corps.avant ||
            typeof corps.avant !== "object" ||
            Array.isArray(corps.avant)
        ) {

            throw erreurHttp(
                400,
                "Les anciennes valeurs sont absentes."
            );
        }

        for (const champ of champsEncodes) {

            if (corps.avant[champ] !== annonce[champ]) {

                throw erreurHttp(
                    409,
                    "La fiche a changé. Relance la recherche."
                );
            }
        }
    }

    // Objet qui contiendra uniquement les champs modifiés

    const changements = {};

    // Parcours de toutes les modifications

    for (const [champ, valeur] of Object.entries(modifications)) {

        // Vérifier que le champ est autorisé

        if (!Object.hasOwn(validations, champ)) {

            throw erreurHttp(
                400,
                "Ce champ ne peut pas être modifié."
            );
        }

        // Validation de la nouvelle valeur

        const nouvelleValeur = validations[champ](valeur);

        let ancienneValeur;

        if (champ === "beds") {

            ancienneValeur = nombreChambres(annonce.beds);

        } else {

            ancienneValeur = annonce[champ];
        }

        // Conserver les valeurs réellement modifiées

        if (nouvelleValeur !== ancienneValeur) {

            changements[champ] = nouvelleValeur;
        }
    }

    // Vérifier qu'au moins un champ a été modifié

    if (Object.keys(changements).length === 0) {

        throw erreurHttp(
            400,
            "Modifie au moins un champ."
        );
    }

    // Fusion des anciennes et des nouvelles valeurs

    const annonceModifiee = {

        ...annonce,

        ...changements
    };

    // Reconstruction de la description du logement

    const description = decrireLogement(
        annonceModifiee
    );

    // Recalcul du vecteur de 384 dimensions

    const embedding = await encoderTexte(
        description
    );

    // Préparation du filtre de modification

    const filtre = {

        _id: _id
    };

    // Vérifier que la fiche n'a pas été modifiée
    // pendant le recalcul du vecteur

    for (const champ of champsEncodes) {

        filtre[champ] = annonce[champ] ?? null;
    }

    // Modification des champs, de la description et du vecteur
    // dans une seule opération MongoDB

    const resultat = await logements.updateOne(

        filtre,

        {
            $set: {

                ...changements,

                description: description,

                embedding: embedding
            }
        }
    );

    // Vérification du résultat de la mise à jour

    if (resultat.matchedCount !== 1) {

        throw erreurHttp(

            409,

            "La fiche a changé. Relance la recherche."
        );
    }

    // Retour des nouvelles informations au navigateur

    return {

        message: "Annonce mise à jour avec succès.",

        changements: changements,

        dimensions: embedding.length
    };
}

// Route de modification des cinq champs

app.patch("/api/annonces/:id", routeAsync(async (req, res) => {

    const resultat = await modifierAnnonce(

        req.params.id,

        req.body ?? {}
    );

    res.json(resultat);
}));

// Compatibilité avec l'ancienne route des chambres

app.patch("/api/annonces/:id/chambres", routeAsync(async (req, res) => {

    const resultat = await modifierAnnonce(

        req.params.id,

        req.body ?? {},

        true
    );

    res.json({

        ...resultat,

        beds: resultat.changements.beds
    });
}));

// ========================================================
// DELETE : SUPPRESSION D'UNE ANNONCE
// ========================================================

app.delete("/api/annonces/:id", routeAsync(async (req, res) => {

    // Récupération de l'identifiant MongoDB

    const _id = lireId(req.params.id);

    // Vérification de la confirmation de l'utilisateur

    if (req.body?.confirmer !== true) {

        throw erreurHttp(
            400,
            "La suppression doit être confirmée."
        );
    }

    // Suppression du document sélectionné

    const resultat = await logements.deleteOne({

        _id: _id
    });

    // Vérification du nombre de documents supprimés

    if (resultat.deletedCount !== 1) {

        throw erreurHttp(

            404,

            "Cette annonce est déjà absente de la collection."
        );
    }

    // Vérification de l'absence de la fiche dans MongoDB

    const ficheRestante = await logements.findOne(

        {
            _id: _id
        },

        {
            projection: {
                _id: 1
            }
        }
    );

    if (ficheRestante) {

        throw erreurHttp(

            500,

            "La disparition de la fiche n’a pas pu être confirmée."
        );
    }

    // Confirmation envoyée au navigateur

    res.json({

        message: "Annonce supprimée. Son absence a été vérifiée dans MongoDB."
    });
}));

// ========================================================
// GESTION GÉNÉRALE DES ERREURS
// ========================================================

app.use((erreur, req, res, next) => {

    const statut = erreur.statut ?? erreur.status ?? 500;

    console.error(

        req.method,

        req.path,

        erreur.message
    );

    res.status(statut).json({

        message: statut < 500

            ? erreur.message

            : "Le serveur n’a pas pu terminer l’opération. Consulte le terminal."
    });
});

// ========================================================
// DÉMARRAGE DU SERVEUR
// ========================================================

async function demarrer() {

    // Connexion à MongoDB Atlas

    await client.connect();

    // Vérification de la connexion

    await client.db("admin").command({

        ping: 1
    });

    console.log("Connexion à MongoDB Atlas réussie.");

    // Démarrage du serveur Express

    app.listen(3000, () => {

        console.log(
            "Site accessible sur http://localhost:3000"
        );
    });
}

// Lancement du serveur et gestion des erreurs de connexion

demarrer().catch(async erreur => {

    console.error(

        "Connexion à MongoDB impossible :",

        erreur.message
    );

    await client.close();

    process.exitCode = 1;
});