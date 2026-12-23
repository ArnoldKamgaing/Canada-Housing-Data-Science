# =============================================================================================
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
# =============================================================================================
from pathlib import Path
from graphique_gains import tracer_gains
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

# Charger les loyers d'entraînement et de test
dossier = Path(__file__).parent / "ensembles"
entrainement = pd.read_json(dossier / "entrainement.jsonl", lines=True)
test = pd.read_json(dossier / "test.jsonl", lines=True)

# Choisir le montant de référence à partir de l'entraînement
loyer_median = entrainement["price"].median()

# Prédire ce même montant pour chaque annonce de test
loyers_reels = test["price"]
predictions_reference = np.full(len(test), loyer_median)

# Comparer les prédictions de référence aux loyers réellement affichés
mae_reference = mean_absolute_error(loyers_reels, predictions_reference)

print(f"Loyer médian de l'entraînement : {loyer_median:.2f} $")
print(f"Nombre d'annonces de test : {len(test)}")
print(f"MAE de référence sur le test : {mae_reference:.2f} $")

# 1. Rattacher chaque prédiction à la bonne annonce de test
resultats = test[["id_document", "rentfaster_id", "price"]].copy()

fichiers_predictions = {
    "prediction_rf": "predictions_rf.csv",
    "prediction_xgb": "predictions_xgb.csv",
    "prediction_mlp": "predictions_mlp.csv"
}

for colonne, nom_fichier in fichiers_predictions.items():
    predictions = pd.read_csv(
        dossier.parent / nom_fichier,
        usecols=["id_document", colonne],
        dtype={"id_document": str}
    )

    resultats = resultats.merge(
        predictions,
        on="id_document",
        how="left",
        validate="one_to_one"
    )

if resultats[list(fichiers_predictions)].isna().any().any():
    raise ValueError("Il manque une prédiction pour au moins une annonce de test.")


# 2. Calculer les erreurs absolues pour chaque annonce
loyers = resultats["price"]

erreur_reference = (loyers - loyer_median).abs()
erreur_rf = (loyers - resultats["prediction_rf"]).abs()
erreur_xgb = (loyers - resultats["prediction_xgb"]).abs()
erreur_mlp = (loyers - resultats["prediction_mlp"]).abs()

gains = pd.DataFrame({
    "Random Forest": erreur_reference - erreur_rf,
    "XGBoost": erreur_reference - erreur_xgb,
    "Réseau de neurones": erreur_reference - erreur_mlp,
    "Avantage du réseau sur XGBoost": erreur_xgb - erreur_mlp
})


# 3. Préparer le bootstrap par groupe RentFaster
groupes = gains.groupby(resultats["rentfaster_id"])
sommes_par_groupe = groupes.sum().to_numpy()
effectifs_par_groupe = groupes.size().to_numpy()

nombre_groupes = len(effectifs_par_groupe)
nombre_tirages = 5000
generateur = np.random.default_rng(42)

gains_bootstrap = np.empty((nombre_tirages, len(gains.columns)))

for numero in range(nombre_tirages):
    groupes_tires = generateur.integers(
        low=0,
        high=nombre_groupes,
        size=nombre_groupes
    )

    somme_gains = sommes_par_groupe[groupes_tires].sum(axis=0)
    nombre_annonces_tirees = effectifs_par_groupe[groupes_tires].sum()

    gains_bootstrap[numero] = somme_gains / nombre_annonces_tirees


# 4. Afficher le gain observé et les bornes de l'intervalle à 95 %
bornes_basses, bornes_hautes = np.percentile(
    gains_bootstrap, [2.5, 97.5], axis=0
)

print(f"\nBootstrap apparié : {nombre_tirages} tirages")
print(f"Groupes RentFaster dans le test : {nombre_groupes}")

for indice, nom in enumerate(gains.columns):
    gain_observe = gains[nom].mean()
    print(
        f"{nom} : gain = {gain_observe:.2f} $ | "
        f"IC à 95 % = [{bornes_basses[indice]:.2f} ; "
        f"{bornes_hautes[indice]:.2f}] $"
    )


# Récupérer le gain et l’intervalle calculés pour chaque modèle
lignes = []

for nom in ["Random Forest", "XGBoost", "Réseau de neurones"]:
    indice = gains.columns.get_loc(nom)
    gain = gains[nom].mean()
    borne_basse = bornes_basses[indice]
    borne_haute = bornes_hautes[indice]

    lignes.append((nom, gain, borne_basse, borne_haute))

# Classer les barres du gain le plus élevé au plus faible
lignes.sort(key=lambda ligne: ligne[1], reverse=True)

chemin_graphique = dossier.parent / "graphique_gains_modeles.png"
tracer_gains(lignes, chemin_graphique)

print(f"Graphique enregistré : {chemin_graphique}")
# Exporter les loyers réels et les trois prédictions pour le rapport
colonnes_predictions = ["prediction_rf", "prediction_xgb", "prediction_mlp"]

tableau_final = test[["id_document", "rentfaster_id", "price"]].merge(
    resultats[["id_document", *colonnes_predictions]],
    on="id_document",
    how="left",
    validate="one_to_one"
)

if tableau_final[["price", *colonnes_predictions]].isna().any().any():
    raise ValueError("Un loyer réel ou une prédiction manque dans le tableau final.")

tableau_final = tableau_final.rename(columns={"price": "loyer_reel"})

fichier_export = Path(__file__).parent / "predictions_test_completes.csv"
tableau_final.to_csv(fichier_export, index=False, encoding="utf-8-sig")

print(f"\nFichier créé : {fichier_export.name}")
print(f"Nombre d’annonces exportées : {len(tableau_final)}")
print(tableau_final.head(3).to_string(index=False))