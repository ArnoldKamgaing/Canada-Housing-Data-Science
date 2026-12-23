# =============================================================================================
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
# =============================================================================================
from pathlib import Path
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Lire les fichiers produits par diviser_donnees.py
dossier = Path(__file__).parent / "ensembles"
entrainement = pd.read_json(dossier / "entrainement.jsonl", lines=True)
validation = pd.read_json(dossier / "validation.jsonl", lines=True)

# Choisir les informations disponibles pour prédire le loyer
caracteristiques = ["type", "city", "province", "beds", "baths"]

X_entrainement = entrainement[caracteristiques]
y_entrainement = entrainement["price"]

X_validation = validation[caracteristiques]
y_validation = validation["price"]

# Vérifier les dimensions et lire un exemple
print("Dimensions de X_entrainement :", X_entrainement.shape)
print("Dimensions de X_validation :", X_validation.shape)
print("Premier logement d’entraînement :", X_entrainement.iloc[0].to_dict())
print("Loyer réel de ce logement :", y_entrainement.iloc[0], "$")
colonnes_texte = ["type", "city", "province"]
colonnes_numeriques = ["beds", "baths"]

# Donner une catégorie aux textes manquants, puis encoder les catégories
traitement_texte = Pipeline([
    ("remplir", SimpleImputer(strategy="constant", fill_value="Inconnu")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Calculer une médiane distincte pour les chambres et les salles de bains
traitement_numerique = SimpleImputer(strategy="median")

# Appliquer le traitement approprié à chaque groupe de colonnes
preparation = ColumnTransformer([
    ("texte", traitement_texte, colonnes_texte),
    ("nombres", traitement_numerique, colonnes_numeriques)
])

X_entrainement_prepare = preparation.fit_transform(X_entrainement)
X_validation_prepare = preparation.transform(X_validation)

print("Entraînement après préparation :", X_entrainement_prepare.shape)
print("Validation après préparation :", X_validation_prepare.shape)
meilleure_mae = float("inf")
meilleure_profondeur = None
meilleur_modele_rf = None

for profondeur in [10, 20]:
    modele = RandomForestRegressor(
        n_estimators=100,
        max_depth=profondeur,
        random_state=42,
        n_jobs=-1
    )

    # Apprendre à prédire le loyer à partir des annonces d'entraînement
    modele.fit(X_entrainement_prepare, y_entrainement)

    # Prédire le loyer des annonces de validation et mesurer l'erreur
    predictions = modele.predict(X_validation_prepare)
    mae = mean_absolute_error(y_validation, predictions)

    print(f"Profondeur {profondeur} — MAE de validation : {mae:.2f} $")

    if mae < meilleure_mae:
        meilleure_mae = mae
        meilleure_profondeur = profondeur
        meilleur_modele_rf = modele

print(f"Profondeur retenue : {meilleure_profondeur}")
print(f"Meilleure MAE de validation : {meilleure_mae:.2f} $")
# Charger les annonces de test et appliquer la préparation déjà apprise
test = pd.read_json(dossier / "test.jsonl", lines=True)
X_test_prepare = preparation.transform(test[caracteristiques])
y_test = test["price"]

# Prédire avec la forêt retenue sur la validation
predictions_rf = meilleur_modele_rf.predict(X_test_prepare)

# Calculer les deux mesures demandées dans le tableau
mae_test = mean_absolute_error(y_test, predictions_rf)
rmse_test = ((y_test - predictions_rf) ** 2).mean() ** 0.5

# Reprendre la même référence en gardant toute sa précision
loyer_median = y_entrainement.median()
mae_reference = (y_test - loyer_median).abs().mean()
gain_rf = mae_reference - mae_test

print("\nRandom Forest — résultats sur le test")
print(f"Nombre d'annonces : {len(test)}")
print(f"MAE  : {mae_test:.2f} $")
print(f"RMSE : {rmse_test:.2f} $")
print(f"Gain sur la référence : {gain_rf:.2f} $")

# Conserver les résultats individuels pour la comparaison finale du TP
resultats_rf = test[["id_document", "rentfaster_id", "price"]].copy()
resultats_rf["prediction_rf"] = predictions_rf
resultats_rf.to_csv(dossier.parent / "predictions_rf.csv", index=False)