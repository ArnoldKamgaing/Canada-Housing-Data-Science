# =============================================================================================
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
# =============================================================================================
from pathlib import Path
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor


# 1. Charger les annonces d'entraînement et de validation
dossier = Path(__file__).parent / "ensembles"

entrainement = pd.read_json(dossier / "entrainement.jsonl", lines=True)
validation = pd.read_json(dossier / "validation.jsonl", lines=True)


# 2. Séparer les caractéristiques du logement et le loyer à prédire
colonnes_texte = ["type", "city", "province"]
colonnes_numeriques = ["beds", "baths"]
caracteristiques = colonnes_texte + colonnes_numeriques

X_entrainement = entrainement[caracteristiques]
y_entrainement = entrainement["price"]

X_validation = validation[caracteristiques]
y_validation = validation["price"]


# 3. Appliquer la même préparation que pour Random Forest
traitement_texte = Pipeline([
    ("remplir", SimpleImputer(strategy="constant", fill_value="Inconnu")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

traitement_numerique = SimpleImputer(strategy="median")

preparation = ColumnTransformer([
    ("texte", traitement_texte, colonnes_texte),
    ("nombres", traitement_numerique, colonnes_numeriques)
])

# Les catégories et les médianes sont apprises sur l'entraînement.
X_entrainement_prepare = preparation.fit_transform(X_entrainement)
X_validation_prepare = preparation.transform(X_validation)

print("Entraînement après préparation :", X_entrainement_prepare.shape)
print("Validation après préparation :", X_validation_prepare.shape)


# 4. Entraîner XGBoost et comparer deux profondeurs sur la validation
meilleure_mae = float("inf")
meilleure_profondeur = None
meilleur_modele_xgb = None

for profondeur in [3, 6]:
    modele = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=200,
        learning_rate=0.1,
        max_depth=profondeur,
        random_state=42,
        n_jobs=-1
    )

    modele.fit(X_entrainement_prepare, y_entrainement)

    predictions = modele.predict(X_validation_prepare)
    mae = mean_absolute_error(y_validation, predictions)

    print(f"Profondeur {profondeur} — MAE de validation : {mae:.2f} $")

    if mae < meilleure_mae:
        meilleure_mae = mae
        meilleure_profondeur = profondeur
        meilleur_modele_xgb = modele

print(f"Profondeur retenue pour XGBoost : {meilleure_profondeur}")
print(f"Meilleure MAE de validation : {meilleure_mae:.2f} $")
# Préparer les annonces de test avec les règles apprises sur l'entraînement
test = pd.read_json(dossier / "test.jsonl", lines=True)
X_test_prepare = preparation.transform(test[caracteristiques])
y_test = test["price"]

# Prédire les loyers avec le modèle XGBoost retenu
predictions_xgb = meilleur_modele_xgb.predict(X_test_prepare)

# Calculer les erreurs et le gain sur la référence
erreurs = y_test - predictions_xgb
mae_test = mean_absolute_error(y_test, predictions_xgb)
rmse_test = (erreurs ** 2).mean() ** 0.5

loyer_median = y_entrainement.median()
mae_reference = (y_test - loyer_median).abs().mean()
gain_xgb = mae_reference - mae_test

print("\nXGBoost — résultats sur le test")
print(f"Nombre d'annonces : {len(test)}")
print(f"MAE  : {mae_test:.2f} $")
print(f"RMSE : {rmse_test:.2f} $")
print(f"Gain sur la référence : {gain_xgb:.2f} $")

# Conserver une prédiction par annonce pour la comparaison appariée
resultats_xgb = test[["id_document", "rentfaster_id", "price"]].copy()
resultats_xgb["prediction_xgb"] = predictions_xgb
resultats_xgb.to_csv(dossier.parent / "predictions_xgb.csv", index=False)