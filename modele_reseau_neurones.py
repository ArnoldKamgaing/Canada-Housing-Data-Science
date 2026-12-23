# SDD1003 — KAMGAING KOUDJOU ARNOLD ULRICH 

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error as mae
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

racine = Path(__file__).resolve().parent
dossier = racine / "ensembles"
public = racine / "public"
public.mkdir(exist_ok=True)

def charger(nom):
    return pd.read_json(dossier / f"{nom}.jsonl", lines=True)

train = charger("entrainement")
val = charger("validation")
texte = ["type", "city", "province"]
nombres = ["beds", "baths"]
champs = texte + nombres

# Apprendre les transformations uniquement sur l'entraînement.
preparation = ColumnTransformer([
    ("texte", make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Inconnu"),
        OneHotEncoder(handle_unknown="ignore")
    ), texte),
    ("nombres", make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler()
    ), nombres)
])

X_train = preparation.fit_transform(train[champs])
X_val = preparation.transform(val[champs])
print("Entraînement après préparation :", X_train.shape)
print("Validation après préparation :", X_val.shape)

echelle = StandardScaler()
y_standard = echelle.fit_transform(train[["price"]]).ravel()

def dollars(modele, X):
    valeurs = modele.predict(X).reshape(-1, 1)
    return echelle.inverse_transform(valeurs).ravel()

class MLPSuivi(MLPRegressor):
    # Cette méthode interne est appelée à la fin de chaque époque sous Adam.
    def _update_no_improvement_count(self, *args, **kwargs):
        super()._update_no_improvement_count(*args, **kwargs)
        self.historique.append({
            "epoque": self.n_iter_,
            "entrainement": mae(train["price"], dollars(self, X_train)),
            "validation": mae(val["price"], dollars(self, X_val))
        })

meilleure_mae = float("inf")
for architecture in [(32, 16), (64, 32)]:
    reseau = MLPSuivi(
        hidden_layer_sizes=architecture, activation="relu",
        solver="adam", learning_rate_init=0.001,
        max_iter=300, random_state=42
    )
    reseau.historique = []
    reseau.fit(X_train, y_standard)
    if len(reseau.historique) != reseau.n_iter_:
        raise RuntimeError("Suivi incompatible avec cette version de scikit-learn.")
    score = mae(val["price"], dollars(reseau, X_val))
    print(f"Architecture {architecture} — MAE de validation : {score:.2f} $")
    if score < meilleure_mae:
        meilleure_mae = score
        meilleur = reseau

print("Architecture retenue :", meilleur.hidden_layer_sizes)
print(f"MAE finale de validation retenue : {meilleure_mae:.2f} $")

# Le minimum est indiqué sur le graphique sans modifier les poids finaux.
courbes = pd.DataFrame(meilleur.historique).set_index("epoque")
courbes.to_csv(racine / "historique_mlp.csv")
epoque = courbes["validation"].idxmin()
minimum = courbes.loc[epoque, "validation"]
print(f"Minimum de validation : {minimum:.2f} $ à l'époque {epoque}")

fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
ax.plot(courbes.index, courbes["entrainement"],
        color="#205da8", lw=2.5, label="Entraînement")
ax.plot(courbes.index, courbes["validation"],
        color="#c4540b", lw=2.5, label="Validation")
ax.scatter(epoque, minimum, color="#153f38", s=75, zorder=4,
           label=f"Minimum de validation à l’époque {epoque} ({minimum:.2f} $)")
ax.set_title(f"Évolution de la MAE du réseau {meilleur.hidden_layer_sizes}",
             loc="left", fontsize=18, weight="bold", color="#153f38", pad=16)
ax.set_xlabel("Époque (un passage sur les données d’entraînement)")
ax.set_ylabel("Erreur absolue moyenne ($ CA par mois)")
ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper center",
          bbox_to_anchor=(0.5, -0.15), ncol=3)
image = public / "courbes_mlp.png"
fig.savefig(image, dpi=180)
plt.close(fig)
print("Graphique enregistré dans", image)

# Évaluation finale sur le test.
test = charger("test")
predictions = dollars(meilleur, preparation.transform(test[champs]))
reels = test["price"]
mae_test = mae(reels, predictions)
rmse = ((reels - predictions) ** 2).mean() ** 0.5
reference = (reels - train["price"].median()).abs().mean()

print("\nRéseau de neurones — résultats sur le test")
print(f"Nombre d'annonces : {len(test)}")
print(f"MAE  : {mae_test:.2f} $")
print(f"RMSE : {rmse:.2f} $")
print(f"Gain sur la référence : {reference - mae_test:.2f} $")

resultats = test[["id_document", "rentfaster_id", "price"]].copy()
resultats["prediction_mlp"] = predictions
resultats.to_csv(racine / "predictions_mlp.csv", index=False)
