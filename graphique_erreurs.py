# =============================================================================================
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
# =============================================================================================
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Scores en dollars canadiens observés sur les mêmes 3 774 annonces de test.
modeles = ["XGBoost", "Réseau de neurones", "Random Forest"]
mae = [363.37, 371.46, 382.08]
rmse = [959.45, 964.70, 982.41]

positions = np.arange(len(modeles))
fig, ax = plt.subplots(figsize=(10, 4.8))
fig.subplots_adjust(left=.20, right=.96, top=.75, bottom=.15)
fig.text(.04, .91, "Erreur de prédiction du loyer mensuel", fontsize=21, weight="bold", color="#173746")
fig.text(.04, .83, "3 774 annonces de test  ·  Une valeur plus faible indique une meilleure prédiction.", fontsize=11)
for valeurs, decalage, couleur, nom in [
    (mae, -.17, "#237567", "MAE"),
    (rmse, .17, "#4c638b", "RMSE")
]:
    barres = ax.barh(positions + decalage, valeurs, height=.28, color=couleur, label=nom)
    etiquettes = [f"{v:.2f} $".replace(".", ",") for v in valeurs]
    ax.bar_label(barres, labels=etiquettes, padding=5, fontsize=10)

ax.set_yticks(positions, labels=modeles)
ax.set_ylim(2.55, -.55)
ax.set_xlim(0, 1130)
ax.set_xlabel("Erreur sur le loyer mensuel ($ CA)")
ax.grid(axis="x", alpha=.15)
ax.set_axisbelow(True)
ax.tick_params(length=0, pad=6)
for bord in ax.spines.values():
    bord.set_visible(False)
ax.legend(loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(1,1.01))
fig.savefig(Path(__file__).with_name("graphique_erreurs.png"), dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)
