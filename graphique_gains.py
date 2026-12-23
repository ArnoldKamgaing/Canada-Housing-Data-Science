# =============================================================================================
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
# =============================================================================================
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def tracer_gains(lignes, destination):
    fig, ax = plt.subplots(figsize=(10, 4.4))
    fig.subplots_adjust(left=.21, right=.96, top=.73, bottom=.23)
    fig.text(.04,.89,"Gain de précision sur le loyer mensuel",fontsize=21,weight="bold",color="#173746")
    fig.text(.04,.80,"3 774 annonces de test  ·  Réduction de la MAE par rapport au loyer médian",fontsize=11,color="#405863")
    for y, (nom, gain, bas, haut) in enumerate(lignes):
        ax.barh(y,gain,height=.45,color="#88c8c0")
        ax.errorbar(gain,y,xerr=[[gain-bas],[haut-gain]],fmt="o",color="#133d4a",capsize=5)
        ax.text(gain/2,y,f"{gain:.2f} $".replace(".",","),ha="center",va="center",weight="bold",color="#143944")
    ax.set_yticks(range(len(lignes)),[r[0] for r in lignes])
    ax.set_ylim(len(lignes)-.45,-.55)
    ax.set_xlim(0,400)
    ax.axvline(50,color="#a04c18",linestyle="--",linewidth=1.6)
    ax.set_xlabel("Gain de MAE ($ CA par mois)")
    ax.grid(axis="x",alpha=.15)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7)
    for bord in ax.spines.values():
        bord.set_visible(False)
    fig.legend(handles=[
        Line2D([],[],color="#133d4a",marker="o",label="Gain observé et IC à 95 %"),
        Line2D([],[],color="#a04c18",ls="--",label="Seuil utile : 50 $")
    ],loc="lower center",ncol=2,frameon=False)
    fig.savefig(destination,dpi=240,bbox_inches="tight",facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    tracer_gains([
        ("XGBoost",328.51,290.24,370.70),
        ("Réseau de neurones",320.42,279.01,365.92),
        ("Random Forest",309.79,280.01,340.98)
    ],Path(__file__).with_name("graphique_gains_modeles.png"))
