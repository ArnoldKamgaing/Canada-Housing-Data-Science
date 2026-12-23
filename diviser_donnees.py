# =============================================================================================
# DEVOIR FAIT PAR:
# KAMGAING KOUDJOU ARNOLD ULRICH 
# =============================================================================================
import json
from pathlib import Path
import random

fichier = Path(__file__).with_name("logements-regression.jsonl")

annonces = []

with fichier.open("r", encoding="utf-8") as source:
    for ligne in source:
        annonce = json.loads(ligne)
        annonces.append(annonce)

print(f"Nombre d’annonces chargées : {len(annonces)}")

if annonces:
    print("Première annonce :", annonces[0])

# Regrouper les lignes qui portent le même identifiant RentFaster
groupes = {}

for annonce in annonces:
    identifiant = annonce["rentfaster_id"]

    if identifiant not in groupes:
        groupes[identifiant] = []

    groupes[identifiant].append(annonce)

# Compter les identifiants associés à plusieurs lignes
nombre_groupes_repetes = sum(
    1 for groupe in groupes.values() if len(groupe) > 1
)

print(f"Identifiants RentFaster distincts : {len(groupes)}")
print(f"Identifiants présents plusieurs fois : {nombre_groupes_repetes}")
# Mélanger les identifiants de manière reproductible
identifiants = sorted(groupes)
generateur = random.Random(42)
generateur.shuffle(identifiants)

# Calculer les seuils en nombre d'annonces
total = len(annonces)
fin_entrainement = round(total * 0.70)
fin_validation = round(total * 0.85)

entrainement = []
validation = []
test = []
nombre_reparti = 0

for identifiant in identifiants:
    groupe = groupes[identifiant]

    if nombre_reparti < fin_entrainement:
        entrainement.extend(groupe)
    elif nombre_reparti < fin_validation:
        validation.extend(groupe)
    else:
        test.extend(groupe)

    nombre_reparti += len(groupe)

print(f"Entraînement : {len(entrainement)} annonces")
print(f"Validation   : {len(validation)} annonces")
print(f"Test         : {len(test)} annonces")
print(f"Total réparti : {nombre_reparti} annonces")
# Vérifier que chaque identifiant RentFaster appartient à un seul ensemble
ids_entrainement = {annonce["rentfaster_id"] for annonce in entrainement}
ids_validation = {annonce["rentfaster_id"] for annonce in validation}
ids_test = {annonce["rentfaster_id"] for annonce in test}

if (ids_entrainement & ids_validation
        or ids_entrainement & ids_test
        or ids_validation & ids_test):
    raise ValueError("Un identifiant RentFaster apparaît dans plusieurs ensembles.")

print("Vérification réussie : aucun identifiant partagé entre les ensembles.")

# Enregistrer chaque liste dans un fichier JSONL
dossier = Path(__file__).parent / "ensembles"
dossier.mkdir(exist_ok=True)

ensembles = {
    "entrainement": entrainement,
    "validation": validation,
    "test": test
}

for nom, observations in ensembles.items():
    chemin = dossier / f"{nom}.jsonl"

    with chemin.open("w", encoding="utf-8") as sortie:
        for annonce in observations:
            sortie.write(json.dumps(annonce, ensure_ascii=False) + "\n")

    print(f"{chemin.name} : {len(observations)} annonces enregistrées") 