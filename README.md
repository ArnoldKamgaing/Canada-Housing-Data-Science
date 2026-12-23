# Canada Housing Data Science

**Recherche sémantique immobilière et prédiction des loyers au Canada**

Arnold Ulrich Kamgaing Koudjou · Université du Québec à Trois-Rivières (UQTR) · Projet universitaire

Python · Node.js · Express · MongoDB Atlas · scikit-learn · XGBoost

| Données de régression | Dimensions vectorielles | MAE XGBoost (test) | Réduction de MAE vs référence |
|---:|---:|---:|---:|
| 25 544 observations | 384 | 363,37 CAD | ≈ 47,5 % |

![Comparaison des erreurs de prédiction sur le test](public/graphique_erreurs.png)

[Étude de cas détaillée](https://github.com/ArnoldKamgaing/ArnoldKamgaing/blob/main/projets/recherche-immobiliere.md) · [LinkedIn](https://www.linkedin.com/in/arnold-ulrich-kamgaing-koudjou-b89a03328)

> Démonstration académique. Les données brutes et identifiants d'accès ne sont pas inclus. Les résultats sont ceux du projet original ; l'exécution complète nécessite un cluster de démonstration personnel et les données autorisées.

Le site utilise Express et MongoDB Atlas pour rechercher, consulter, créer, modifier et supprimer des annonces. Le bouton **Modèles de prédiction** donne accès aux expériences réalisées en Python. Les fiches affichent les loyers annoncés. Les résultats des modèles sont précalculés et consultables sans relancer l’entraînement.

## 1. Lancer le site sous Windows

Cloner le dépôt (`git clone https://github.com/ArnoldKamgaing/Canada-Housing-Data-Science.git`) et ouvrir PowerShell dans le dossier qui contient `serveur.js`. Utiliser une version de Node.js qui accepte `--env-file`, avec npm et une connexion Internet. Prévoir un délai au premier démarrage pour le téléchargement du modèle de texte.

```powershell
npm ci
```

Le serveur lit la variable `MONGODB_URI`. Copier `.env.example` vers `.env` et indiquer uniquement les identifiants de son propre cluster MongoDB Atlas. Ne jamais publier le fichier `.env`.

```powershell
Copy-Item .env.example .env
node --env-file=.env .\serveur.js
```

Ouvrir [http://localhost:3000](http://localhost:3000). Garder le terminal ouvert. Pour arrêter le serveur, appuyer sur **Ctrl+C**.

### Configuration MongoDB Atlas

| Paramètre | Valeur |
|---|---|
| Base et collection | `immobilier_canada.logements` |
| Index de recherche | `logements_vector_index` |
| Définition de l’index | `index-vectoriel.json` |
| Champ vectoriel | `embedding`, 384 dimensions, similarité cosinus |
| Filtre | `province` |

Créer un cluster de démonstration dédié et configurer l'index selon `index-vectoriel.json`. Utiliser des annonces autorisées, avec leurs embeddings, et des droits limités à la collection nécessaire. Restreindre les accès réseau. Cette application universitaire n'est pas prévue pour un déploiement public en production.

## 2. Vérifier le fonctionnement

1. **Rechercher.** Attendre le message « Recherche vectorielle disponible ». Saisir « appartement avec une chambre au Québec », sélectionner la province correspondante et cliquer sur **Rechercher**. Le serveur compare le vecteur de la requête aux annonces avec `$vectorSearch`. Il affiche au plus cinq résultats avec un score d’au moins 0,60. Une ville saisie dans le texte ne constitue pas un filtre strict.
2. **Créer.** Utiliser **Créer une annonce** pour préparer une fiche de démonstration. Examiner les annonces similaires avant de confirmer la création.
3. **Modifier.** Retrouver la fiche de démonstration, cliquer sur **Voir la fiche**, puis **Modifier**. Le prix, le type, la ville, le nombre de chambres et le nombre de salles de bains sont modifiables. Passer par exemple de trois à quatre chambres et enregistrer. Le serveur recalcule la description et le vecteur. Après actualisation de l’index, relancer la recherche et vérifier la nouvelle valeur.
4. **Supprimer.** Si nécessaire, supprimer uniquement la fiche de démonstration et confirmer l’opération.

## 3. Consulter les modèles et les graphiques

Dans **Modèles de prédiction**, trois onglets présentent les expériences.

- **Algorithmes** explique les formules et les réglages de Random Forest, XGBoost et du réseau de neurones MLP.
- **Comparaison** présente la MAE de validation, puis les erreurs et les gains sur les 3 774 annonces de test.
- **Graphiques** permet d’agrandir les trois figures stockées dans `public/`.

| Fichier | Contenu |
|---|---|
| [graphique_erreurs.png](public/graphique_erreurs.png) | MAE et RMSE de test |
| [graphique_gains_modeles.png](public/graphique_gains_modeles.png) | Réduction de la MAE par rapport à la médiane et intervalles de confiance à 95 % |
| [courbes_mlp.png](public/courbes_mlp.png) | MAE d’entraînement et de validation à chaque époque |

Les montants sont exprimés en dollars canadiens par mois. Les deux erreurs sont à minimiser. Le gain correspond à la réduction de la MAE par rapport à la référence, calculée avant arrondi.

| Modèle retenu | MAE finale de validation | MAE de test | RMSE de test | Gain de MAE |
|---|---:|---:|---:|---:|
| Random Forest, profondeur 20 | 352,81 | 382,08 | 982,41 | 309,79 |
| XGBoost, profondeur 6 | 346,52 | 363,37 | 959,45 | 328,51 |
| MLP, couches de 64 et 32 neurones | 339,39 | 371,46 | 964,70 | 320,42 |

La référence prédit le loyer médian d’entraînement de 2 045 $ et obtient une MAE de test de 691,87 $. Le MLP atteint son minimum de validation à l’époque 24 (329,60 $). Les poids conservés sont ceux de la dernière époque (339,39 $ en validation). XGBoost obtient la plus faible MAE de test. L’intervalle de confiance à 95 % de l’avantage du MLP sur XGBoost va de −20,90 $ à 4,63 $ et inclut zéro.

## 4. Reproduire les résultats avec Python

Cette étape est facultative pour la démonstration du site. Les données brutes, ensembles et prédictions individuelles ne sont pas inclus dans ce dépôt ; il faut les reconstruire à partir de données dont la licence autorise l’utilisation. Les commandes réécrivent les prédictions et les graphiques. Pour conserver les résultats initiaux, travailler sur une copie du projet.

Les fichiers `entrainement.jsonl`, `validation.jsonl` et `test.jsonl` du dossier `ensembles/` contiennent respectivement 17 891, 3 879 et 3 774 annonces. Le découpage par `rentfaster_id` évite qu’un même groupe apparaisse dans plusieurs ensembles. Le script `diviser_donnees.py` sert à recréer ces ensembles à partir de `logements-regression.jsonl`.

Dans un second terminal PowerShell, à la racine du projet, exécuter les commandes dans cet ordre :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe modele_random_forest.py
.\.venv\Scripts\python.exe modele_xgboost.py
.\.venv\Scripts\python.exe modele_reseau_neurones.py
.\.venv\Scripts\python.exe comparer_modeles.py
.\.venv\Scripts\python.exe graphique_erreurs.py
Copy-Item .\graphique_erreurs.png .\public\ -Force
Copy-Item .\graphique_gains_modeles.png .\public\ -Force
```

- Les trois modèles produisent `predictions_rf.csv`, `predictions_xgb.csv` et `predictions_mlp.csv`.
- Le MLP écrit `historique_mlp.csv` et génère directement `public/courbes_mlp.png`.
- `comparer_modeles.py` regroupe le loyer réel et les trois prédictions dans `predictions_test_completes.csv`. Il effectue 5 000 tirages bootstrap appariés sur les 1 336 groupes de test et utilise `graphique_gains.py` pour tracer les gains.
- Les tableaux et commentaires du site sont inscrits dans `index.html`. Si les valeurs changent après une nouvelle exécution, mettre aussi à jour le texte et le rapport.

## 5. Source des données et rapport

S. Gavrylov (2024), [25,000+ Canadian Rental Housing Market — June 2024, jeu de données sur Kaggle](https://www.kaggle.com/datasets/sergiygavrylov/25000-canadian-rental-housing-market-june-2024).

Le fichier source `rentfaster.csv` contient 25 771 annonces. Après exclusion des 227 loyers nuls ou négatifs, la régression porte sur 25 544 observations. Les cinq caractéristiques utilisées sont le type, la ville, la province, le nombre de chambres et le nombre de salles de bains. La cible est le loyer mensuel.

L’étude de cas publique présente les résultats et limites documentés : [Portfolio](https://github.com/ArnoldKamgaing/ArnoldKamgaing/blob/main/projets/recherche-immobiliere.md). Le rapport original contenant des données personnelles n’est pas inclus.
