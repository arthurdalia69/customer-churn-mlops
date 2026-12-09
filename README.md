# customer-churn-mlops

Prédiction du départ des clients d'un opérateur téléphonique (Customer Churn), sur le dataset Telco Customer Churn de Kaggle. Deux modèles sont optimisés avec Optuna, chaque essai est suivi dans MLflow, et le meilleur modèle est enregistré dans le registre MLflow.

TP MLOps du cours Gestion de projet IA, en binôme :

- Imane Sentissi, étudiante A : Random Forest
- Arthur Dalia, étudiant B : régression logistique

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `preprocessing.py` | Chargement du dataset, découpage et préparation des données, communs aux deux modèles |
| `exploratory_analysis.py` | Analyse exploratoire, figures enregistrées dans `figures/` |
| `optuna_random_forest.py` | Étude Optuna du Random Forest, 30 essais |
| `optuna_logistic_regression.py` | Étude Optuna de la régression logistique, 30 essais |
| `final_model.py` | Choix du meilleur essai, réentraînement, évaluation sur le test, registre |
| `requirements.txt` | Versions exactes des bibliothèques utilisées |

## Installation

```bash
git clone https://github.com/arthurdalia69/customer-churn-mlops.git
cd customer-churn-mlops
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

Le dataset se télécharge au premier lancement d'un script, avec `kagglehub`, puis reste en cache sur l'ordinateur.

## Configuration du serveur MLflow

Dans un premier terminal, depuis la racine du dépôt :

```bash
conda activate mlflow-env
mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 8080
```

L'interface s'ouvre ensuite sur http://127.0.0.1:8080.

- **Port 8080 au lieu de 5000** : sur macOS, le récepteur AirPlay occupe déjà le port 5000.
- **Base SQLite `mlflow.db`** : elle garde les expériences, les runs, les paramètres, les métriques et le registre des modèles. Sans l'option `--backend-store-uri`, MLflow prendrait à la place un dossier `mlruns/` s'il en trouvait un.
- **Dossier `mlartifacts/`** : les modèles, les courbes ROC, les matrices de confusion et les autres fichiers des runs.
- **Les deux sont créés dans le dossier où le serveur est lancé.** Le lancer ailleurs, c'est repartir d'une base vide. Ils restent après l'arrêt du serveur (Ctrl + C) et sont ignorés par git : chaque ordinateur garde ses propres runs.
- **Les scripts envoient leurs runs à `http://127.0.0.1:8080`**, dans l'expérience `Telco_Customer_Churn_Optuna`, créée au premier lancement.

## Reproduire le meilleur modèle

Le serveur tourne. Dans un second terminal, depuis la racine du dépôt :

```bash
conda activate mlflow-env
python optuna_random_forest.py        # run parent study_RandomForest, 30 essais
python optuna_logistic_regression.py  # run parent study_LogisticRegression, 30 essais
python final_model.py                 # choix, réentraînement, test, registre
```

Chaque étude crée un run parent et un run enfant par essai. Un essai entraîne son modèle sur le train, le note sur la validation, puis enregistre ses hyperparamètres, les cinq métriques (accuracy, précision, rappel, F1, ROC-AUC), le modèle, la courbe ROC et la matrice de confusion. Optuna maximise le F1.

`final_model.py` fait ensuite la partie 6 :

1. il cherche, dans chaque étude, l'essai au meilleur F1 de validation, puis garde le meilleur des deux ;
2. il réentraîne ce modèle sur train + validation, avec les mêmes hyperparamètres ;
3. il l'évalue une seule fois, sur le test, jamais vu pendant l'optimisation ;
4. il enregistre le run `final_model`, avec les cinq métriques, la courbe ROC et la matrice de confusion du test ;
5. il inscrit le modèle au registre sous le nom `telco_churn_model`, avec le choix et ses chiffres dans la description de la version.

Chaque lancement de `final_model.py` ajoute une nouvelle version au registre.

## Résultats

Découpage stratifié 60 / 20 / 20 : 4 225 clients pour l'entraînement, 1 409 pour la validation et 1 409 pour le test, avec 26,5 % de départs dans chaque ensemble. La graine 42 fixe le découpage, Optuna et les modèles.

Meilleur essai de chaque étude, sur la validation :

| Étude | Essai | Accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| `study_RandomForest` | `trial_18` | 0,757 | 0,528 | 0,783 | 0,631 | 0,836 |
| `study_LogisticRegression` | `trial_19` | 0,751 | 0,520 | 0,789 | 0,627 | 0,835 |

Le modèle retenu est le Random Forest de `trial_18`, qui a le meilleur F1 de validation : 239 arbres, `max_depth` 9, `min_samples_split` 12, `min_samples_leaf` 1, `max_features` `sqrt`, `class_weight` `balanced`.

Sur le test, après réentraînement sur train + validation : accuracy 0,751, précision 0,520, rappel 0,781, F1 0,625, ROC-AUC 0,842. Il est enregistré au registre comme `telco_churn_model`, version 1.

Ces chiffres ont été obtenus avec un Python x86_64. Avec un Python arm64 (Mac Apple Silicon), les calculs en virgule flottante diffèrent un peu : Optuna peut alors explorer d'autres essais et les chiffres varier légèrement.

## Réutiliser le modèle du registre

Le serveur tourne. Depuis la racine du dépôt :

```python
import mlflow
from preprocessing import load_data, split_data

mlflow.set_tracking_uri("http://127.0.0.1:8080")
model = mlflow.sklearn.load_model("models:/telco_churn_model/1")

X, y = load_data()
X_test = split_data(X, y)[2]
print(model.predict(X_test.head(5)))  # 1 : le client risque de partir
```

Le modèle est un pipeline scikit-learn : il prépare lui-même les données brutes, normalisation et encodage compris.
