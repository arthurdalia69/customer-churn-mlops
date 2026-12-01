"""Optimisation du modèle Random Forest - Etudiant A."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from preprocessing import (
    load_data,
    split_data,
    make_preprocessor
)

# 1. Chargement des données
X, y = load_data()

# 2. Découpage commun
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

# 3. Construction du modèle de référence
model = Pipeline([
    ("preprocessor", make_preprocessor(X_train)),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# 4. Entraînement
model.fit(X_train, y_train)

# 5. Prédictions sur la validation
y_pred = model.predict(X_val)
y_proba = model.predict_proba(X_val)[:, 1]

# 6. Calcul des métriques
metrics = {
    "accuracy": accuracy_score(y_val, y_pred),
    "precision": precision_score(y_val, y_pred, zero_division=0),
    "recall": recall_score(y_val, y_pred, zero_division=0),
    "f1_score": f1_score(y_val, y_pred, zero_division=0),
    "roc_auc": roc_auc_score(y_val, y_proba)
}

# 7. Affichage des résultats
print("\n=== RANDOM FOREST BASELINE ===")

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")
