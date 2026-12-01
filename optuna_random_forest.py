"""Optimisation du Random Forest avec Optuna - Etudiant A."""

import optuna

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


# 3. Fonction de calcul des métriques
def evaluate_model(model):

    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    return {
        "accuracy": accuracy_score(y_val, y_pred),
        "precision": precision_score(
            y_val, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_val, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_val, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_val, y_proba)
    }


# 4. Fonction objective Optuna
def objective(trial):

    # Hyperparamètres imposés par le TP
    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 300
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 3, 20
        ),

        "min_samples_split": trial.suggest_int(
            "min_samples_split", 2, 20
        ),

        "min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 10
        ),

        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2"]
        ),

        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced"]
        )
    }

    # Construction du pipeline
    model = Pipeline([
        ("preprocessor", make_preprocessor(X_train)),

        ("classifier", RandomForestClassifier(
            **params,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Entraînement
    model.fit(X_train, y_train)

    # Evaluation sur Validation
    metrics = evaluate_model(model)

    # Conservation des métriques dans Optuna
    for name, value in metrics.items():
        trial.set_user_attr(name, float(value))

    # Fonction à maximiser
    return metrics["f1_score"]


# 5. Création de l'étude Optuna
if __name__ == "__main__":

    study = optuna.create_study(
        study_name="study_RandomForest",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    # 6. Lancement des 30 trials
    study.optimize(objective, n_trials=30)

    # 7. Meilleur trial
    best_trial = study.best_trial

    print("\n=== MEILLEUR TRIAL ===")
    print("Trial :", best_trial.number)
    print("F1-score :", best_trial.value)

    # 8. Meilleurs hyperparamètres
    print("\n=== MEILLEURS HYPERPARAMETRES ===")

    for name, value in best_trial.params.items():
        print(f"{name}: {value}")

    # 9. Meilleures métriques
    print("\n=== METRIQUES DU MEILLEUR TRIAL ===")

    for name, value in best_trial.user_attrs.items():
        print(f"{name}: {value:.4f}")
