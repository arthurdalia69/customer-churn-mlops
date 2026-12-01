"""Étude Optuna de la régression logistique (étudiant B), suivie dans MLflow."""
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")  # les graphiques vont dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt
import mlflow
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from preprocessing import load_data, make_preprocessor, split_data

# Rappel de MLflow à chaque modèle : nos colonnes entières n'ont plus de valeurs manquantes
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer")

mlflow.set_tracking_uri(uri="http://127.0.0.1:8080")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

X, y = load_data()
X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)


def objective(trial):
    """Un essai : des hyperparamètres proposés par Optuna, un modèle, son F1 sur la validation."""
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "l1_ratio": 0.0,  # pénalité L2 : remplace penalty="l2", déprécié depuis scikit-learn 1.8
        "max_iter": 1000,
        "random_state": 42,
    }
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
        model = Pipeline([
            ("prep", make_preprocessor(X_train)),
            ("model", LogisticRegression(**params)),
        ])
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred),
            "recall": recall_score(y_val, y_pred),
            "f1": f1_score(y_val, y_pred),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }
        mlflow.log_params({**params, "penalty": "l2"})
        mlflow.log_metrics(metrics)
        for name, value in metrics.items():  # gardées pour le run parent
            trial.set_user_attr(name, float(value))
        mlflow.sklearn.log_model(model, name="model", input_example=X_train.head(3),
                                 pip_requirements="requirements.txt")
        with tempfile.TemporaryDirectory() as folder:
            RocCurveDisplay.from_predictions(y_val, y_proba)
            plt.savefig(f"{folder}/roc_curve.png")
            ConfusionMatrixDisplay.from_predictions(y_val, y_pred)
            plt.savefig(f"{folder}/confusion_matrix.png")
            plt.close("all")
            mlflow.log_artifact(f"{folder}/roc_curve.png")
            mlflow.log_artifact(f"{folder}/confusion_matrix.png")
    return metrics["f1"]


if __name__ == "__main__":
    with mlflow.start_run(run_name="study_LogisticRegression"):
        # Graine fixée : relancer le script redonne les mêmes essais (partie 7)
        study = optuna.create_study(direction="maximize", study_name="study_LogisticRegression",
                                    sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=30)
        mlflow.log_params(study.best_params)
        mlflow.log_metrics(study.best_trial.user_attrs)  # les cinq métriques du meilleur essai
    print("Meilleur F1 :", round(study.best_value, 3), "avec", study.best_params)
