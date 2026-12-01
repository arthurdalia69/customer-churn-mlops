"""Optimisation Random Forest avec Optuna et MLflow."""

import os
import tempfile
from pathlib import Path

import optuna
import mlflow
import mlflow.sklearn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from preprocessing import (
    load_data,
    split_data,
    make_preprocessor
)

# 1. Configuration MLflow
mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:8080")
)

mlflow.set_experiment("Telco_Customer_Churn_Optuna")

# 2. Preparation commune des donnees
X, y = load_data()

X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)


# 3. Fonction objective Optuna
def objective(trial):

    # Hyperparametres imposes par le TP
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

    # Child Run MLflow
    with mlflow.start_run(
        nested=True,
        run_name=f"trial_{trial.number}"
    ) as child_run:

        mlflow.set_tag("model", "RandomForest")
        mlflow.set_tag("dataset_split", "validation")

        # Construction du pipeline
        model = Pipeline([
            ("preprocessor", make_preprocessor(X_train)),
            ("classifier", RandomForestClassifier(
                **params,
                random_state=42,
                n_jobs=-1
            ))
        ])

        # Entrainement sur Train
        model.fit(X_train, y_train)

        # Predictions sur Validation
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        # Calcul des cinq metriques
        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(
                y_val, y_pred, zero_division=0
            ),
            "recall": recall_score(
                y_val, y_pred, zero_division=0
            ),
            "f1": f1_score(
                y_val, y_pred, zero_division=0
            ),
            "roc_auc": roc_auc_score(y_val, y_proba)
        }

        # Enregistrement des hyperparametres
        mlflow.log_params(params)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("trial_number", trial.number)

        # Enregistrement des metriques
        mlflow.log_metrics(metrics)

        # Sauvegarde du modele et du pretraitement
        model_info = mlflow.sklearn.log_model(
            model,
            name="random_forest_model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        # Sauvegarde des artefacts
        with tempfile.TemporaryDirectory() as tmp:

            # Matrice de confusion
            fig, ax = plt.subplots(figsize=(6, 5))

            ConfusionMatrixDisplay.from_predictions(
                y_val,
                y_pred,
                display_labels=["No Churn", "Churn"],
                cmap="Blues",
                ax=ax
            )

            ax.set_title(
                f"Random Forest - Trial {trial.number}"
            )

            fig.tight_layout()

            cm_path = Path(tmp) / "confusion_matrix.png"
            fig.savefig(cm_path, dpi=150)
            plt.close(fig)

            mlflow.log_artifact(str(cm_path))

            # Courbe ROC
            fig, ax = plt.subplots(figsize=(6, 5))

            RocCurveDisplay.from_predictions(
                y_val,
                y_proba,
                name="Random Forest",
                ax=ax
            )

            ax.plot([0, 1], [0, 1], "k--")

            ax.set_title(
                f"ROC - Trial {trial.number}"
            )

            fig.tight_layout()

            roc_path = Path(tmp) / "roc_curve.png"
            fig.savefig(roc_path, dpi=150)
            plt.close(fig)

            mlflow.log_artifact(str(roc_path))

        # Conservation des resultats dans Optuna
        for name, value in metrics.items():
            trial.set_user_attr(name, float(value))

        trial.set_user_attr(
            "run_id", child_run.info.run_id
        )

        trial.set_user_attr(
            "model_uri", model_info.model_uri
        )

        # Metrique principale a maximiser
        return metrics["f1"]


# 4. Parent Run MLflow et etude Optuna
if __name__ == "__main__":

    with mlflow.start_run(
        run_name="study_RandomForest"
    ) as parent_run:

        mlflow.set_tag("model", "RandomForest")

        mlflow.log_params({
            "n_trials": 30,
            "direction": "maximize",
            "objective": "f1",
            "seed": 42
        })

        study = optuna.create_study(
            study_name="study_RandomForest",
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42)
        )

        # Lancement des 30 essais
        study.optimize(objective, n_trials=30)

        # 5. Identification du meilleur trial
        best_trial = study.best_trial

        mlflow.log_param(
            "best_trial", best_trial.number
        )

        mlflow.log_params({
            f"best_{name}": value
            for name, value in best_trial.params.items()
        })

        best_metrics = {
            name: best_trial.user_attrs[name]
            for name in [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc"
            ]
        }

        mlflow.log_metrics(best_metrics)

        mlflow.set_tag(
            "best_child_run_id",
            best_trial.user_attrs["run_id"]
        )

        mlflow.set_tag(
            "best_model_uri",
            best_trial.user_attrs["model_uri"]
        )

        # 6. Historique de l'optimisation
        with tempfile.TemporaryDirectory() as tmp:

            history_path = Path(tmp) / "optuna_trials.csv"

            study.trials_dataframe().to_csv(
                history_path, index=False
            )

            mlflow.log_artifact(str(history_path))

            ax = optuna.visualization.matplotlib.plot_optimization_history(
                study,
                target_name="F1-score"
            )

            ax.set_title("Optimisation Optuna - Random Forest")

            fig = ax.figure
            fig.tight_layout()

            plot_path = Path(tmp) / "optimization_history.png"

            fig.savefig(plot_path, dpi=150)
            plt.close(fig)

            mlflow.log_artifact(str(plot_path))

        # 7. Affichage des resultats
        print("\n=== MEILLEUR TRIAL ===")
        print("Trial :", best_trial.number)
        print("F1-score :", best_trial.value)

        print("\n=== MEILLEURS HYPERPARAMETRES ===")

        for name, value in best_trial.params.items():
            print(f"{name}: {value}")

        print("\n=== METRIQUES DU MEILLEUR TRIAL ===")

        for name, value in best_metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nParent Run :", parent_run.info.run_id)
        print("Experiences enregistrees dans MLflow.")

