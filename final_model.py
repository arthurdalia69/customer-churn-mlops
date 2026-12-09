"""Partie 6 : le modèle final, réentraîné sur train + validation, évalué sur le test, rangé au registre."""
import os
import sys
import tempfile
import warnings

import matplotlib
matplotlib.use("Agg")  # les graphiques vont dans des fichiers, sans fenêtre
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)

from preprocessing import load_data, split_data

# Rappel de MLflow à chaque modèle : nos colonnes entières n'ont plus de valeurs manquantes
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer")

EXPERIMENT = "Telco_Customer_Churn_Optuna"
STUDIES = ["study_RandomForest", "study_LogisticRegression"]
MODEL_NAME = "telco_churn_model"

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:8080"))
mlflow.set_experiment(EXPERIMENT)


def best_trial(study):
    """Le meilleur essai d'une étude : son run enfant au F1 de validation le plus haut.

    Arrête le script avec un message clair si l'étude, ses essais ou le modèle manquent.
    """
    parents = mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list",
                                 filter_string=f"attributes.run_name = '{study}'",
                                 order_by=["attributes.start_time DESC"], max_results=1)
    if not parents:
        sys.exit(f"{study} introuvable dans MLflow : lance d'abord son script Optuna.")
    trials = mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list",
                                filter_string=f"tags.mlflow.parentRunId = '{parents[0].info.run_id}'",
                                order_by=["metrics.f1 DESC"], max_results=1)
    if not trials:
        sys.exit(f"{study} n'a aucun essai dans MLflow : relance son script Optuna.")
    if not trials[0].outputs.model_outputs:
        sys.exit(f"Le meilleur essai de {study} n'a pas de modèle enregistré dans MLflow.")
    return trials[0]


if __name__ == "__main__":
    # a. Le meilleur essai de chaque étude, puis le meilleur des deux sur le F1 de validation
    best = {study: best_trial(study) for study in STUDIES}
    for study, trial in best.items():
        print(f"{study} : {trial.info.run_name}, F1 validation {trial.data.metrics['f1']:.3f}")
    study = max(best, key=lambda s: best[s].data.metrics["f1"])
    trial = best[study]
    print("Retenu :", study, trial.info.run_name, trial.data.params)

    # b. Le même découpage que les deux études (preprocessing.py, graine 42). Le modèle est
    #    un pipeline : clone() le rend vierge, préparation des données comprise, et tout est
    #    réappris sur train + validation seulement. Le test reste hors de l'entraînement.
    X, y = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    model_id = trial.outputs.model_outputs[0].model_id
    model = clone(mlflow.sklearn.load_model(f"models:/{model_id}"))
    model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))

    # c. Une seule évaluation, sur le test qu'Optuna n'a jamais vu
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # d. Les cinq métriques du TP
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    print("Sur le test :", {name: round(value, 3) for name, value in metrics.items()})

    with mlflow.start_run(run_name="final_model"):
        mlflow.set_tags({"model": study.removeprefix("study_"), "dataset_split": "test",
                         "source_trial": f"{study}/{trial.info.run_name}",
                         "source_run_id": trial.info.run_id})
        mlflow.log_params(trial.data.params)
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(model, name="final_model", input_example=X_train.head(3),
                                        skops_trusted_types=["sklearn.tree._tree.Tree"])
        with tempfile.TemporaryDirectory() as folder:
            RocCurveDisplay.from_predictions(y_test, y_proba, name=study.removeprefix("study_"),
                                             plot_chance_level=True)
            plt.title("Modèle final, ensemble de test")
            plt.savefig(f"{folder}/roc_curve_test.png")
            plt.close()  # chaque figure est fermée dès qu'elle est enregistrée
            ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
                                                    display_labels=["No Churn", "Churn"])
            plt.title("Modèle final, ensemble de test")
            plt.savefig(f"{folder}/confusion_matrix_test.png")
            plt.close()
            mlflow.log_artifact(f"{folder}/roc_curve_test.png")
            mlflow.log_artifact(f"{folder}/confusion_matrix_test.png")

    # e. Le modèle final entre au registre MLflow
    version = mlflow.register_model(model_uri=info.model_uri, name=MODEL_NAME)

    # f. Le choix et ses chiffres, écrits sur la version du registre
    mlflow.MlflowClient().update_model_version(
        MODEL_NAME, version.version,
        description=(f"{study}, {trial.info.run_name} : meilleur F1 de validation des deux "
                     f"études ({trial.data.metrics['f1']:.3f}). Réentraîné sur train + "
                     f"validation. Sur le test : F1 {metrics['f1']:.3f}, "
                     f"ROC-AUC {metrics['roc_auc']:.3f}."))
    print(f"Registre : {MODEL_NAME}, version {version.version}")
