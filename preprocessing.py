"""Préparation commune des données, utilisée par les deux études Optuna."""
import kagglehub
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET = "blastchar/telco-customer-churn/versions/1"
CSV_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
SEED = 42


def load_data():
    """Télécharge le dataset (gardé en cache) et renvoie X et la cible y."""
    df = pd.read_csv(f"{kagglehub.dataset_download(DATASET)}/{CSV_FILE}")
    df = df.drop(columns="customerID")
    # 11 clients arrivés ce mois-ci (tenure = 0) n'ont pas encore de total facturé
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = (df.pop("Churn") == "Yes").astype(int)
    return df, y


def split_data(X, y):
    """60 % train, 20 % validation, 20 % test, avec la même part de départs dans chacun."""
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(X):
    """Normalise les colonnes numériques et encode les catégorielles en 0/1."""
    categorical = [c for c in X.columns if c not in NUMERIC]
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


if __name__ == "__main__":
    X, y = load_data()
    print("Données :", X.shape, "| valeurs manquantes :", int(X.isna().sum().sum()))
    for name, part in zip(["train", "validation", "test"], split_data(X, y)[3:]):
        print(f"{name} : {len(part)} clients, {part.mean():.1%} de départs")
