"""Analyse exploratoire du dataset Telco Customer Churn."""

import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from preprocessing import DATASET, CSV_FILE, load_data

# Dossier des graphiques
output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

# 1. Chargement des données brutes
path = kagglehub.dataset_download(DATASET)
df = pd.read_csv(Path(path) / CSV_FILE)

print("\n=== DIMENSIONS DU DATASET ===")
print(df.shape)

print("\n=== TYPES DES VARIABLES ===")
print(df.dtypes)

print("\n=== STATISTIQUES DESCRIPTIVES ===")
print(df.describe())

print("\n=== VALEURS MANQUANTES ===")
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
print(df.isna().sum())

# 2. Distribution de la variable cible
print("\n=== DISTRIBUTION DU CHURN ===")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Distribution de la variable cible Churn")
plt.xlabel("Désabonnement")
plt.ylabel("Nombre de clients")
plt.tight_layout()
plt.savefig(output_dir / "01_churn_distribution.png", dpi=150)
plt.close()

# 3. Distribution des variables numériques
variables = ["tenure", "MonthlyCharges", "TotalCharges"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for variable, ax in zip(variables, axes):
    sns.histplot(
        data=df,
        x=variable,
        hue="Churn",
        kde=True,
        ax=ax
    )
    ax.set_title(variable)

plt.tight_layout()
plt.savefig(output_dir / "02_numeric_distributions.png", dpi=150)
plt.close()

# 4. Influence du type de contrat
contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print("\n=== CHURN SELON LE CONTRAT ===")
print(contract_churn)

contract_churn.plot(kind="bar", stacked=True, figsize=(9, 5))
plt.title("Proportion de désabonnements selon le contrat")
plt.ylabel("Pourcentage de clients")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(output_dir / "03_contract_churn.png", dpi=150)
plt.close()

# 5. Matrice de corrélation
X, y = load_data()

numeric_data = X[variables].copy()
numeric_data["Churn"] = y

plt.figure(figsize=(7, 6))
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Matrice de corrélation")
plt.tight_layout()
plt.savefig(output_dir / "04_correlation_matrix.png", dpi=150)
plt.close()

# 6. Vérification après nettoyage
print("\n=== DONNEES APRES PRETRAITEMENT ===")
print("Dimensions de X :", X.shape)
print("Valeurs manquantes :", X.isna().sum().sum())

print("\nAnalyse exploratoire terminée.")
print("Graphiques sauvegardés dans :", output_dir)
