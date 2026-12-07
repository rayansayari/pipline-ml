"""Pipeline - Phase Data Understanding (Breast Cancer WDBC).

Les étapes Modeling (train / evaluate / save / load) seront ajoutées plus tard.
"""
import os

import matplotlib
matplotlib.use("Agg")  # génère les images sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

DATA_PATH = "wdbc.csv"
REPORTS_DIR = "reports"


def load_data(path=DATA_PATH):
    """Charge le CSV ; le télécharge depuis UCI s'il n'existe pas (cellule 2.3)."""
    if not os.path.exists(path):
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=17)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df.to_csv(path, index=False)
        print(f"Données téléchargées et sauvegardées dans {path}")
    return pd.read_csv(path)


def check_data_quality(df):
    """Vérifie dimensions, types, manquants, doublons, répartition M/B (cellules 2.5.1 à 2.5.4)."""
    report = {
        "n_samples": df.shape[0],
        "n_columns": df.shape[1],
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
        "class_counts": df["Diagnosis"].value_counts().to_dict(),
    }
    for key, value in report.items():
        print(f"{key:14s}: {value}")
    return report


def explore_data(df, reports_dir=REPORTS_DIR):
    """Statistiques, moyennes par classe, corrélations et PCA (cellules 2.5.5, 2.5.6, 2.6).

    Sauvegarde 2 graphiques dans le dossier reports/.
    """
    os.makedirs(reports_dir, exist_ok=True)
    print(df.describe().T.head(10))

    # Moyennes par classe : ratio Malignant / Benign (cellule 2.6)
    class_means = df.groupby("Diagnosis").mean().T
    class_means["Ratio M/B"] = class_means["M"] / class_means["B"]
    top10 = class_means.sort_values("Ratio M/B", ascending=False).head(10).round(2)
    print("\nTop 10 des features les plus discriminantes :\n", top10)

    # Matrice de corrélation
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(15, 15))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "correlation_matrix.png"))
    plt.close()

    # Variance expliquée par la PCA
    X_scaled = StandardScaler().fit_transform(numeric_df)
    pca = PCA().fit(X_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_) * 100
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    plt.axhline(80, linestyle="--", label="80 %")
    plt.xlabel("Composante principale")
    plt.ylabel("Variance cumulée (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "pca_variance.png"))
    plt.close()
    print(f"\nGraphiques sauvegardés dans {reports_dir}/")
    return top10


def prepare_data(df):
    """Nettoie, encode la cible (M=1, B=0) et standardise les features.

    Retourne: X_scaled (DataFrame), y (Series), scaler
    """
    df = df.drop_duplicates().dropna()
    X = df.drop(columns="Diagnosis")
    y = (df["Diagnosis"] == "M").astype(int)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
    return X_scaled, y, scaler
