"""Point d'entrée : exécute les étapes du pipeline (phase Data Understanding)."""
import argparse

from model_pipeline import (check_data_quality, explore_data, load_data,
                            prepare_data)


def main():
    parser = argparse.ArgumentParser(description="Pipeline - Data Understanding")
    parser.add_argument("--step", required=True,
                        choices=["load", "check", "explore", "prepare", "all"],
                        help="Étape à exécuter")
    args = parser.parse_args()

    df = load_data()

    if args.step in ("load", "all"):
        print("Données chargées :", df.shape)
    if args.step in ("check", "all"):
        check_data_quality(df)
    if args.step in ("explore", "all"):
        explore_data(df)
    if args.step in ("prepare", "all"):
        X_scaled, y, _ = prepare_data(df)
        print("Données préparées :", X_scaled.shape, "| cible :", y.shape)


if __name__ == "__main__":
    main()
