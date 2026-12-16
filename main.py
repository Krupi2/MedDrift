import argparse
import os

from data_loader import ClinicalDataLoader, DEFAULT_KAGGLEHUB_PATH
from evaluator import ExperimentRunner
from visualization import ExperimentVisualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Uruchamia serię eksperymentów badających wpływ jakości danych CSV na modele ML."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Ścieżka do pliku CSV (domyślnie Heart Failure Prediction z kagglehub).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Nazwa kolumny docelowej (y); bez podania wykrywana automatycznie.",
    )
    parser.add_argument(
        "--condition",
        type=str,
        default=None,
        help="Nazwa kolumny warunkującej dla mechanizmu MAR (np. Age).",
    )
    parser.add_argument(
        "--zero-handling",
        type=str,
        default="train_median",
        choices=["train_median", "drop", "keep"],
        help="Obsługa zer fizjologicznych (domyślnie: train_median).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Liczba foldów CV / powtórzeń losowych (domyślnie: 5).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Analiza wpływu jakości danych na modele ML (Random Forest vs XGBoost)\n")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    loader = ClinicalDataLoader(random_state=42)

    if args.csv:
        df = loader.load_any_csv(
            filepath=args.csv,
            target_col=args.target,
            condition_col=args.condition,
            zero_handling=args.zero_handling,
        )
        output_dir = os.path.join(base_dir, "results", loader.dataset_name)
    else:
        df = loader.load_heart_failure_csv(
            filepath=DEFAULT_KAGGLEHUB_PATH,
            zero_handling=args.zero_handling,
        )
        output_dir = os.path.join(base_dir, "results")

    os.makedirs(output_dir, exist_ok=True)

    X_train, X_test, y_train, y_test = loader.split_data(df, test_size=0.2)
    cv_splits = loader.create_cv_splits(df, n_splits=args.repeats)

    print(f"[1/8] Wczytano zbiór '{loader.dataset_name}': {df.shape[0]} rekordów, {X_train.shape[1]} cech po kodowaniu.")
    print(f"      Kolumna docelowa (y): '{loader.target_col}' | Kolumna warunkująca MAR: '{loader.condition_col}'")
    print(f"      Cechy ciągłe poddawane degradacji: {loader.numerical_cols}")
    print(f"      Rozkład klasy docelowej ({loader.target_col}):")
    for cls, pct in df[loader.target_col].value_counts(normalize=True).items():
        cls_label = loader.class_names[cls] if cls < len(loader.class_names) else str(cls)
        print(f"        Klasa {cls} ({cls_label}): {pct * 100:.1f}% ({int((df[loader.target_col] == cls).sum())} rekordów)")

    print(f"      Walidacja krzyżowa: {len(cv_splits)}-fold StratifiedKFold (przetwarzanie w ramach foldów)\n")

    runner = ExperimentRunner(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        numerical_cols=loader.numerical_cols,
        condition_col=loader.condition_col,
        random_state=42,
        cv_splits=cv_splits,
    )

    print("[2/8] Eksperyment 1: braki danych (MCAR, MAR, MNAR)...")
    df_missing = runner.run_missing_data_experiments(
        degradation_levels=[0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50],
        mechanisms=["MCAR", "MAR", "MNAR"],
        n_repeats=args.repeats,
    )
    missing_csv = os.path.join(output_dir, "results_missing_data.csv")
    df_missing.to_csv(missing_csv, index=False)

    baseline = (
        df_missing[
            (df_missing["Degradation_Level"] == 0.0) & (df_missing["Mechanism"] == "MCAR")
        ]
        .groupby("Model")[["Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC", "Brier_Score"]]
        .agg(["mean", "std"])
        .round(4)
    )
    print("\nWyniki bazowe (0% degradacji, CV mean +/- std):")
    print(baseline)

    print("\n[3/8] Eksperyment 2: szum Gaussowski N(0, sigma^2)...")
    df_noise = runner.run_noise_experiments(
        noise_levels=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5],
        n_repeats=args.repeats,
    )
    noise_csv = os.path.join(output_dir, "results_gaussian_noise.csv")
    df_noise.to_csv(noise_csv, index=False)

    print("[4/8] Eksperyment 3: wartości odstające (Outliers) i winsoryzacja IQR...")
    df_outliers = runner.run_outlier_experiments(
        outlier_rates=[0.0, 0.02, 0.05, 0.10, 0.15, 0.20],
        n_repeats=args.repeats,
    )
    outliers_csv = os.path.join(output_dir, "results_outliers.csv")
    df_outliers.to_csv(outliers_csv, index=False)

    print("[5/8] Eksperyment 4: degradacja łączna (MAR + szum + outliers)...")
    df_compound = runner.run_compound_degradation_experiments(
        severity_levels=[0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50],
        n_repeats=args.repeats,
    )
    compound_csv = os.path.join(output_dir, "results_compound_degradation.csv")
    df_compound.to_csv(compound_csv, index=False)

    print("[6/8] Eksperyment 5: dryf ważności cech...")
    df_feat = runner.run_feature_importance_drift(
        degradation_levels=[0.0, 0.15, 0.30, 0.45],
        n_repeats=args.repeats,
    )
    feat_csv = os.path.join(output_dir, "results_feature_importance.csv")
    df_feat.to_csv(feat_csv, index=False)

    print("[7/8] Testy statystyczne (Wilcoxon)...")
    df_stats = ExperimentRunner.compute_statistical_tests(
        df_missing=df_missing,
        df_noise=df_noise,
        df_outliers=df_outliers,
        df_compound=df_compound,
    )
    stats_csv = os.path.join(output_dir, "results_statistical_tests.csv")
    df_stats.to_csv(stats_csv, index=False)

    print("[8/8] Zapisywanie wykresów PNG...")
    visualizer = ExperimentVisualizer(output_dir=os.path.join(output_dir, "plots"))
    p1 = visualizer.plot_missing_data_curves(df_missing, metric="AUC_ROC")
    p2 = visualizer.plot_missing_data_curves(df_missing, metric="F1_Score")
    p3 = visualizer.plot_noise_sensitivity(df_noise)
    p4 = visualizer.plot_outliers_impact(df_outliers)
    p5 = visualizer.plot_heatmap_summary(df_missing, mechanism="MAR")
    p6 = visualizer.plot_compound_degradation(df_compound)
    p7 = visualizer.plot_feature_importance_drift(df_feat)

    print("\nGotowe. Zapisane pliki CSV i wykresy PNG:")
    for path in [missing_csv, noise_csv, outliers_csv, compound_csv, feat_csv, stats_csv, p1, p2, p3, p4, p5, p6, p7]:
        print(f" -> {path}")


if __name__ == "__main__":
    main()
