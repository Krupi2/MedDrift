import os
import tempfile
import unittest
import numpy as np
import pandas as pd

from data_loader import ClinicalDataLoader
from degradation import DataDegradator
from pipelines import Winsorizer, build_ml_pipeline
from evaluator import ExperimentRunner
from visualization import ExperimentVisualizer


class TestDataLoaderLeakageAndTypes(unittest.TestCase):
    def test_no_target_leakage_in_heart_loader(self):
        loader = ClinicalDataLoader(random_state=42)
        df = loader.load_heart_failure_csv(zero_handling="train_median")
        # Zera w Cholesterol powinny zamienić się na NaN przed podziałem (bez imputacji per klasa)
        self.assertGreater(df["Cholesterol"].isna().sum(), 0)

        X_tr, X_te, y_tr, y_te = loader.split_data(df, test_size=0.2)
        self.assertEqual(X_tr.isna().sum().sum(), 0)
        self.assertEqual(X_te.isna().sum().sum(), 0)
        # Uzupełnione wartości w X_tr i X_te muszą dzielić medianę ze zbioru treningowego, niezależną od y
        self.assertNotIn(231.5, X_te["Cholesterol"].values)

    def test_cv_splits_no_leakage(self):
        loader = ClinicalDataLoader(random_state=42)
        df = loader.load_heart_failure_csv(zero_handling="train_median")
        splits = loader.create_cv_splits(df, n_splits=5)
        self.assertEqual(len(splits), 5)
        for X_tr, X_te, y_tr, y_te, num_cols, cond_col in splits:
            self.assertEqual(list(X_tr.columns), list(X_te.columns))
            self.assertEqual(X_tr.isna().sum().sum(), 0)
            self.assertEqual(X_te.isna().sum().sum(), 0)
            self.assertIn(cond_col, X_tr.columns)

    def test_na_markers_and_id_code_classification(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "sample.csv")
            pd.DataFrame({
                "admission_type_id": [1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
                "lab_val": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0],
                "diag_code": ["?", "A", "B", "?", "A", "B", "?", "A", "B", "?", "A", "B"],
                "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            }).to_csv(csv_path, index=False)

            loader = ClinicalDataLoader(random_state=42)
            df = loader.load_any_csv(csv_path, target_col="target")
            self.assertIn("admission_type_id", loader.categorical_cols)
            self.assertNotIn("admission_type_id", loader.numerical_cols)
            self.assertGreater(df["diag_code"].isna().sum(), 0)


class TestDegradatorAndWinsorizer(unittest.TestCase):
    def setUp(self):
        loader = ClinicalDataLoader(random_state=42)
        df = loader.load_heart_failure_csv(zero_handling="train_median")
        self.X_tr, self.X_te, self.y_tr, self.y_te = loader.split_data(df)
        self.num_cols = loader.numerical_cols

    def test_independent_rng_across_train_and_test(self):
        deg = DataDegradator(random_state=42)
        x_tr_mcar = deg.inject_mcar(self.X_tr, 0.30, self.num_cols)
        x_te_mcar = deg.inject_mcar(self.X_te, 0.30, self.num_cols)
        same = np.array_equal(
            x_tr_mcar[self.num_cols].isna().to_numpy()[: len(self.X_te)],
            x_te_mcar[self.num_cols].isna().to_numpy(),
        )
        self.assertFalse(same)

    def test_compound_noise_uses_clean_std(self):
        deg = DataDegradator(random_state=42)
        clean_stds = {c: float(self.X_tr[c].std()) for c in self.num_cols}
        # Przy ustalonym reference_stds z X_tr outliery nie powinny zawyżać skali szumu
        x_comp = deg.inject_compound_degradation(
            self.X_tr,
            severity_level=0.50,
            numerical_cols=self.num_cols,
            condition_col="Age",
            include_outliers=True,
            reference_stds=clean_stds,
        )
        self.assertEqual(x_comp.shape, self.X_tr.shape)

    def test_winsorizer_iqr_clips_at_high_outlier_rates_and_preserves_binary(self):
        deg = DataDegradator(random_state=42)
        for rate in [0.10, 0.20]:
            x_out = deg.inject_outliers(self.X_tr, rate, self.num_cols, multiplier=6.0)
            w = Winsorizer(method="iqr", iqr_factor=1.5).fit(x_out)
            x_w = w.transform(x_out)
            clipped_cells = int(np.sum(~np.isclose(x_out[self.num_cols].to_numpy(), x_w[:, : len(self.num_cols)])))
            self.assertGreater(clipped_cells, 0, f"Winsorizer powinien przycinać anomalie dla rate={rate}")

            # Kolumny binarne (OHE) muszą zachować nieograniczone progi [-inf, +inf]
            for j, col in enumerate(self.X_tr.columns):
                if col not in self.num_cols:
                    self.assertEqual(w.lower_bounds_[j], -np.inf)
                    self.assertEqual(w.upper_bounds_[j], np.inf)


class TestRunnerAndVisualizer(unittest.TestCase):
    def test_runner_listwise_brier_and_wilcoxon(self):
        loader = ClinicalDataLoader(random_state=42)
        df = loader.load_heart_failure_csv(zero_handling="train_median")
        cv_splits = loader.create_cv_splits(df, n_splits=2)
        X_tr, X_te, y_tr, y_te, num_cols, cond_col = cv_splits[0]

        runner = ExperimentRunner(
            X_tr, X_te, y_tr, y_te, num_cols, condition_col=cond_col, random_state=42, cv_splits=cv_splits
        )
        df_miss = runner.run_missing_data_experiments(
            degradation_levels=[0.0, 0.10, 0.30], mechanisms=["MCAR", "MAR"], n_repeats=2
        )
        self.assertIn("Brier_Score", df_miss.columns)
        self.assertIn("RF + Usuwanie braków (Listwise)", df_miss["Configuration"].values)
        self.assertIn("RF + Średnia", df_miss["Configuration"].values)

        df_noise = runner.run_noise_experiments(noise_levels=[0.0, 0.5], n_repeats=2)
        df_out = runner.run_outlier_experiments(outlier_rates=[0.0, 0.10], n_repeats=2)
        df_comp = runner.run_compound_degradation_experiments(severity_levels=[0.0, 0.30], n_repeats=2)
        df_feat = runner.run_feature_importance_drift(degradation_levels=[0.0, 0.30], n_repeats=2)

        df_stats = ExperimentRunner.compute_statistical_tests(df_miss, df_noise, df_out, df_comp)
        self.assertFalse(df_stats.empty)
        self.assertIn("P_Value", df_stats.columns)

        with tempfile.TemporaryDirectory() as tmpdir:
            vis = ExperimentVisualizer(output_dir=tmpdir)
            paths = [
                vis.plot_missing_data_curves(df_miss, metric="AUC_ROC"),
                vis.plot_missing_data_curves(df_miss, metric="F1_Score"),
                vis.plot_noise_sensitivity(df_noise),
                vis.plot_outliers_impact(df_out),
                vis.plot_heatmap_summary(df_miss, mechanism="MAR"),
                vis.plot_compound_degradation(df_comp),
                vis.plot_feature_importance_drift(df_feat),
            ]
            for p in paths:
                self.assertTrue(os.path.exists(p), f"Brak wygenerowanego wykresu: {p}")

    def test_listwise_30_and_50_no_nan_and_wilcoxon(self):
        loader = ClinicalDataLoader(random_state=42)
        df = loader.load_heart_failure_csv(zero_handling="train_median")
        cv_splits = loader.create_cv_splits(df, n_splits=2)
        X_tr, X_te, y_tr, y_te, num_cols, cond_col = cv_splits[0]

        runner = ExperimentRunner(
            X_tr, X_te, y_tr, y_te, num_cols, condition_col=cond_col, random_state=42, cv_splits=cv_splits
        )
        df_miss = runner.run_missing_data_experiments(
            degradation_levels=[0.0, 0.30, 0.50], mechanisms=["MCAR", "MAR", "MNAR"], n_repeats=2
        )
        self.assertIn("Listwise_Fallback", df_miss.columns)
        metric_cols = ["Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC", "Brier_Score"]
        self.assertEqual(int(df_miss[metric_cols].isna().sum().sum()), 0)

        lw50 = df_miss[
            (df_miss["Imputation"] == "listwise")
            & (df_miss["Mechanism"].isin(["MCAR", "MNAR"]))
            & (df_miss["Degradation_Level"] == 0.50)
        ]
        self.assertFalse(lw50.empty)
        self.assertTrue(lw50["Listwise_Fallback"].all())
        self.assertTrue((lw50["AUC_ROC"] == 0.5).all())
        self.assertTrue((lw50["F1_Score"] == 0.0).all())
        self.assertTrue((lw50["Brier_Score"] == 0.25).all())

        df_stats = ExperimentRunner.compute_statistical_tests(
            df_miss, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        )
        for mech in ["MCAR", "MAR", "MNAR"]:
            for lvl in ["30%", "50%"]:
                sub = df_stats[
                    (df_stats["Scenario"] == f"Missing_{mech}")
                    & (df_stats["Level"] == lvl)
                    & (df_stats["Config_B"].str.contains("Listwise", na=False))
                ]
                self.assertFalse(sub.empty, f"Brak testu Wilcoxona dla Listwise w {mech} {lvl}")


if __name__ == "__main__":
    unittest.main()
