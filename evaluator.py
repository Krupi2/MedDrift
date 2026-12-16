from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from degradation import DataDegradator
from pipelines import build_ml_pipeline


class ExperimentRunner:
    def __init__(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        numerical_cols: List[str],
        condition_col: str = "Age",
        random_state: int = 42,
        cv_splits: Optional[
            List[Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], str]]
        ] = None,
    ):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.numerical_cols = numerical_cols
        self.condition_col = (
            condition_col
            if condition_col in X_train.columns
            else (numerical_cols[0] if numerical_cols else X_train.columns[0])
        )
        self.base_seed = random_state
        self.cv_splits = cv_splits

    def _get_split(
        self, rep: int
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], str]:
        if self.cv_splits:
            return self.cv_splits[rep % len(self.cv_splits)]
        return (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
            self.numerical_cols,
            self.condition_col,
        )

    @staticmethod
    def evaluate_predictions(
        y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
    ) -> Dict[str, float]:
        """Oblicza metryki klasyfikacji i Brier Score dla zadań binarnych oraz wieloklasowych."""
        n_classes = len(np.unique(y_true))
        avg_mode = "binary" if n_classes == 2 else "weighted"

        try:
            if n_classes == 2 and y_prob.ndim == 2 and y_prob.shape[1] >= 2:
                auc = float(roc_auc_score(y_true, y_prob[:, 1]))
            elif n_classes > 2 and y_prob.ndim == 2:
                auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
            else:
                auc = float("nan")
        except ValueError:
            auc = float("nan")

        try:
            if n_classes == 2 and y_prob.ndim == 2 and y_prob.shape[1] >= 2:
                brier = float(brier_score_loss(y_true, y_prob[:, 1]))
            elif n_classes > 2 and y_prob.ndim == 2:
                y_arr = np.asarray(y_true, dtype=int)
                y_oh = np.eye(y_prob.shape[1])[y_arr]
                brier = float(np.mean(np.sum((y_oh - y_prob) ** 2, axis=1)))
            else:
                brier = float("nan")
        except Exception:
            brier = float("nan")

        return {
            "Accuracy": float(accuracy_score(y_true, y_pred)),
            "Precision": float(precision_score(y_true, y_pred, average=avg_mode, zero_division=0)),
            "Recall": float(recall_score(y_true, y_pred, average=avg_mode, zero_division=0)),
            "F1_Score": float(f1_score(y_true, y_pred, average=avg_mode, zero_division=0)),
            "AUC_ROC": auc,
            "Brier_Score": brier,
        }

    @staticmethod
    def evaluate_degenerate_listwise(y_true: pd.Series) -> Dict[str, float]:
        """Zwraca metryki dla zdegenerowanego wariantu bez wystarczającej liczby pełnych rekordów."""
        n_classes = max(2, len(np.unique(y_true)))
        y_pred = np.zeros(len(y_true), dtype=int)
        y_prob = np.full((len(y_true), n_classes), 1.0 / n_classes, dtype=float)
        return ExperimentRunner.evaluate_predictions(y_true, y_pred, y_prob)

    def run_missing_data_experiments(
        self,
        degradation_levels: Optional[List[float]] = None,
        mechanisms: Optional[List[str]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if degradation_levels is None:
            degradation_levels = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
        if mechanisms is None:
            mechanisms = ["MCAR", "MAR", "MNAR"]

        results = []

        model_configs = [
            ("RandomForest", "listwise", "RF + Usuwanie braków (Listwise)"),
            ("RandomForest", "mean", "RF + Średnia"),
            ("RandomForest", "median", "RF + Mediana"),
            ("RandomForest", "knn", "RF + KNN Imputer"),
            ("XGBoost", "listwise", "XGBoost + Usuwanie braków (Listwise)"),
            ("XGBoost", "mean", "XGBoost + Średnia"),
            ("XGBoost", "median", "XGBoost + Mediana"),
            ("XGBoost", "knn", "XGBoost + KNN Imputer"),
            ("XGBoost", "native", "XGBoost (Natywny / Sparsity-aware)"),
        ]

        baseline_cache: Dict[Tuple[int, str, str], Dict[str, float]] = {}

        for mechanism in mechanisms:
            for rate in degradation_levels:
                for rep in range(n_repeats):
                    X_tr, X_te, y_tr, y_te, num_cols, cond_col = self._get_split(rep)
                    all_cols = list(X_tr.columns)
                    seed = self.base_seed + rep * 100
                    degradator = DataDegradator(random_state=seed)

                    if rate == 0.0:
                        X_tr_deg = X_tr.copy()
                        X_te_deg = X_te.copy()
                    elif mechanism == "MCAR":
                        X_tr_deg = degradator.inject_mcar(X_tr, rate, all_cols)
                        X_te_deg = degradator.inject_mcar(X_te, rate, all_cols)
                    elif mechanism == "MAR":
                        ref_thresh = float(X_tr[cond_col].quantile(0.6))
                        X_tr_deg = degradator.inject_mar(
                            X_tr, rate, cond_col, all_cols, reference_threshold=ref_thresh
                        )
                        X_te_deg = degradator.inject_mar(
                            X_te, rate, cond_col, all_cols, reference_threshold=ref_thresh
                        )
                    elif mechanism == "MNAR":
                        mnar_cutoffs = {
                            c: float(X_tr[c].quantile(1.0 - rate))
                            for c in num_cols
                            if c in X_tr.columns
                        }
                        X_tr_deg = degradator.inject_mnar(
                            X_tr, rate, all_cols, reference_cutoffs=mnar_cutoffs
                        )
                        X_te_deg = degradator.inject_mnar(
                            X_te, rate, all_cols, reference_cutoffs=mnar_cutoffs
                        )
                    else:
                        raise ValueError(f"Nieznany mechanizm: {mechanism}")

                    actual_missing = float(X_tr_deg[all_cols].isna().mean().mean()) if all_cols else 0.0

                    for model_name, imp_strategy, label in model_configs:
                        if rate == 0.0 and (rep, model_name, imp_strategy) in baseline_cache:
                            cached = baseline_cache[(rep, model_name, imp_strategy)]
                            results.append({
                                "Experiment": "Missing_Data",
                                "Mechanism": mechanism,
                                "Degradation_Level": rate,
                                "Actual_Missing_Rate": actual_missing,
                                "Train_Retention": cached["Train_Retention"],
                                "Listwise_Fallback": cached["Listwise_Fallback"],
                                "Repeat": rep,
                                "Model": model_name,
                                "Imputation": imp_strategy,
                                "Configuration": label,
                                **{k: cached[k] for k in ["Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC", "Brier_Score"]},
                            })
                            continue

                        train_retention = 1.0
                        listwise_fallback = False
                        if imp_strategy == "listwise":
                            complete_mask = ~X_tr_deg.isna().any(axis=1)
                            train_retention = float(complete_mask.mean())
                            if int(complete_mask.sum()) < 10 or int(y_tr[complete_mask].nunique()) < 2:
                                listwise_fallback = True
                                metrics = self.evaluate_degenerate_listwise(y_te)
                            else:
                                pipe = build_ml_pipeline(
                                    model_name=model_name,
                                    imputation_strategy="listwise",
                                    random_state=seed,
                                )
                                pipe.fit(X_tr_deg[complete_mask], y_tr[complete_mask])
                                y_pred = pipe.predict(X_te_deg)
                                y_prob = pipe.predict_proba(X_te_deg)
                                metrics = self.evaluate_predictions(y_te, y_pred, y_prob)
                        else:
                            pipe = build_ml_pipeline(
                                model_name=model_name,
                                imputation_strategy=imp_strategy,
                                random_state=seed,
                            )
                            pipe.fit(X_tr_deg, y_tr)
                            y_pred = pipe.predict(X_te_deg)
                            y_prob = pipe.predict_proba(X_te_deg)
                            metrics = self.evaluate_predictions(y_te, y_pred, y_prob)

                        if rate == 0.0:
                            baseline_cache[(rep, model_name, imp_strategy)] = {
                                "Train_Retention": train_retention,
                                "Listwise_Fallback": listwise_fallback,
                                **metrics,
                            }

                        results.append({
                            "Experiment": "Missing_Data",
                            "Mechanism": mechanism,
                            "Degradation_Level": rate,
                            "Actual_Missing_Rate": actual_missing,
                            "Train_Retention": train_retention,
                            "Listwise_Fallback": listwise_fallback,
                            "Repeat": rep,
                            "Model": model_name,
                            "Imputation": imp_strategy,
                            "Configuration": label,
                            **metrics,
                        })

        return pd.DataFrame(results)

    def run_noise_experiments(
        self,
        noise_levels: Optional[List[float]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if noise_levels is None:
            noise_levels = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]

        results = []

        for noise_sigma in noise_levels:
            for rep in range(n_repeats):
                X_tr, X_te, y_tr, y_te, num_cols, cond_col = self._get_split(rep)
                seed = self.base_seed + rep * 100
                degradator = DataDegradator(random_state=seed)
                ref_stats = DataDegradator.compute_reference_stats(X_tr, num_cols, cond_col)

                X_tr_noisy = degradator.inject_gaussian_noise(
                    X_tr, noise_sigma, num_cols, reference_stds=ref_stats["stds"]
                )
                X_te_noisy = degradator.inject_gaussian_noise(
                    X_te, noise_sigma, num_cols, reference_stds=ref_stats["stds"]
                )

                for model_name in ["RandomForest", "XGBoost"]:
                    pipe = build_ml_pipeline(
                        model_name=model_name,
                        imputation_strategy="median",
                        random_state=seed,
                    )
                    pipe.fit(X_tr_noisy, y_tr)
                    y_pred = pipe.predict(X_te_noisy)
                    y_prob = pipe.predict_proba(X_te_noisy)

                    metrics = self.evaluate_predictions(y_te, y_pred, y_prob)
                    results.append({
                        "Experiment": "Gaussian_Noise",
                        "Noise_Sigma": noise_sigma,
                        "Repeat": rep,
                        "Model": model_name,
                        **metrics,
                    })

        return pd.DataFrame(results)

    def run_outlier_experiments(
        self,
        outlier_rates: Optional[List[float]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if outlier_rates is None:
            outlier_rates = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]

        results = []

        for rate in outlier_rates:
            for rep in range(n_repeats):
                X_tr, X_te, y_tr, y_te, num_cols, cond_col = self._get_split(rep)
                seed = self.base_seed + rep * 100
                degradator = DataDegradator(random_state=seed)
                ref_stats = DataDegradator.compute_reference_stats(X_tr, num_cols, cond_col)

                X_tr_out = degradator.inject_outliers(
                    X_tr, rate, num_cols, multiplier=6.0
                )
                X_te_out = degradator.inject_outliers(
                    X_te, rate, num_cols, multiplier=6.0, reference_stats=ref_stats["outlier_stats"]
                )

                for model_name in ["RandomForest", "XGBoost"]:
                    for winsorize in [False, True]:
                        label = f"{model_name} + {'Winsoryzacja' if winsorize else 'Brak filtracji'}"
                        pipe = build_ml_pipeline(
                            model_name=model_name,
                            imputation_strategy="median",
                            apply_winsorization=winsorize,
                            random_state=seed,
                        )
                        pipe.fit(X_tr_out, y_tr)
                        y_pred = pipe.predict(X_te_out)
                        y_prob = pipe.predict_proba(X_te_out)

                        metrics = self.evaluate_predictions(y_te, y_pred, y_prob)
                        results.append({
                            "Experiment": "Outliers",
                            "Outlier_Rate": rate,
                            "Repeat": rep,
                            "Model": model_name,
                            "Winsorization": winsorize,
                            "Configuration": label,
                            **metrics,
                        })

        return pd.DataFrame(results)

    def run_compound_degradation_experiments(
        self,
        severity_levels: Optional[List[float]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if severity_levels is None:
            severity_levels = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]

        results = []

        configs = [
            ("RandomForest", "median", False, "RF + Mediana (Bez filtracji)"),
            ("RandomForest", "knn", True, "RF + Winsoryzacja + KNN"),
            ("XGBoost", "median", False, "XGBoost + Mediana (Bez filtracji)"),
            ("XGBoost", "knn", True, "XGBoost + Winsoryzacja + KNN"),
            ("XGBoost", "native", True, "XGBoost + Winsoryzacja + Natywny"),
        ]

        for sev in severity_levels:
            for rep in range(n_repeats):
                X_tr, X_te, y_tr, y_te, num_cols, cond_col = self._get_split(rep)
                all_cols = list(X_tr.columns)
                seed = self.base_seed + rep * 100
                degradator = DataDegradator(random_state=seed)
                ref_stats = DataDegradator.compute_reference_stats(X_tr, num_cols, cond_col)

                X_tr_comp = degradator.inject_compound_degradation(
                    X_tr,
                    sev,
                    num_cols,
                    condition_col=cond_col,
                    include_outliers=True,
                    reference_stds=ref_stats["stds"],
                    reference_threshold=ref_stats["mar_threshold"],
                    mar_cols=all_cols,
                    reference_outlier_stats=ref_stats["outlier_stats"],
                )
                X_te_comp = degradator.inject_compound_degradation(
                    X_te,
                    sev,
                    num_cols,
                    condition_col=cond_col,
                    include_outliers=True,
                    reference_stds=ref_stats["stds"],
                    reference_threshold=ref_stats["mar_threshold"],
                    mar_cols=all_cols,
                    reference_outlier_stats=ref_stats["outlier_stats"],
                )

                for model_name, imp_strategy, winsorize, label in configs:
                    pipe = build_ml_pipeline(
                        model_name=model_name,
                        imputation_strategy=imp_strategy,
                        apply_winsorization=winsorize,
                        random_state=seed,
                    )
                    pipe.fit(X_tr_comp, y_tr)
                    y_pred = pipe.predict(X_te_comp)
                    y_prob = pipe.predict_proba(X_te_comp)

                    metrics = self.evaluate_predictions(y_te, y_pred, y_prob)
                    results.append({
                        "Experiment": "Compound_Degradation",
                        "Severity_Level": sev,
                        "Repeat": rep,
                        "Model": model_name,
                        "Imputation": imp_strategy,
                        "Winsorization": winsorize,
                        "Configuration": label,
                        **metrics,
                    })

        return pd.DataFrame(results)

    def run_feature_importance_drift(
        self,
        degradation_levels: Optional[List[float]] = None,
        n_repeats: int = 5,
    ) -> pd.DataFrame:
        if degradation_levels is None:
            degradation_levels = [0.0, 0.15, 0.30, 0.45]

        results = []

        for sev in degradation_levels:
            for rep in range(n_repeats):
                X_tr, _, y_tr, _, num_cols, cond_col = self._get_split(rep)
                feature_names = list(X_tr.columns)
                seed = self.base_seed + rep * 100
                degradator = DataDegradator(random_state=seed)
                ref_stats = DataDegradator.compute_reference_stats(X_tr, num_cols, cond_col)

                X_tr_deg = degradator.inject_compound_degradation(
                    X_tr,
                    sev,
                    num_cols,
                    condition_col=cond_col,
                    include_outliers=True,
                    reference_stds=ref_stats["stds"],
                    reference_threshold=ref_stats["mar_threshold"],
                    mar_cols=num_cols,
                )

                for model_name, imp_strategy in [("RandomForest", "knn"), ("XGBoost", "native")]:
                    pipe = build_ml_pipeline(
                        model_name=model_name,
                        imputation_strategy=imp_strategy,
                        apply_winsorization=True,
                        random_state=seed,
                    )
                    pipe.fit(X_tr_deg, y_tr)
                    clf = pipe.named_steps["classifier"]
                    importances = clf.feature_importances_
                    if importances.sum() > 0:
                        importances = importances / importances.sum()

                    for feat, imp_val in zip(feature_names, importances):
                        is_degraded_col = feat in num_cols
                        results.append({
                            "Degradation_Level": sev,
                            "Repeat": rep,
                            "Model": model_name,
                            "Feature": feat,
                            "Feature_Type": "Ciągła (Degradowana)" if is_degraded_col else "Kategoryczna/Binarna",
                            "Importance": float(imp_val),
                        })

        return pd.DataFrame(results)

    @staticmethod
    def _paired_wilcoxon(
        df_sub: pd.DataFrame,
        group_col: str,
        val_a: str,
        val_b: str,
        metric: str,
    ) -> Optional[Dict[str, object]]:
        sub_a = df_sub[df_sub[group_col] == val_a][["Repeat", metric]].dropna()
        sub_b = df_sub[df_sub[group_col] == val_b][["Repeat", metric]].dropna()
        merged = pd.merge(sub_a, sub_b, on="Repeat", suffixes=("_a", "_b"))
        if len(merged) < 2:
            return None

        a = merged[f"{metric}_a"].to_numpy(dtype=float)
        b = merged[f"{metric}_b"].to_numpy(dtype=float)
        diff = a - b

        if np.allclose(diff, 0.0):
            stat, p_val = 0.0, 1.0
        else:
            try:
                res = wilcoxon(a, b, zero_method="wilcox")
                stat, p_val = float(res.statistic), float(res.pvalue)
            except ValueError:
                stat, p_val = float("nan"), 1.0

        return {
            "Config_A": val_a,
            "Config_B": val_b,
            "Metric": metric,
            "Mean_A": float(np.mean(a)),
            "SD_A": float(np.std(a, ddof=1)),
            "Mean_B": float(np.mean(b)),
            "SD_B": float(np.std(b, ddof=1)),
            "Diff_A_minus_B": float(np.mean(diff)),
            "N_Pairs": int(len(merged)),
            "Wilcoxon_Stat": stat,
            "P_Value": p_val,
            "Significant_005": bool(p_val < 0.05) if not np.isnan(p_val) else False,
        }

    @staticmethod
    def compute_statistical_tests(
        df_missing: pd.DataFrame,
        df_noise: pd.DataFrame,
        df_outliers: pd.DataFrame,
        df_compound: pd.DataFrame,
    ) -> pd.DataFrame:
        """Wykonuje sparowane testy Wilcoxona dla głównych porównań w eksperymentach."""
        rows = []
        metrics = ["AUC_ROC", "F1_Score", "Brier_Score"]

        if not df_missing.empty:
            missing_pairs = [
                ("XGBoost (Natywny / Sparsity-aware)", "RF + Mediana", [0.30, 0.50]),
                ("XGBoost (Natywny / Sparsity-aware)", "RF + KNN Imputer", [0.30, 0.50]),
                ("XGBoost + Mediana", "XGBoost + KNN Imputer", [0.30, 0.50]),
                ("RF + Mediana", "RF + Usuwanie braków (Listwise)", [0.05, 0.10, 0.20, 0.30, 0.50]),
                ("XGBoost (Natywny / Sparsity-aware)", "XGBoost + Usuwanie braków (Listwise)", [0.05, 0.10, 0.20, 0.30, 0.50]),
            ]
            for mech in df_missing["Mechanism"].unique():
                for cfg_a, cfg_b, levels in missing_pairs:
                    for lvl in levels:
                        sub = df_missing[
                            (df_missing["Mechanism"] == mech)
                            & (np.isclose(df_missing["Degradation_Level"], lvl))
                        ]
                        if sub.empty:
                            continue
                        for m in metrics:
                            res = ExperimentRunner._paired_wilcoxon(sub, "Configuration", cfg_a, cfg_b, m)
                            if res:
                                rows.append({"Scenario": f"Missing_{mech}", "Level": f"{int(lvl * 100)}%", **res})

        if not df_noise.empty:
            for sigma in [0.5, 1.0, 1.5]:
                sub = df_noise[np.isclose(df_noise["Noise_Sigma"], sigma)]
                if sub.empty:
                    continue
                for m in metrics:
                    res = ExperimentRunner._paired_wilcoxon(sub, "Model", "RandomForest", "XGBoost", m)
                    if res:
                        rows.append({"Scenario": "Gaussian_Noise", "Level": f"sigma={sigma}", **res})

        if not df_outliers.empty:
            for rate in [0.10, 0.20]:
                sub = df_outliers[np.isclose(df_outliers["Outlier_Rate"], rate)]
                if sub.empty:
                    continue
                for model_name in ["RandomForest", "XGBoost"]:
                    for m in metrics:
                        res = ExperimentRunner._paired_wilcoxon(
                            sub,
                            "Configuration",
                            f"{model_name} + Winsoryzacja",
                            f"{model_name} + Brak filtracji",
                            m,
                        )
                        if res:
                            rows.append({"Scenario": "Outliers", "Level": f"{int(rate * 100)}%", **res})

        if not df_compound.empty:
            for sev in [0.30, 0.50]:
                sub = df_compound[np.isclose(df_compound["Severity_Level"], sev)]
                if sub.empty:
                    continue
                for cfg_a, cfg_b in [
                    ("RF + Winsoryzacja + KNN", "RF + Mediana (Bez filtracji)"),
                    ("XGBoost + Winsoryzacja + Natywny", "RF + Mediana (Bez filtracji)"),
                ]:
                    for m in metrics:
                        res = ExperimentRunner._paired_wilcoxon(sub, "Configuration", cfg_a, cfg_b, m)
                        if res:
                            rows.append({"Scenario": "Compound_Degradation", "Level": f"{int(sev * 100)}%", **res})

        return pd.DataFrame(rows)
