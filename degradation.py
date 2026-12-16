from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


class DataDegradator:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.rng = np.random.default_rng(self.random_state)

    @staticmethod
    def compute_reference_stats(
        X: pd.DataFrame,
        numerical_cols: List[str],
        condition_col: str,
        threshold_quantile: float = 0.6,
    ) -> Dict[str, object]:
        """Oblicza statystyki referencyjne na zbiorze treningowym do spójnej degradacji zbioru testowego."""
        stds = {
            c: (float(X[c].std()) if pd.notna(X[c].std()) else 0.0)
            for c in numerical_cols
            if c in X.columns
        }
        cond = condition_col if condition_col in X.columns else (numerical_cols[0] if numerical_cols else X.columns[0])
        mar_threshold = float(X[cond].quantile(threshold_quantile))
        outlier_stats = {
            c: (
                float(X[c].mean()) if pd.notna(X[c].mean()) else 0.0,
                float(X[c].std()) if pd.notna(X[c].std()) else 0.0,
            )
            for c in numerical_cols
            if c in X.columns
        }
        return {
            "stds": stds,
            "mar_threshold": mar_threshold,
            "outlier_stats": outlier_stats,
        }

    def inject_mcar(
        self,
        X: pd.DataFrame,
        missing_rate: float,
        target_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Usuwa losowe wartości (MCAR) z rozkładu jednostajnego niezależnie od innych cech."""
        if missing_rate <= 0.0:
            return X.copy()

        X_deg = X.copy()
        cols = target_cols if target_cols is not None else list(X_deg.columns)
        X_deg[cols] = X_deg[cols].astype(float)

        mask = self.rng.random((len(X_deg), len(cols))) < missing_rate
        X_deg[cols] = X_deg[cols].mask(mask, np.nan)
        return X_deg

    def inject_mar(
        self,
        X: pd.DataFrame,
        missing_rate: float,
        condition_col: str = "Age",
        target_cols: Optional[List[str]] = None,
        threshold_quantile: float = 0.6,
        reference_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Wstrzykuje braki zależne od innej obserwowanej kolumny (MAR)."""
        if missing_rate <= 0.0:
            return X.copy()

        X_deg = X.copy()

        if condition_col not in X_deg.columns:
            condition_col = X_deg.columns[0]

        cols = [
            c for c in (target_cols if target_cols is not None else list(X_deg.columns))
            if c != condition_col
        ]
        # Fallback dla zbiorów z jedną cechą ciągłą
        if not cols:
            cols = [c for c in X_deg.columns if c != condition_col] or list(X_deg.columns)

        threshold_val = (
            reference_threshold
            if reference_threshold is not None
            else float(X_deg[condition_col].quantile(threshold_quantile))
        )
        high_risk_group = (X_deg[condition_col] >= threshold_val).to_numpy()

        weights = np.where(high_risk_group, 4.0, 1.0)
        weights_mean = float(weights.mean()) if len(weights) > 0 else 1.0
        probs = weights / weights_mean * missing_rate
        probs = np.clip(probs, 0.0, 0.95)

        for col in cols:
            X_deg[col] = X_deg[col].astype(float)
            col_mask = self.rng.random(len(X_deg)) < probs
            X_deg.loc[col_mask, col] = np.nan

        return X_deg

    def inject_mnar(
        self,
        X: pd.DataFrame,
        missing_rate: float,
        target_cols: Optional[List[str]] = None,
        tail: str = "upper",
        reference_cutoffs: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Wstrzykuje braki zależne od samej ukrytej wartości (MNAR, skrajne percentyle)."""
        if missing_rate <= 0.0:
            return X.copy()

        X_deg = X.copy()
        cols = target_cols if target_cols is not None else list(X_deg.columns)

        for col in cols:
            X_deg[col] = X_deg[col].astype(float)
            series = X_deg[col]
            if series.nunique(dropna=True) <= 2:
                weights = np.where(series == 1.0, 3.0, 1.0)
                weights_mean = float(weights.mean()) if len(weights) > 0 else 1.0
                probs = np.clip(weights / weights_mean * missing_rate, 0.0, 0.95)
                drop_mask = self.rng.random(len(X_deg)) < probs
            else:
                if reference_cutoffs is not None and col in reference_cutoffs:
                    cutoff = reference_cutoffs[col]
                else:
                    cutoff = float(series.quantile(1.0 - missing_rate) if tail == "upper" else series.quantile(missing_rate))

                if tail == "upper":
                    extreme_mask = series >= cutoff
                else:
                    extreme_mask = series <= cutoff

                prob_vec = np.where(extreme_mask, 0.85, missing_rate * 0.15)
                drop_mask = self.rng.random(len(X_deg)) < prob_vec

            X_deg.loc[drop_mask, col] = np.nan

        return X_deg

    def inject_gaussian_noise(
        self,
        X: pd.DataFrame,
        noise_intensity: float,
        numerical_cols: List[str],
        reference_stds: Optional[Dict[str, float]] = None,
    ) -> pd.DataFrame:
        """Dodaje szum Gaussowski N(0, (noise_intensity * std)^2) do cech ciągłych."""
        if noise_intensity <= 0.0:
            return X.copy()

        X_noisy = X.copy()

        for col in numerical_cols:
            if col in X_noisy.columns:
                if reference_stds is not None and col in reference_stds:
                    col_std = reference_stds[col]
                else:
                    col_std = float(X_noisy[col].std())
                if pd.isna(col_std) or col_std <= 0.0:
                    continue
                noise = self.rng.normal(loc=0.0, scale=noise_intensity * col_std, size=len(X_noisy))
                X_noisy[col] = X_noisy[col] + noise

        return X_noisy

    def inject_outliers(
        self,
        X: pd.DataFrame,
        outlier_rate: float,
        numerical_cols: List[str],
        multiplier: float = 6.0,
        reference_stats: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> pd.DataFrame:
        """Zastępuje losowe komórki wartościami odstającymi (mean +/- multiplier * std)."""
        if outlier_rate <= 0.0:
            return X.copy()

        X_out = X.copy()

        for col in numerical_cols:
            if col in X_out.columns:
                X_out[col] = X_out[col].astype(float)
                mask = self.rng.random(len(X_out)) < outlier_rate
                if not mask.any():
                    continue
                signs = self.rng.choice([-1.0, 1.0], size=int(mask.sum()))
                if reference_stats is not None and col in reference_stats:
                    col_mean, col_std = reference_stats[col]
                else:
                    col_std = float(X_out[col].std())
                    col_mean = float(X_out[col].mean())
                X_out.loc[mask, col] = col_mean + signs * multiplier * col_std

        return X_out

    def inject_compound_degradation(
        self,
        X: pd.DataFrame,
        severity_level: float,
        numerical_cols: List[str],
        condition_col: str = "Age",
        include_outliers: bool = True,
        reference_stds: Optional[Dict[str, float]] = None,
        reference_threshold: Optional[float] = None,
        mar_cols: Optional[List[str]] = None,
        reference_outlier_stats: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> pd.DataFrame:
        """Nakłada łącznie wartości odstające (opcjonalnie), szum Gaussowski i braki MAR."""
        if severity_level <= 0.0:
            return X.copy()

        clean_stds = reference_stds or {
            c: (float(X[c].std()) if pd.notna(X[c].std()) else 0.0)
            for c in numerical_cols
            if c in X.columns
        }

        X_comp = X.copy()
        if include_outliers:
            X_comp = self.inject_outliers(
                X_comp,
                outlier_rate=min(0.20, severity_level * 0.25),
                numerical_cols=numerical_cols,
                multiplier=5.0,
                reference_stats=reference_outlier_stats,
            )

        X_comp = self.inject_gaussian_noise(
            X_comp,
            noise_intensity=severity_level * 1.8,
            numerical_cols=numerical_cols,
            reference_stds=clean_stds,
        )
        X_comp = self.inject_mar(
            X_comp,
            missing_rate=severity_level,
            condition_col=condition_col,
            target_cols=(mar_cols if mar_cols is not None else list(X_comp.columns)),
            reference_threshold=reference_threshold,
        )
        return X_comp
