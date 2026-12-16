from typing import Optional
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


class Winsorizer(BaseEstimator, TransformerMixin):
    """
    Przycina wartości skrajne cech ciągłych regułą IQR (albo kwantylami),
    pomijając kolumny binarne i stałe, żeby nie wyzerować rzadkich kategorii One-Hot.
    """

    def __init__(
        self,
        method: str = "iqr",
        iqr_factor: float = 1.5,
        lower_quantile: float = 0.02,
        upper_quantile: float = 0.98,
    ):
        self.method = method
        self.iqr_factor = iqr_factor
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.lower_bounds_: Optional[np.ndarray] = None
        self.upper_bounds_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        n_cols = X_arr.shape[1]
        lower_bounds = np.full(n_cols, -np.inf, dtype=float)
        upper_bounds = np.full(n_cols, np.inf, dtype=float)

        for j in range(n_cols):
            col = X_arr[:, j]
            finite = col[np.isfinite(col)]
            if len(finite) == 0 or len(np.unique(finite)) <= 2:
                # Pomijamy kolumny binarne i stałe (np. zakodowane przez One-Hot)
                continue

            if self.method == "iqr":
                q1, q3 = np.nanpercentile(finite, [25.0, 75.0])
                iqr = float(q3 - q1)
                if iqr > 0.0:
                    lower_bounds[j] = float(q1 - self.iqr_factor * iqr)
                    upper_bounds[j] = float(q3 + self.iqr_factor * iqr)
                else:
                    lower_bounds[j] = float(np.nanquantile(finite, self.lower_quantile))
                    upper_bounds[j] = float(np.nanquantile(finite, self.upper_quantile))
            elif self.method == "quantile":
                lower_bounds[j] = float(np.nanquantile(finite, self.lower_quantile))
                upper_bounds[j] = float(np.nanquantile(finite, self.upper_quantile))
            else:
                raise ValueError(f"Nieznana metoda winsoryzacji: {self.method}")

        self.lower_bounds_ = lower_bounds
        self.upper_bounds_ = upper_bounds
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)


def build_ml_pipeline(
    model_name: str,
    imputation_strategy: str = "median",
    apply_winsorization: bool = False,
    random_state: int = 42,
) -> Pipeline:
    steps = []

    if apply_winsorization:
        steps.append(("winsorizer", Winsorizer(method="iqr", iqr_factor=1.5)))

    # StandardScaler jest potrzebny tylko przed KNNImputer (odległość Euklidesowa)
    if imputation_strategy == "mean":
        steps.append(("imputer", SimpleImputer(strategy="mean")))
    elif imputation_strategy == "median":
        steps.append(("imputer", SimpleImputer(strategy="median")))
    elif imputation_strategy == "listwise":
        # Wiersze z NaN w X_train usuwamy przed fit(); imputer służy tylko jako fallback przy predict() na X_test.
        steps.append(("imputer", SimpleImputer(strategy="median")))
    elif imputation_strategy == "knn":
        steps.append(("scaler", StandardScaler()))
        steps.append(("imputer", KNNImputer(n_neighbors=5, weights="distance")))
    elif imputation_strategy == "native":
        if model_name != "XGBoost":
            raise ValueError("Strategia 'native' (brak imputacji) działa tylko dla XGBoost.")
    else:
        raise ValueError(f"Nieznana strategia imputacji: {imputation_strategy}")

    if model_name == "RandomForest":
        classifier = RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            min_samples_leaf=5,
            min_samples_split=10,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=1,
        )
    elif model_name == "XGBoost":
        classifier = XGBClassifier(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=5.0,
            reg_alpha=0.5,
            random_state=random_state,
            eval_metric="logloss",
            n_jobs=1,
        )
    else:
        raise ValueError(f"Nieznany model: {model_name}")

    steps.append(("classifier", classifier))
    return Pipeline(steps)
