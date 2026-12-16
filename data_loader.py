"""Wczytywanie i wstępne przetwarzanie zbiorów CSV (detekcja separatora, kodowanie i podział train/test oraz CV)."""

import csv
import os
import shutil
import warnings
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "data", "heart.csv")
DEFAULT_KAGGLEHUB_PATH = DEFAULT_DATASET_PATH

NA_MARKERS = ["?", "NA", "N/A", "null", "NULL", "None", "nan", "NaN", ""]


class ClinicalDataLoader:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.filepath: str = ""
        self.dataset_name: str = "dataset"
        self.raw_columns: List[str] = []
        self.numerical_cols: List[str] = []
        self.categorical_cols: List[str] = []
        self.target_col: str = ""
        self.condition_col: str = ""
        self.class_names: List[str] = []
        self.max_onehot_categories: int = 15

    @staticmethod
    def _sniff_delimiter(filepath: str) -> Optional[str]:
        """Wykrywa separator na podstawie początku pliku, żeby przyspieszyć wczytanie przez silnik C."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                sample = f.read(4096)
            if not sample:
                return None
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            return dialect.delimiter
        except Exception:
            return None

    @staticmethod
    def read_raw_csv_auto(filepath: str) -> pd.DataFrame:
        """Wczytuje plik CSV z automatycznym wykrywaniem separatora i konwersją zapisu dziesiętnego."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Nie znaleziono pliku CSV: {filepath}")

        sep = ClinicalDataLoader._sniff_delimiter(filepath)
        try:
            if sep is not None:
                df = pd.read_csv(
                    filepath,
                    sep=sep,
                    na_values=NA_MARKERS,
                    keep_default_na=True,
                    low_memory=False,
                )
            else:
                df = pd.read_csv(
                    filepath,
                    sep=None,
                    engine="python",
                    na_values=NA_MARKERS,
                    keep_default_na=True,
                )
        except Exception:
            df = pd.read_csv(
                filepath,
                sep=None,
                engine="python",
                na_values=NA_MARKERS,
                keep_default_na=True,
            )

        unnamed = [c for c in df.columns if str(c).startswith("Unnamed:")]
        if unnamed:
            df = df.drop(columns=unnamed)

        # Zamiana liczb zapisanych z przecinkiem dziesiętnym (np. "12,5") na float
        for col in df.columns:
            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
                sample = df[col].dropna().astype(str).str.strip()
                if not sample.empty and sample.str.contains(",", regex=False).any():
                    converted = pd.to_numeric(sample.str.replace(",", ".", regex=False), errors="coerce")
                    if converted.notna().mean() > 0.85:
                        df[col] = pd.to_numeric(
                            df[col].astype(str).str.strip().str.replace(",", ".", regex=False),
                            errors="coerce",
                        )

        return df

    @staticmethod
    def guess_target_column(columns: List[str]) -> str:
        """Dopasowuje kolumnę docelową po typowych nazwach albo zwraca ostatnią kolumnę."""
        known_targets = [
            "heartdisease", "death_event", "outcome", "target", "cardio",
            "class", "label", "diagnosis", "stroke", "diabetes", "status", "y", "species", "readmitted"
        ]
        col_map = {c.lower().strip(): c for c in columns}
        for candidate in known_targets:
            if candidate in col_map:
                return col_map[candidate]
        return columns[-1]

    @staticmethod
    def guess_condition_column(numerical_cols: List[str], all_cols: List[str]) -> str:
        """Wybiera kolumnę warunkującą dla mechanizmu MAR (preferuje wiek lub pierwszą cechę ciągłą)."""
        for c in numerical_cols:
            if "age" in c.lower() or "wiek" in c.lower():
                return c
        if numerical_cols:
            return numerical_cols[0]
        return all_cols[0] if all_cols else ""

    def load_any_csv(
        self,
        filepath: str,
        target_col: Optional[str] = None,
        condition_col: Optional[str] = None,
        zero_handling: str = "train_median",
        max_onehot_categories: int = 15,
    ) -> pd.DataFrame:
        """
        Wczytuje plik CSV i przygotowuje kolumny do podziału. Imputacja oraz One-Hot Encoding
        są wykonywane dopiero w `split_data` / `create_cv_splits`, bez wycieku danych testowych.
        """
        if zero_handling == "median_by_class":
            warnings.warn(
                "Tryb 'median_by_class' powodował wyciek etykiety celu przed podziałem i został zastąpiony przez 'train_median'.",
                UserWarning,
                stacklevel=2,
            )
            zero_handling = "train_median"

        df = self.read_raw_csv_auto(filepath)
        if df.empty or len(df.columns) < 2:
            raise ValueError("Plik CSV musi mieć co najmniej 2 kolumny i nie może być pusty.")

        self.filepath = filepath
        self.dataset_name = os.path.splitext(os.path.basename(filepath))[0]
        self.raw_columns = list(df.columns)
        self.max_onehot_categories = max_onehot_categories

        if target_col is None or target_col not in df.columns:
            self.target_col = self.guess_target_column(self.raw_columns)
        else:
            self.target_col = target_col

        df = df.dropna(subset=[self.target_col]).reset_index(drop=True)

        n_unique_target = df[self.target_col].nunique()
        if n_unique_target < 2:
            raise ValueError(
                f"Kolumna docelowa '{self.target_col}' ma tylko 1 unikalną wartość. Wybierz inną kolumnę."
            )
        if n_unique_target > 30:
            raise ValueError(
                f"Kolumna '{self.target_col}' ma {n_unique_target} unikalnych wartości (wygląda na cechę ciągłą lub ID). "
                "Wybierz kolumnę kategoryczną jako Target."
            )

        # Klasy o liczebności < 2 uniemożliwiają stratyfikację train/test
        class_counts = df[self.target_col].value_counts()
        valid_classes = class_counts[class_counts >= 2].index
        df = df[df[self.target_col].isin(valid_classes)].reset_index(drop=True)

        feature_candidates = [c for c in df.columns if c != self.target_col]
        id_cols = []
        exact_id_names = {
            "id", "patient_id", "patientid", "patient_nbr", "encounter_id",
            "index", "nr", "record_id", "uuid", "pesel"
        }
        for c in feature_candidates:
            c_low = str(c).lower().strip()
            if c_low in exact_id_names:
                id_cols.append(c)
            elif (c_low.endswith("_id") or c_low.endswith("_nbr")) and df[c].nunique() > max(15, 0.2 * len(df)):
                id_cols.append(c)
            elif (pd.api.types.is_string_dtype(df[c]) or pd.api.types.is_object_dtype(df[c])) and df[c].nunique() > 0.5 * len(df):
                id_cols.append(c)

        if id_cols and len(id_cols) < len(feature_candidates):
            df = df.drop(columns=id_cols)

        y_raw = df[self.target_col]
        if not pd.api.types.is_numeric_dtype(y_raw) or set(y_raw.unique()) != set(range(y_raw.nunique())):
            le = LabelEncoder()
            df[self.target_col] = le.fit_transform(y_raw.astype(str))
            self.class_names = [str(cls) for cls in le.classes_]
        else:
            df[self.target_col] = y_raw.astype(int)
            self.class_names = [str(cls) for cls in sorted(df[self.target_col].unique())]

        features = [c for c in df.columns if c != self.target_col]
        self.numerical_cols = []
        self.categorical_cols = []

        for c in features:
            c_low = str(c).lower().strip()
            if c_low.endswith("_id") or c_low.endswith("_code"):
                self.categorical_cols.append(c)
            elif pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique(dropna=True) > 5:
                self.numerical_cols.append(c)
            else:
                self.categorical_cols.append(c)

        # Jeśli wszystkie cechy są dyskretne (<= 5 unikalnych wartości), zachowaj numeryczne jako ciągłe
        if not self.numerical_cols:
            self.numerical_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
            self.categorical_cols = [c for c in features if c not in self.numerical_cols]

        # Zera w wybranych parametrach fizjologicznych oznaczają brak pomiaru, nie realną wartość
        non_phys_candidates = [
            c for c in self.numerical_cols
            if any(k in c.lower() for k in ("cholesterol", "restingbp", "glucose", "bmi", "bloodpressure", "ap_hi", "ap_lo"))
        ]
        for col in non_phys_candidates:
            zero_mask = df[col] == 0
            if zero_mask.any():
                if zero_handling == "drop":
                    df = df[~zero_mask].copy()
                elif zero_handling == "train_median":
                    df.loc[zero_mask, col] = np.nan

        df = df.reset_index(drop=True)

        if condition_col and condition_col in df.columns and condition_col != self.target_col:
            self.condition_col = condition_col
        else:
            self.condition_col = self.guess_condition_column(self.numerical_cols, features)

        return df

    def preprocess_train_test(
        self,
        X_train_raw: pd.DataFrame,
        X_test_raw: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], str]:
        """
        Imputuje braki i koduje zmienne kategoryczne wyłącznie na podstawie statystyk z X_train,
        a następnie wyrównuje kolumny X_test.
        """
        X_tr = X_train_raw.copy()
        X_te = X_test_raw.copy()

        # Imputacja bez użycia etykiety y (unikamy target leakage)
        for col in self.numerical_cols:
            if col in X_tr.columns:
                med = X_tr[col].median()
                fill_val = 0.0 if pd.isna(med) else float(med)
                X_tr[col] = X_tr[col].fillna(fill_val)
                X_te[col] = X_te[col].fillna(fill_val)

        for col in self.categorical_cols:
            if col in X_tr.columns:
                mode_series = X_tr[col].mode()
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Missing"
                X_tr[col] = X_tr[col].fillna(fill_val)
                X_te[col] = X_te[col].fillna(fill_val)

        str_or_cat_cols = [
            c for c in self.categorical_cols
            if c in X_tr.columns and (not pd.api.types.is_numeric_dtype(X_tr[c]) or X_tr[c].nunique() > 2)
        ]
        if str_or_cat_cols:
            for c in str_or_cat_cols:
                if X_tr[c].nunique(dropna=True) > self.max_onehot_categories:
                    top_cats = X_tr[c].value_counts().nlargest(self.max_onehot_categories).index
                    X_tr[c] = np.where(X_tr[c].isin(top_cats), X_tr[c].astype(str), "Other")
                    X_te[c] = np.where(X_te[c].isin(top_cats), X_te[c].astype(str), "Other")

            X_tr = pd.get_dummies(X_tr, columns=str_or_cat_cols, drop_first=True, dtype=float)
            X_te = pd.get_dummies(X_te, columns=str_or_cat_cols, drop_first=True, dtype=float)
            X_te = X_te.reindex(columns=X_tr.columns, fill_value=0.0)

        # Rzutowanie na float64, żeby można było bezpiecznie wstrzykiwać np.nan i szum ciągły
        for col in X_tr.columns:
            X_tr[col] = X_tr[col].astype(float)
            X_te[col] = X_te[col].astype(float)

        num_cols_after = [c for c in self.numerical_cols if c in X_tr.columns]
        if not num_cols_after:
            num_cols_after = list(X_tr.columns)

        cond_col_after = self.condition_col if self.condition_col in X_tr.columns else num_cols_after[0]
        return X_tr, X_te, num_cols_after, cond_col_after

    def load_heart_failure_csv(
        self,
        filepath: str = DEFAULT_DATASET_PATH,
        zero_handling: str = "train_median",
    ) -> pd.DataFrame:
        """Wczytuje domyślny zbiór Heart Failure Prediction z katalogu data/ (albo pobiera z kagglehub)."""
        if not os.path.exists(filepath):
            local_fallback = os.path.join(BASE_DIR, "heart.csv")
            if os.path.exists(local_fallback):
                filepath = local_fallback
            else:
                import kagglehub
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                ds_dir = kagglehub.dataset_download("fedesoriano/heart-failure-prediction")
                shutil.copy2(os.path.join(ds_dir, "heart.csv"), filepath)

        return self.load_any_csv(
            filepath=filepath,
            target_col="HeartDisease",
            condition_col="Age",
            zero_handling=zero_handling,
        )

    def split_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Dzieli dane na zbiór treningowy i testowy ze stratyfikacją i przetwarzaniem po podziale."""
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        rs = self.random_state if random_state is None else random_state

        strat = y if y.value_counts().min() >= 2 else None
        X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=strat,
            random_state=rs,
        )
        X_train, X_test, num_cols_after, cond_col_after = self.preprocess_train_test(X_tr_raw, X_te_raw)
        self.numerical_cols = num_cols_after
        self.condition_col = cond_col_after
        return X_train, X_test, y_train, y_test

    def create_cv_splits(
        self,
        df: pd.DataFrame,
        n_splits: int = 5,
        random_state: Optional[int] = None,
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str], str]]:
        """Tworzy k-krotne podziały StratifiedKFold z przetwarzaniem wykonywanym osobno dla każdego foldu."""
        X = df.drop(columns=[self.target_col])
        y = df[self.target_col]
        rs = self.random_state if random_state is None else random_state

        splits = []
        if n_splits >= 2 and y.value_counts().min() >= n_splits:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rs)
            for tr_idx, te_idx in skf.split(X, y):
                X_tr_raw = X.iloc[tr_idx]
                X_te_raw = X.iloc[te_idx]
                y_tr = y.iloc[tr_idx]
                y_te = y.iloc[te_idx]
                X_tr, X_te, num_cols, cond_col = self.preprocess_train_test(X_tr_raw, X_te_raw)
                splits.append((X_tr, X_te, y_tr, y_te, num_cols, cond_col))
        else:
            n_reps = max(1, n_splits)
            strat = y if y.value_counts().min() >= 2 else None
            for i in range(n_reps):
                X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
                    X, y, test_size=0.2, stratify=strat, random_state=rs + i
                )
                X_tr, X_te, num_cols, cond_col = self.preprocess_train_test(X_tr_raw, X_te_raw)
                splits.append((X_tr, X_te, y_tr, y_te, num_cols, cond_col))

        return splits
