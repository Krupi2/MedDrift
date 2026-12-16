import hashlib
import hmac
import os
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import seaborn as sns
import streamlit as st

from data_loader import ClinicalDataLoader, DEFAULT_DATASET_PATH
from degradation import DataDegradator
from pipelines import build_ml_pipeline
from evaluator import ExperimentRunner
from visualization import ExperimentVisualizer

st.set_page_config(
    page_title="Środowisko Badawcze ML - Analiza Jakości Danych",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_RESULTS_DIR = os.path.join(BASE_DIR, "results")
UPLOADS_DIR = os.path.join(BASE_DIR, "data", "uploads")
os.makedirs(BASE_RESULTS_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)

# Domyślne dane logowania (nadpisywane przez zmienne środowiskowe w docker-compose.yml)
APP_USER = os.environ.get("APP_USER", "admin")
APP_PASSWORD = os.environ.get("APP_PASSWORD", "zmien_to_haslo_123")
MAX_LOGIN_ATTEMPTS = 5


def init_session_state():
    defaults = {
        "authenticated": False,
        "login_attempts": 0,
        "active_dataset_key": None,
        "last_upload_hash": None,
        "df_missing": pd.DataFrame(),
        "df_noise": pd.DataFrame(),
        "df_outliers": pd.DataFrame(),
        "df_compound": pd.DataFrame(),
        "df_feat_imp": pd.DataFrame(),
        "df_stats": pd.DataFrame(),
        "live_X_deg": None,
        "live_metrics": None,
        "live_cfg_label": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def check_password() -> bool:
    """Wyświetla formularz logowania i sprawdza login oraz hasło przed pokazaniem panelu."""
    if st.session_state.get("authenticated", False):
        return True

    _, col_center, _ = st.columns([1, 1.2, 1])
    with col_center:
        st.markdown("## Dostęp chroniony")
        st.caption("Środowisko Badawcze ML - zaloguj się, aby otworzyć panel.")

        if st.session_state["login_attempts"] >= MAX_LOGIN_ATTEMPTS:
            st.error(
                "Przekroczono maksymalną liczbę nieudanych prób logowania. "
                "Odśwież stronę (F5), aby spróbować ponownie."
            )
            return False

        with st.form("login_form", clear_on_submit=False):
            username_input = st.text_input("Login", placeholder="Wprowadź nazwę użytkownika")
            password_input = st.text_input("Hasło", type="password", placeholder="Wprowadź hasło")
            submitted = st.form_submit_button("Zaloguj się", type="primary", use_container_width=True)

        if submitted:
            user_ok = hmac.compare_digest(username_input.encode("utf-8"), APP_USER.encode("utf-8"))
            pass_ok = hmac.compare_digest(password_input.encode("utf-8"), APP_PASSWORD.encode("utf-8"))

            if user_ok and pass_ok:
                st.session_state["authenticated"] = True
                st.session_state["login_attempts"] = 0
                st.rerun()
            else:
                st.session_state["login_attempts"] += 1
                remaining = MAX_LOGIN_ATTEMPTS - st.session_state["login_attempts"]
                time.sleep(1.5)
                st.error(f"Nieprawidłowy login lub hasło. Pozostało prób: {remaining}.")

        if APP_PASSWORD == "zmien_to_haslo_123":
            st.warning(
                "Używasz domyślnego hasła startowego. Ustaw własne `APP_USER` i `APP_PASSWORD` "
                "w pliku `docker-compose.yml` przed udostępnieniem serwera."
            )

    return False


def load_saved_results_from_disk(results_dir: str):
    files = {
        "df_missing": "results_missing_data.csv",
        "df_noise": "results_gaussian_noise.csv",
        "df_outliers": "results_outliers.csv",
        "df_compound": "results_compound_degradation.csv",
        "df_feat_imp": "results_feature_importance.csv",
        "df_stats": "results_statistical_tests.csv",
    }
    for state_key, filename in files.items():
        path = os.path.join(results_dir, filename)
        st.session_state[state_key] = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def sanitize_upload_filename(filename: str) -> str:
    base = os.path.basename(filename).strip()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return safe or "uploaded.csv"


@st.cache_data(show_spinner=False)
def prepare_dataset(
    filepath: str,
    is_default: bool,
    target_col: str | None,
    condition_col: str | None,
    zero_handling: str,
):
    loader = ClinicalDataLoader(random_state=42)
    if is_default:
        df_raw = loader.load_heart_failure_csv(filepath=filepath, zero_handling=zero_handling)
        if target_col and target_col in loader.raw_columns and target_col != "HeartDisease":
            df_raw = loader.load_any_csv(
                filepath=loader.filepath,
                target_col=target_col,
                condition_col=condition_col,
                zero_handling=zero_handling,
            )
    else:
        df_raw = loader.load_any_csv(
            filepath=filepath,
            target_col=target_col,
            condition_col=condition_col,
            zero_handling=zero_handling,
        )

    X_train, X_test, y_train, y_test = loader.split_data(df_raw, test_size=0.2)
    return loader, df_raw, X_train, X_test, y_train, y_test


def apply_live_degradation_pair(
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    mech: str,
    rate_pct: float,
    numerical_cols: list[str],
    condition_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Degraduje parę (X_train, X_test) z użyciem statystyk treningowych, tak jak w ExperimentRunner."""
    rate = rate_pct / 100.0
    deg = DataDegradator(random_state=42)
    ref = DataDegradator.compute_reference_stats(X_tr, numerical_cols, condition_col)
    all_cols = list(X_tr.columns)

    if mech.startswith("Compound"):
        X_tr_deg = deg.inject_compound_degradation(
            X_tr,
            rate,
            numerical_cols,
            condition_col=condition_col,
            include_outliers=True,
            reference_stds=ref["stds"],
            reference_threshold=ref["mar_threshold"],
            mar_cols=all_cols,
            reference_outlier_stats=ref["outlier_stats"],
        )
        X_te_deg = deg.inject_compound_degradation(
            X_te,
            rate,
            numerical_cols,
            condition_col=condition_col,
            include_outliers=True,
            reference_stds=ref["stds"],
            reference_threshold=ref["mar_threshold"],
            mar_cols=all_cols,
            reference_outlier_stats=ref["outlier_stats"],
        )
        return X_tr_deg, X_te_deg
    elif mech == "MCAR":
        return deg.inject_mcar(X_tr, rate, all_cols), deg.inject_mcar(X_te, rate, all_cols)
    elif mech == "MAR":
        return (
            deg.inject_mar(X_tr, rate, condition_col, all_cols, reference_threshold=ref["mar_threshold"]),
            deg.inject_mar(X_te, rate, condition_col, all_cols, reference_threshold=ref["mar_threshold"]),
        )
    elif mech == "MNAR":
        cutoffs = {c: float(X_tr[c].quantile(1.0 - rate)) for c in numerical_cols if c in X_tr.columns}
        return (
            deg.inject_mnar(X_tr, rate, all_cols, reference_cutoffs=cutoffs),
            deg.inject_mnar(X_te, rate, all_cols, reference_cutoffs=cutoffs),
        )
    elif mech == "Gaussian_Noise":
        return (
            deg.inject_gaussian_noise(X_tr, rate * 3.0, numerical_cols, reference_stds=ref["stds"]),
            deg.inject_gaussian_noise(X_te, rate * 3.0, numerical_cols, reference_stds=ref["stds"]),
        )
    elif mech == "Outliers":
        return (
            deg.inject_outliers(X_tr, rate, numerical_cols),
            deg.inject_outliers(X_te, rate, numerical_cols, reference_stats=ref["outlier_stats"]),
        )
    return X_tr.copy(), X_te.copy()


def main():
    init_session_state()

    if not check_password():
        st.stop()

    with st.sidebar:
        col_title, col_logout = st.columns([2.2, 1])
        with col_title:
            st.title("Środowisko ML")
        with col_logout:
            st.write("")
            if st.button("Wyloguj", use_container_width=True):
                st.session_state["authenticated"] = False
                st.rerun()

        st.caption(f"Zalogowano jako: **{APP_USER}**")
        st.divider()

        st.subheader("1. Zbiór danych (CSV)")
        data_source = st.radio(
            "Źródło danych:",
            ["Domyślny: Heart Failure (918 rekordów)", "Wgraj własny plik CSV"],
            label_visibility="collapsed",
        )

        is_default = data_source.startswith("Domyślny")
        csv_path = DEFAULT_DATASET_PATH

        if not is_default:
            uploaded_file = st.file_uploader("Wybierz plik CSV", type=["csv"])
            if uploaded_file is None:
                st.info("Wgraj plik `.csv` powyżej lub przełącz się na domyślny zbiór Heart Failure.")
                st.stop()
            safe_name = sanitize_upload_filename(uploaded_file.name)
            buf = uploaded_file.getbuffer()
            file_hash = hashlib.sha256(buf).hexdigest()
            csv_path = os.path.join(UPLOADS_DIR, safe_name)
            if st.session_state.get("last_upload_hash") != (safe_name, file_hash) or not os.path.exists(csv_path):
                with open(csv_path, "wb") as f:
                    f.write(buf)
                st.session_state["last_upload_hash"] = (safe_name, file_hash)

        zero_handling = st.selectbox(
            "Obsługa zer medycznych:",
            ["train_median", "drop", "keep"],
            index=0,
            help="train_median zamienia zera na NaN i uzupełnia medianą ze zbioru treningowego (bez wycieku etykiety y).",
        )

        try:
            loader, df_raw, X_train, X_test, y_train, y_test = prepare_dataset(
                filepath=csv_path,
                is_default=is_default,
                target_col=None,
                condition_col=None,
                zero_handling=zero_handling,
            )
        except Exception as exc:
            st.error(f"Błąd wczytywania pliku CSV: {exc}")
            st.stop()

        default_target_idx = (
            loader.raw_columns.index(loader.target_col)
            if loader.target_col in loader.raw_columns
            else len(loader.raw_columns) - 1
        )
        selected_target = st.selectbox(
            "Kolumna docelowa (Target y):",
            options=loader.raw_columns,
            index=default_target_idx,
        )

        if selected_target != loader.target_col:
            try:
                loader, df_raw, X_train, X_test, y_train, y_test = prepare_dataset(
                    filepath=csv_path,
                    is_default=is_default,
                    target_col=selected_target,
                    condition_col=None,
                    zero_handling=zero_handling,
                )
            except Exception as exc:
                st.error(f"Nieprawidłowa kolumna docelowa: {exc}")
                st.stop()

        cond_options = loader.numerical_cols if loader.numerical_cols else list(X_train.columns)
        default_cond_idx = (
            cond_options.index(loader.condition_col)
            if loader.condition_col in cond_options
            else 0
        )
        selected_condition = st.selectbox(
            "Kolumna warunkowa MAR:",
            options=cond_options,
            index=default_cond_idx,
            help="Wartość tej cechy steruje prawdopodobieństwem występowania braków w mechanizmie MAR.",
        )

        is_default_standard = (
            is_default
            and selected_target == "HeartDisease"
            and zero_handling == "train_median"
            and selected_condition == "Age"
        )
        results_dir = (
            BASE_RESULTS_DIR
            if is_default_standard
            else os.path.join(BASE_RESULTS_DIR, f"{loader.dataset_name}_{selected_target}_{zero_handling}_{selected_condition}")
        )
        os.makedirs(results_dir, exist_ok=True)

        dataset_key = f"{csv_path}|{selected_target}|{selected_condition}|{zero_handling}"
        if st.session_state["active_dataset_key"] != dataset_key:
            st.session_state["active_dataset_key"] = dataset_key
            st.session_state["live_X_deg"] = None
            st.session_state["live_metrics"] = None
            load_saved_results_from_disk(results_dir)

        st.caption(
            f"**Rekordy:** {len(df_raw)} (Train: {len(X_train)} | Test: {len(X_test)})  \n"
            f"**Cechy po kodowaniu:** {X_train.shape[1]} (ciągłe: {len(loader.numerical_cols)})  \n"
            f"**Klasy ({len(loader.class_names)}):** {', '.join(loader.class_names[:5])}"
        )

        st.divider()

        st.subheader("2. Pełna seria eksperymentów")
        n_repeats = st.number_input("Foldy CV / powtórzenia (n_repeats):", min_value=2, max_value=20, value=5)

        if st.button("Przelicz wszystkie eksperymenty", type="primary", use_container_width=True):
            with st.status("Wykonywanie eksperymentów ML (CV)...", expanded=True) as status:
                cv_splits = loader.create_cv_splits(df_raw, n_splits=int(n_repeats))
                runner = ExperimentRunner(
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    numerical_cols=loader.numerical_cols,
                    condition_col=selected_condition,
                    random_state=42,
                    cv_splits=cv_splits,
                )
                vis = ExperimentVisualizer(output_dir=os.path.join(results_dir, "plots"))

                # Nadpisywany slot na opis bieżącego etapu i pasek postępu
                step_placeholder = st.empty()
                progress_bar = st.progress(0)

                step_placeholder.write("1/7 Braki danych (MCAR, MAR, MNAR, Listwise, Średnia)...")
                df_miss = runner.run_missing_data_experiments(n_repeats=int(n_repeats))
                df_miss.to_csv(os.path.join(results_dir, "results_missing_data.csv"), index=False)
                progress_bar.progress(1 / 7)

                step_placeholder.write("2/7 Szum Gaussowski...")
                df_noise = runner.run_noise_experiments(n_repeats=int(n_repeats))
                df_noise.to_csv(os.path.join(results_dir, "results_gaussian_noise.csv"), index=False)
                progress_bar.progress(2 / 7)

                step_placeholder.write("3/7 Wartości odstające (Outliers) i winsoryzacja IQR...")
                df_out = runner.run_outlier_experiments(n_repeats=int(n_repeats))
                df_out.to_csv(os.path.join(results_dir, "results_outliers.csv"), index=False)
                progress_bar.progress(3 / 7)

                step_placeholder.write("4/7 Degradacja łączna (MAR + szum + outliers)...")
                df_comp = runner.run_compound_degradation_experiments(n_repeats=int(n_repeats))
                df_comp.to_csv(os.path.join(results_dir, "results_compound_degradation.csv"), index=False)
                progress_bar.progress(4 / 7)

                step_placeholder.write("5/7 Dryf ważności cech...")
                df_feat = runner.run_feature_importance_drift(n_repeats=int(n_repeats))
                df_feat.to_csv(os.path.join(results_dir, "results_feature_importance.csv"), index=False)
                progress_bar.progress(5 / 7)

                step_placeholder.write("6/7 Testy statystyczne (Wilcoxon)...")
                df_stats = ExperimentRunner.compute_statistical_tests(df_miss, df_noise, df_out, df_comp)
                df_stats.to_csv(os.path.join(results_dir, "results_statistical_tests.csv"), index=False)
                progress_bar.progress(6 / 7)

                step_placeholder.write("7/7 Zapisywanie wykresów PNG...")
                vis.plot_missing_data_curves(df_miss, metric="AUC_ROC")
                vis.plot_missing_data_curves(df_miss, metric="F1_Score")
                vis.plot_noise_sensitivity(df_noise)
                vis.plot_outliers_impact(df_out)
                vis.plot_heatmap_summary(df_miss, mechanism="MAR")
                vis.plot_compound_degradation(df_comp)
                vis.plot_feature_importance_drift(df_feat)
                progress_bar.progress(1.0)
                step_placeholder.empty()

                st.session_state["df_missing"] = df_miss
                st.session_state["df_noise"] = df_noise
                st.session_state["df_outliers"] = df_out
                st.session_state["df_compound"] = df_comp
                st.session_state["df_feat_imp"] = df_feat
                st.session_state["df_stats"] = df_stats

                status.update(label="Zakończono wszystkie eksperymenty.", state="complete", expanded=False)
            st.rerun()

        st.divider()

        st.subheader("3. Symulator pojedynczy (Live)")
        sim_mech = st.selectbox(
            "Mechanizm degradacji:",
            ["Compound_EHR (Łączna)", "MCAR", "MAR", "MNAR", "Gaussian_Noise", "Outliers"],
        )
        sim_rate = st.slider("Poziom degradacji [% / σ]:", min_value=0, max_value=50, value=25)
        sim_model = st.selectbox(
            "Model i imputacja:",
            [
                "XGBoost (native)",
                "XGBoost + knn",
                "XGBoost + median",
                "XGBoost + mean",
                "XGBoost + listwise",
                "RandomForest + knn",
                "RandomForest + median",
                "RandomForest + mean",
                "RandomForest + listwise",
            ],
        )

        if st.button("Przetestuj scenariusz Live", use_container_width=True):
            with st.spinner("Trenowanie modelu na zdegradowanych danych..."):
                if sim_model == "XGBoost (native)":
                    m_name, imp = "XGBoost", "native"
                else:
                    m_name, imp = sim_model.split(" + ")

                X_tr_deg, X_te_deg = apply_live_degradation_pair(
                    X_train, X_test, sim_mech, sim_rate, loader.numerical_cols, selected_condition
                )

                use_degenerate_fallback = False
                if imp == "listwise":
                    complete_mask = ~X_tr_deg.isna().any(axis=1)
                    if int(complete_mask.sum()) < 10 or int(y_train[complete_mask].nunique()) < 2:
                        use_degenerate_fallback = True
                        st.warning(
                            "Zbyt mało kompletnych rekordów po usunięciu braków (Listwise) - "
                            "zastosowano klasyfikator zdegenerowany (p=0.5, brak predykcji pozytywnych)."
                        )
                    else:
                        X_fit, y_fit = X_tr_deg[complete_mask], y_train[complete_mask]
                else:
                    X_fit, y_fit = X_tr_deg, y_train

                if use_degenerate_fallback:
                    live_metrics = ExperimentRunner.evaluate_degenerate_listwise(y_test)
                else:
                    pipe = build_ml_pipeline(
                        model_name=m_name,
                        imputation_strategy=imp,
                        apply_winsorization=(sim_mech in ["Outliers", "Compound_EHR (Łączna)"]),
                        random_state=42,
                    )
                    pipe.fit(X_fit, y_fit)
                    y_pred = pipe.predict(X_te_deg)
                    y_prob = pipe.predict_proba(X_te_deg)
                    live_metrics = ExperimentRunner.evaluate_predictions(y_test, y_pred, y_prob)

                st.session_state["live_X_deg"] = X_tr_deg
                st.session_state["live_metrics"] = live_metrics
                st.session_state["live_cfg_label"] = f"{sim_model} | {sim_mech} ({sim_rate}%)"

        if st.session_state["live_metrics"] is not None:
            lm = st.session_state["live_metrics"]
            brier_str = f" | Brier: `{lm['Brier_Score']:.4f}`" if "Brier_Score" in lm else ""
            st.success(
                f"**{st.session_state['live_cfg_label']}**  \n"
                f"AUC-ROC: `{lm['AUC_ROC']:.4f}` | F1: `{lm['F1_Score']:.4f}`{brier_str}  \n"
                f"Accuracy: `{lm['Accuracy']:.4f}` | Recall: `{lm['Recall']:.4f}`"
            )

    tabs = st.tabs([
        "1. Podsumowanie",
        "2. Braki (MCAR/MAR/MNAR)",
        "3. Szum i Outliers",
        "4. Degradacja łączna",
        "5. Dryf ważności cech",
        "6. Tabele wyników",
        "7. Podgląd danych",
    ])

    df_missing = st.session_state["df_missing"]
    df_noise = st.session_state["df_noise"]
    df_outliers = st.session_state["df_outliers"]
    df_compound = st.session_state["df_compound"]
    df_feat_imp = st.session_state["df_feat_imp"]
    df_stats = st.session_state["df_stats"]

    with tabs[0]:
        if df_missing.empty:
            st.info(
                f"Wczytano zbiór **{os.path.basename(loader.filepath)}** ({len(df_raw)} rekordów). "
                "Kliknij **'Przelicz wszystkie eksperymenty'** w panelu po lewej, aby wygenerować pełne wyniki i wykresy, "
                "lub przetestuj wybrany scenariusz w **Symulatorze Live**."
            )
        else:
            base = df_missing[
                (df_missing["Degradation_Level"] == 0.0) & (df_missing["Mechanism"] == "MCAR")
            ]
            rf_base = base[base["Model"] == "RandomForest"].mean(numeric_only=True)
            xgb_base = base[base["Model"] == "XGBoost"].mean(numeric_only=True)

            rf_brier = f" | Brier: {rf_base['Brier_Score']:.4f}" if "Brier_Score" in rf_base else ""
            xgb_brier = f" | Brier: {xgb_base['Brier_Score']:.4f}" if "Brier_Score" in xgb_base else ""

            c1, c2, c3, c4 = st.columns(4)
            c1.metric(
                "Random Forest (Baseline 0%)",
                f"{rf_base['AUC_ROC']:.4f} AUC",
                f"F1: {rf_base['F1_Score']:.4f} | Acc: {rf_base['Accuracy']:.4f}{rf_brier}",
            )
            c2.metric(
                "XGBoost (Baseline 0%)",
                f"{xgb_base['AUC_ROC']:.4f} AUC",
                f"F1: {xgb_base['F1_Score']:.4f} | Acc: {xgb_base['Accuracy']:.4f}{xgb_brier}",
            )

            mar30 = df_missing[
                (df_missing["Mechanism"] == "MAR") & (np.isclose(df_missing["Degradation_Level"], 0.30))
            ]
            if not mar30.empty:
                xgb_mar30 = mar30[mar30["Model"] == "XGBoost"].groupby("Configuration")["AUC_ROC"].mean().max()
                rf_mar30 = mar30[mar30["Model"] == "RandomForest"].groupby("Configuration")["AUC_ROC"].mean().max()
                diff = (xgb_mar30 - rf_mar30) * 100
                c3.metric(
                    "30% braków MAR (śr. XGBoost)",
                    f"{xgb_mar30:.4f} AUC",
                    f"{diff:+.2f} pp vs RF ({rf_mar30:.4f})",
                )

            if not df_compound.empty:
                comp30 = df_compound[np.isclose(df_compound["Severity_Level"], 0.30)]
                if not comp30.empty:
                    best_cfg = comp30.groupby("Configuration")["AUC_ROC"].mean().idxmax()
                    best_val = comp30.groupby("Configuration")["AUC_ROC"].mean().max()
                    c4.metric(
                        "Stress-Test 30% Łącznie",
                        f"{best_val:.4f} AUC",
                        f"Lider: {best_cfg}",
                    )

            col_chart, col_text = st.columns([1.4, 1])
            with col_chart:
                fig = Figure(figsize=(7, 4.5))
                ax = fig.add_subplot(111)
                metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC"]
                x = np.arange(len(metrics))
                width = 0.35

                rf_vals = [rf_base[m] for m in metrics]
                xgb_vals = [xgb_base[m] for m in metrics]

                b1 = ax.bar(x - width / 2, rf_vals, width, label="Random Forest", color="#3b82f6")
                b2 = ax.bar(x + width / 2, xgb_vals, width, label="XGBoost", color="#10b981")

                ax.set_title(f"Wyniki referencyjne (0% degradacji) - {loader.dataset_name}", fontweight="bold")
                ax.set_xticks(x)
                ax.set_xticklabels(metrics)
                min_v = min(np.nanmin(rf_vals), np.nanmin(xgb_vals))
                ax.set_ylim(max(0.0, min_v - 0.1), 1.04)
                ax.set_ylabel("Wartość metryki")
                ax.legend()

                for bar in list(b1) + list(b2):
                    h = bar.get_height()
                    if not np.isnan(h):
                        ax.annotate(
                            f"{h:.3f}",
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with col_text:
                st.subheader("Podsumowanie")
                st.markdown(
                    f"- **Aktywny zbiór:** `{os.path.basename(loader.filepath)}` ({len(df_raw)} rekordów)\n"
                    f"- **Zmienna docelowa:** `{loader.target_col}` | **Warunek MAR:** `{selected_condition}`\n"
                    f"- **Przetwarzanie w CV:** imputacja i kodowanie dopasowywane są osobno na zbiorze treningowym każdego foldu.\n"
                    f"- **Obsługa braków (Sparsity-aware):** XGBoost obsługuje wartości `NaN` bezpośrednio podczas podziału węzłów.\n"
                    f"- **Degradacja łączna:** winsoryzacja IQR i imputacja KNN ograniczają wpływ anomalii (+/-5σ) i szumu.\n"
                    f"- **Dryf ważności cech:** przy degradacji cech ciągłych drzewa przenoszą wagę na cechy kategoryczne."
                )

    with tabs[1]:
        if df_missing.empty:
            st.warning("Brak wyników. Uruchom eksperymenty w panelu bocznym.")
        else:
            avail_metrics = [
                m for m in ["AUC_ROC", "F1_Score", "Brier_Score", "Accuracy", "Precision", "Recall"]
                if m in df_missing.columns
            ]
            col_m, col_v = st.columns([1, 2])
            miss_metric = col_m.selectbox("Metryka oceny:", avail_metrics, key="m_miss")
            miss_view = col_v.selectbox(
                "Typ wizualizacji:",
                [
                    "Krzywe degradacji (MCAR / MAR / MNAR)",
                    "Mapa ciepła (Heatmap) - MCAR",
                    "Mapa ciepła (Heatmap) - MAR",
                    "Mapa ciepła (Heatmap) - MNAR",
                ],
            )

            if miss_view.startswith("Krzywe"):
                fig = Figure(figsize=(15, 5.6))
                axes = fig.subplots(1, 3, sharey=True)
                handles, labels = None, None
                for idx, (ax, mech) in enumerate(zip(axes, ["MCAR", "MAR", "MNAR"])):
                    sub = df_missing[df_missing["Mechanism"] == mech].dropna(subset=[miss_metric]).copy()
                    sub["Degradation_Pct"] = sub["Degradation_Level"] * 100
                    sns.lineplot(
                        data=sub,
                        x="Degradation_Pct",
                        y=miss_metric,
                        hue="Configuration",
                        style="Configuration",
                        markers=True,
                        dashes=False,
                        linewidth=2.0,
                        ax=ax,
                    )
                    ax.set_title(f"Mechanizm: {mech}", fontweight="bold")
                    ax.set_xlabel("Poziom braków danych [%]")
                    ax.set_ylabel(miss_metric)
                    ax.grid(True, linestyle="--", alpha=0.6)
                    if idx == 0:
                        handles, labels = ax.get_legend_handles_labels()
                    if ax.get_legend() is not None:
                        ax.get_legend().remove()
                if handles and labels:
                    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=8)
                fig.tight_layout(rect=[0, 0.12, 1, 1])
            else:
                mech = miss_view.split(" - ")[-1]
                fig = Figure(figsize=(10, 5.2))
                ax = fig.add_subplot(111)
                sub = df_missing[df_missing["Mechanism"] == mech].copy()
                sub["Degradation_Pct"] = (sub["Degradation_Level"] * 100).astype(int).astype(str) + "%"
                pivot = sub.pivot_table(
                    index="Configuration", columns="Degradation_Pct", values=miss_metric, aggfunc="mean", dropna=False
                )
                ordered_cols = sorted(pivot.columns, key=lambda x: int(x.replace("%", "")))
                pivot = pivot[ordered_cols]
                sns.heatmap(
                    pivot,
                    annot=True,
                    fmt=".4f",
                    cmap="YlGnBu",
                    mask=pivot.isna(),
                    ax=ax,
                    cbar_kws={"label": miss_metric},
                )
                ax.set_title(f"Mapa ciepła ({miss_metric}) - Mechanizm {mech}", fontweight="bold")
                ax.set_xlabel("Procentowy udział braków danych")
                ax.set_ylabel("Konfiguracja potoku ML")
                fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

    with tabs[2]:
        if df_noise.empty and df_outliers.empty:
            st.warning("Brak wyników. Uruchom eksperymenty w panelu bocznym.")
        else:
            avail_no = [
                m for m in ["F1_Score", "AUC_ROC", "Brier_Score", "Accuracy", "Precision", "Recall"]
                if (not df_noise.empty and m in df_noise.columns) or (not df_outliers.empty and m in df_outliers.columns)
            ]
            no_metric = st.selectbox("Metryka na wykresach:", avail_no, key="m_no")
            fig = Figure(figsize=(14, 5.2))
            ax1, ax2 = fig.subplots(1, 2)

            if not df_noise.empty:
                sns.lineplot(
                    data=df_noise,
                    x="Noise_Sigma",
                    y=no_metric,
                    hue="Model",
                    style="Model",
                    markers=True,
                    linewidth=2.3,
                    ax=ax1,
                )
                ax1.set_title(f"Odporność na szum Gaussowski ({no_metric})", fontweight="bold")
                ax1.set_xlabel("Natężenie szumu pomiarowego (krotność σ)")
                ax1.set_ylabel(no_metric)
                ax1.grid(True, linestyle="--", alpha=0.6)

            if not df_outliers.empty:
                df_out = df_outliers.copy()
                df_out["Outlier_Pct"] = df_out["Outlier_Rate"] * 100
                sns.lineplot(
                    data=df_out,
                    x="Outlier_Pct",
                    y=no_metric,
                    hue="Configuration",
                    style="Configuration",
                    markers=True,
                    linewidth=2.3,
                    ax=ax2,
                )
                ax2.set_title(f"Wpływ Outliers i Winsoryzacji IQR ({no_metric})", fontweight="bold")
                ax2.set_xlabel("Udział wartości odstających [%]")
                ax2.set_ylabel(no_metric)
                ax2.grid(True, linestyle="--", alpha=0.6)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tabs[3]:
        if df_compound.empty:
            st.warning("Brak wyników. Uruchom eksperymenty w panelu bocznym.")
        else:
            comp_view = st.selectbox(
                "Widok wykresu:",
                ["AUC_ROC i F1_Score", "Accuracy i Recall", "Brier_Score i F1_Score", "Mapa ciepła (Heatmap) - F1_Score"],
            )
            df_plot = df_compound.copy()
            df_plot["Severity_Pct"] = df_plot["Severity_Level"] * 100

            if comp_view.startswith("Mapa"):
                fig = Figure(figsize=(10, 4.8))
                ax = fig.add_subplot(111)
                df_plot["Sev_Label"] = (df_plot["Severity_Level"] * 100).astype(int).astype(str) + "%"
                pivot = df_plot.pivot_table(
                    index="Configuration", columns="Sev_Label", values="F1_Score", aggfunc="mean"
                )
                ordered_cols = sorted(pivot.columns, key=lambda x: int(x.replace("%", "")))
                pivot = pivot[ordered_cols]
                sns.heatmap(pivot, annot=True, fmt=".4f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "F1_Score"})
                ax.set_title("Mapa ciepła F1-Score - Degradacja łączna (MAR + Szum + Outliers)", fontweight="bold")
                ax.set_xlabel("Natężenie łącznej degradacji")
                ax.set_ylabel("Konfiguracja potoku ML")
            else:
                if "AUC_ROC" in comp_view:
                    m1, m2 = "AUC_ROC", "F1_Score"
                elif "Brier_Score" in comp_view and "Brier_Score" in df_plot.columns:
                    m1, m2 = "Brier_Score", "F1_Score"
                else:
                    m1, m2 = "Accuracy", "Recall"

                fig = Figure(figsize=(14, 5.2))
                ax1, ax2 = fig.subplots(1, 2)
                for ax, metric in zip((ax1, ax2), (m1, m2)):
                    sns.lineplot(
                        data=df_plot,
                        x="Severity_Pct",
                        y=metric,
                        hue="Configuration",
                        style="Configuration",
                        markers=True,
                        dashes=False,
                        linewidth=2.3,
                        ax=ax,
                    )
                    ax.set_title(f"Degradacja łączna - {metric}", fontweight="bold")
                    ax.set_xlabel("Natężenie łącznej degradacji (MAR + Szum + Outliers) [%]")
                    ax.set_ylabel(metric)
                    ax.grid(True, linestyle="--", alpha=0.6)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tabs[4]:
        if df_feat_imp.empty:
            st.warning("Brak wyników. Uruchom eksperymenty w panelu bocznym.")
        else:
            feat_view = st.selectbox(
                "Widok analizy ważności cech:",
                [
                    "Porównanie słupkowe Top 8 cech (0% vs 15% vs 30% vs 45%)",
                    "Dryf łącznej wagi: Cechy ciągłe (degradowane) vs Kategoryczne",
                ],
            )
            df_plot = df_feat_imp.copy()
            df_plot["Poziom degradacji"] = (df_plot["Degradation_Level"] * 100).astype(int).astype(str) + "%"

            fig = Figure(figsize=(14, 5.5))
            ax1, ax2 = fig.subplots(1, 2, sharey=True)

            if feat_view.startswith("Porównanie"):
                top_features = (
                    df_plot.groupby("Feature")["Importance"]
                    .mean()
                    .sort_values(ascending=False)
                    .head(8)
                    .index.tolist()
                )
                df_top = df_plot[df_plot["Feature"].isin(top_features)].copy()
                for ax, model_name in zip((ax1, ax2), ("RandomForest", "XGBoost")):
                    sub = df_top[df_top["Model"] == model_name]
                    sns.barplot(
                        data=sub,
                        y="Feature",
                        x="Importance",
                        hue="Poziom degradacji",
                        order=top_features,
                        ax=ax,
                    )
                    ax.set_title(f"Dryf ważności Top 8 cech - {model_name}", fontweight="bold")
                    ax.set_xlabel("Względna ważność cechy (znormalizowana)")
                    ax.set_ylabel("Cecha")
                    ax.grid(True, linestyle="--", alpha=0.5, axis="x")
            else:
                df_plot["Degradation_Pct"] = df_plot["Degradation_Level"] * 100
                summed = (
                    df_plot.groupby(["Model", "Degradation_Pct", "Repeat", "Feature_Type"], as_index=False)["Importance"]
                    .sum()
                )
                for ax, model_name in zip((ax1, ax2), ("RandomForest", "XGBoost")):
                    sub = summed[summed["Model"] == model_name]
                    sns.lineplot(
                        data=sub,
                        x="Degradation_Pct",
                        y="Importance",
                        hue="Feature_Type",
                        style="Feature_Type",
                        markers=True,
                        linewidth=2.5,
                        ax=ax,
                    )
                    ax.set_title(f"Przesunięcie wag decyzyjnych - {model_name}", fontweight="bold")
                    ax.set_xlabel("Natężenie degradacji cech ciągłych [%]")
                    ax.set_ylabel("Łączny udział w procesie decyzyjnym (0-1)")
                    ax.grid(True, linestyle="--", alpha=0.6)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with tabs[5]:
        col_t1, col_t2 = st.columns([2, 1])
        tbl_type = col_t1.selectbox(
            "Zestaw wyników:",
            [
                "Braki Danych (MCAR / MAR / MNAR)",
                "Wielowymiarowa Degradacja (MAR + Szum + Outliers)",
                "Dryf Ważności Cech (Feature Importance)",
                "Szum Gaussowski N(0, sigma^2)",
                "Wartości Odstające (Outliers i Winsoryzacja)",
                "Testy statystyczne (Wilcoxon)",
            ],
        )
        all_metrics = ["Accuracy", "Precision", "Recall", "F1_Score", "AUC_ROC", "Brier_Score"]
        display_df = pd.DataFrame()

        def _agg_mean_sd(df_in: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
            m_cols = [m for m in all_metrics if m in df_in.columns]
            agg = df_in.groupby(group_cols)[m_cols].agg(["mean", "std"]).round(4)
            agg.columns = [f"{col}_{stat}" for col, stat in agg.columns]
            return agg.reset_index()

        if tbl_type.startswith("Braki") and not df_missing.empty:
            mech_filter = col_t2.selectbox("Filtr mechanizmu:", ["Wszystkie", "MCAR", "MAR", "MNAR"])
            df_sub = df_missing if mech_filter == "Wszystkie" else df_missing[df_missing["Mechanism"] == mech_filter]
            display_df = _agg_mean_sd(df_sub, ["Mechanism", "Degradation_Level", "Configuration"])
        elif tbl_type.startswith("Wielowymiarowa") and not df_compound.empty:
            display_df = _agg_mean_sd(df_compound, ["Severity_Level", "Configuration"])
        elif tbl_type.startswith("Dryf") and not df_feat_imp.empty:
            display_df = (
                df_feat_imp.groupby(["Model", "Degradation_Level", "Feature", "Feature_Type"], as_index=False)["Importance"]
                .mean()
                .sort_values(["Model", "Degradation_Level", "Importance"], ascending=[True, True, False])
                .round(4)
            )
        elif tbl_type.startswith("Szum") and not df_noise.empty:
            display_df = _agg_mean_sd(df_noise, ["Noise_Sigma", "Model"])
        elif tbl_type.startswith("Wartości") and not df_outliers.empty:
            display_df = _agg_mean_sd(df_outliers, ["Outlier_Rate", "Configuration"])
        elif tbl_type.startswith("Testy") and not df_stats.empty:
            display_df = df_stats.round(4)

        if display_df.empty:
            st.warning("Brak obliczonych danych dla wybranej tabeli.")
        else:
            st.dataframe(display_df, use_container_width=True, height=460)
            st.download_button(
                label="Pobierz tę tabelę jako CSV",
                data=display_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{loader.dataset_name}_wyniki.csv",
                mime="text/csv",
            )

    with tabs[6]:
        preview_mode = st.radio(
            "Wybierz zbiór do podglądu (pierwsze 100 rekordów treningowych):",
            [
                "Dane czyste (Baseline po przetworzeniu)",
                "Dane zdegradowane (z aktualnych ustawień Symulatora Live)",
            ],
            horizontal=True,
        )

        if preview_mode.startswith("Dane czyste"):
            st.dataframe(X_train.head(100), use_container_width=True, height=480)
        else:
            if st.session_state["live_X_deg"] is not None:
                X_preview_deg = st.session_state["live_X_deg"]
            else:
                X_preview_deg, _ = apply_live_degradation_pair(
                    X_train, X_test, sim_mech, sim_rate, loader.numerical_cols, selected_condition
                )
            st.dataframe(X_preview_deg.head(100), use_container_width=True, height=480)


if __name__ == "__main__":
    main()
