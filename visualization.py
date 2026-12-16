"""Generowanie wykresów wynikowych w Matplotlib i Seaborn (obiektowe API Figure jest bezpieczne w wątkach)."""

import os
import pandas as pd
from matplotlib.figure import Figure
import seaborn as sns


class ExperimentVisualizer:
    def __init__(self, output_dir: str = "results/plots"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)

    def plot_missing_data_curves(self, df_missing: pd.DataFrame, metric: str = "AUC_ROC"):
        """Rysuje krzywe spadku wybranej metryki dla mechanizmów MCAR, MAR i MNAR."""
        mechanisms = df_missing["Mechanism"].unique()
        fig = Figure(figsize=(18, 6.2))
        axes = fig.subplots(1, len(mechanisms), sharey=True)

        if len(mechanisms) == 1:
            axes = [axes]

        handles, labels = None, None
        for idx, (ax, mech) in enumerate(zip(axes, mechanisms)):
            sub = df_missing[df_missing["Mechanism"] == mech].dropna(subset=[metric]).copy()
            sub["Degradation_Pct"] = sub["Degradation_Level"] * 100

            sns.lineplot(
                data=sub,
                x="Degradation_Pct",
                y=metric,
                hue="Configuration",
                style="Configuration",
                markers=True,
                dashes=False,
                linewidth=2.0,
                ax=ax,
            )
            ax.set_title(f"Mechanizm braków: {mech}", fontsize=13, fontweight="bold")
            ax.set_xlabel("Udział brakujących wartości [%]")
            ax.set_ylabel(f"Wartość metryki {metric}")
            ax.grid(True, linestyle="--", alpha=0.6)

            if idx == 0:
                handles, labels = ax.get_legend_handles_labels()
            if ax.get_legend() is not None:
                ax.get_legend().remove()

        if handles and labels:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.04),
                ncol=3,
                fontsize=9,
                frameon=True,
            )

        fig.suptitle(
            f"Wpływ braków danych i metod imputacji na {metric} (Random Forest vs XGBoost)",
            fontsize=15,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout(rect=[0, 0.10, 1, 0.98])
        filepath = os.path.join(self.output_dir, f"missing_data_{metric.lower()}.png")
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        return filepath

    def plot_noise_sensitivity(self, df_noise: pd.DataFrame):
        """Porównuje stabilność AUC-ROC i F1-Score dla obu modeli przy szumie Gaussowskim."""
        fig = Figure(figsize=(13, 5))
        axes = fig.subplots(1, 2)

        for ax, metric in zip(axes, ["AUC_ROC", "F1_Score"]):
            sns.lineplot(
                data=df_noise,
                x="Noise_Sigma",
                y=metric,
                hue="Model",
                style="Model",
                markers=True,
                linewidth=2.5,
                ax=ax,
            )
            ax.set_title(f"Stabilność metryki {metric} wobec szumu Gaussowskiego", fontweight="bold")
            ax.set_xlabel("Natężenie szumu (wielokrotność odchylenia std. cechy σ)")
            ax.set_ylabel(metric)
            ax.grid(True, linestyle="--", alpha=0.6)

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "gaussian_noise_sensitivity.png")
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        return filepath

    def plot_outliers_impact(self, df_outliers: pd.DataFrame):
        """Rysuje wpływ wartości odstających i winsoryzacji IQR na F1-Score."""
        df_plot = df_outliers.copy()
        df_plot["Outlier_Pct"] = df_plot["Outlier_Rate"] * 100

        fig = Figure(figsize=(9, 5.5))
        ax = fig.add_subplot(111)
        sns.lineplot(
            data=df_plot,
            x="Outlier_Pct",
            y="F1_Score",
            hue="Configuration",
            style="Configuration",
            markers=True,
            linewidth=2.3,
            ax=ax,
        )
        ax.set_title("Wpływ wartości odstających (Outliers) i Winsoryzacji IQR na F1-Score", fontweight="bold")
        ax.set_xlabel("Odsetek rekordów z anomaliami pomiarowymi [%]")
        ax.set_ylabel("F1-Score")
        ax.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout()

        filepath = os.path.join(self.output_dir, "outliers_winsorization_impact.png")
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        return filepath

    def plot_heatmap_summary(self, df_missing: pd.DataFrame, mechanism: str = "MAR"):
        """Generuje mapę ciepła średnich wartości F1-Score dla wybranego mechanizmu braków."""
        sub = df_missing[df_missing["Mechanism"] == mechanism].copy()
        sub["Degradation_Pct"] = (sub["Degradation_Level"] * 100).astype(int).astype(str) + "%"

        pivot = sub.pivot_table(
            index="Configuration",
            columns="Degradation_Pct",
            values="F1_Score",
            aggfunc="mean",
            dropna=False,
        )
        ordered_cols = sorted(pivot.columns, key=lambda x: int(x.replace("%", "")))
        pivot = pivot[ordered_cols]

        fig = Figure(figsize=(10, 5.5))
        ax = fig.add_subplot(111)
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            mask=pivot.isna(),
            cbar_kws={"label": "Średni F1-Score"},
            ax=ax,
        )
        ax.set_title(f"Mapa ciepła skuteczności (F1-Score) - Mechanizm {mechanism}", fontweight="bold")
        ax.set_xlabel("Poziom degradacji danych (braki wartości)")
        ax.set_ylabel("Konfiguracja potoku ML")
        fig.tight_layout()

        filepath = os.path.join(self.output_dir, f"heatmap_{mechanism.lower()}_f1.png")
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        return filepath

    def plot_compound_degradation(self, df_compound: pd.DataFrame):
        """Rysuje wyniki wielowymiarowej degradacji (MAR + szum Gaussowski + outliers)."""
        df_plot = df_compound.copy()
        df_plot["Severity_Pct"] = df_plot["Severity_Level"] * 100

        fig = Figure(figsize=(15, 5.5))
        axes = fig.subplots(1, 2)
        for ax, metric in zip(axes, ["AUC_ROC", "F1_Score"]):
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
            ax.set_title(f"Wielowymiarowa degradacja EHR - {metric}", fontweight="bold")
            ax.set_xlabel("Natężenie łącznej degradacji (MAR + Szum + Outliers) [%]")
            ax.set_ylabel(metric)
            ax.grid(True, linestyle="--", alpha=0.6)

        fig.suptitle(
            "EHR Stress-Test: Odporność potoków ML na jednoczesne występowanie braków, szumu i anomalii",
            fontsize=14,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "compound_degradation_stress_test.png")
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        return filepath

    def plot_feature_importance_drift(self, df_feat: pd.DataFrame):
        """Rysuje zmiany ważności top 8 cech przy rosnącym poziomie degradacji."""
        df_plot = df_feat.copy()
        df_plot["Poziom degradacji"] = (df_plot["Degradation_Level"] * 100).astype(int).astype(str) + "%"

        top_features = (
            df_plot.groupby("Feature")["Importance"]
            .mean()
            .sort_values(ascending=False)
            .head(8)
            .index.tolist()
        )
        df_top = df_plot[df_plot["Feature"].isin(top_features)].copy()

        fig = Figure(figsize=(15, 6))
        axes = fig.subplots(1, 2, sharey=True)
        for ax, model_name in zip(axes, ["RandomForest", "XGBoost"]):
            sub = df_top[df_top["Model"] == model_name]
            sns.barplot(
                data=sub,
                y="Feature",
                x="Importance",
                hue="Poziom degradacji",
                order=top_features,
                ax=ax,
            )
            ax.set_title(f"Dryf ważności cech (Feature Importance) - {model_name}", fontweight="bold")
            ax.set_xlabel("Względna ważność cechy (znormalizowana)")
            ax.set_ylabel("Atrybut kliniczny")
            ax.grid(True, linestyle="--", alpha=0.5, axis="x")

        fig.tight_layout()
        filepath = os.path.join(self.output_dir, "feature_importance_drift.png")
        fig.savefig(filepath, dpi=300, bbox_inches="tight")
        return filepath
