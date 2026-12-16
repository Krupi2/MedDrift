# MedDrift - System oceny odporności modeli ML na degradację danych klinicznych

Modułowe środowisko eksperymentalne w języku Python do badania wrażliwości modeli zespołowych **Random Forest** oraz **XGBoost** na kontrolowaną degradację danych tabelarycznych (braki `MCAR`, `MAR`, `MNAR`, szum Gaussowski, wartości odstające oraz wielowymiarowy *EHR Stress-Test*).

## Struktura projektu

- `data_loader.py` – uniwersalny loader CSV (`ClinicalDataLoader`) z detekcją separatorów i bezwyciekowym przetwarzaniem (`train_median`, `StratifiedKFold`, One-Hot Encoding dopasowywany wyłącznie na zbiorze treningowym).
- `degradation.py` – deterministyczny generator degradacji (`DataDegradator`) z niezależnymi strumieniami RNG oraz spójnym skalowaniem względem statystyk treningowych.
- `pipelines.py` – fabryka potoków `scikit-learn` (`build_ml_pipeline`) z winsoryzacją IQR (`Winsorizer`), imputacją `mean`, `median`, `knn` (poprzedzoną `StandardScaler`), `listwise` oraz obsługą natywną `Sparsity-aware` dla XGBoost.
- `evaluator.py` – silnik eksperymentów (`ExperimentRunner`) obsługujący walidację krzyżową, metryki dyskryminacji i kalibracji (`Brier_Score`) oraz sparowane testy statystyczne Wilcoxona.
- `visualization.py` – generator wykresów Matplotlib/Seaborn (300 DPI).
- `main.py` – interfejs wiersza poleceń (CLI) generujący komplet plików CSV i wykresów PNG w `results/`.
- `app.py` – interaktywna aplikacja webowa w Streamlit (7 zakładek analitycznych, Symulator Live, ekran logowania).
- `tests/test_audit_fixes.py` – testy jednostkowe weryfikujące brak wycieku danych, działanie winsoryzacji IQR, niezależność RNG oraz poprawność potoków.

## Instalacja i uruchomienie

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Uruchomienie pełnej serii eksperymentów (CLI)

```bash
python main.py
```

### Uruchomienie aplikacji webowej (Streamlit)

```bash
streamlit run app.py
```

Domyślne dane logowania można nadpisać zmiennymi środowiskowymi `APP_USER` i `APP_PASSWORD`.

### Uruchomienie testów jednostkowych

```bash
python -m unittest discover -s tests -v
```
