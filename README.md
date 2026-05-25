# ANR-GAE: Adaptive Noise-Robust Genetic Algorithm-Optimized Ensemble

This repository contains the complete implementation and methodology for the **ANR-GAE** framework, an advanced machine learning pipeline designed for high-precision water quality classification.

### Features
- **Data Preprocessing & Cleaning**: Utilizes `IsolationForest` to remove noisy sensor data dynamically.
- **Adaptive WQI Computation**: Implements a novel data-driven weighting strategy using a Random Forest regressor, moving beyond rigid, static weights.
- **GA-Optimized Ensemble**: Fuses four heterogeneous classifiers (`SVM`, `RandomForest`, `HistGradientBoosting`, `LogisticRegression`) using a Genetic Algorithm for mathematically robust OOF weighting.
- **Explainability**: Integrated SHAP (SHapley Additive exPlanations) for both global and local feature attribution.

### Files
- `final_pipeline.py`: The complete end-to-end Python pipeline.
- `water_dataX.csv`: The surface water quality dataset (CPCB India).
- `final_research_paper.md`: The fully formatted SCIE-standard research paper documenting the methodology and 94.71% leakage-free accuracy.
- `results_portfolio.md`: Portfolio containing all 8+ EDA and Model Evaluation figures.

### Running the Code
```bash
pip install pandas numpy scikit-learn matplotlib seaborn shap scipy
python3 final_pipeline.py
```
