# Cholesterol Level Prediction: Optimization Methods Benchmark

A from-scratch numerical optimization benchmark comparing **First-Order Gradient Descent** against **Second-Order Newton's Method** for multivariate linear regression on real-world occupational Medical Check-Up (MCU) records from **PT Pupuk Sriwijaya** (2024 cohort, **1,993** cleaned records). Minimizing Sum of Squared Errors (SSE) from the same random initialization, Newton's Method reaches the global optimum in **1 iteration** (**1,631,574.87** train SSE / **1,123.23** test MSE), whereas fixed-step Gradient Descent (`α = 1e-6`) still trails after **1,000 iterations** (**1,847,642.83** train SSE / **1,248.56** test MSE).

## Convergence & Feature Analysis

| Convergence Race: Gradient Descent vs. Newton's Method | Raw Feature Correlation with Cholesterol |
| :---: | :---: |
| ![Optimization Showdown](assets/optimization_showdown.png) | ![Feature Correlation](assets/feature_correlation.png) |

## Approach

- **Clinical Data Cleaning (`data 2 MCU.csv`):** Filtered the 2020–2025 MCU archive (`10,637` rows) to the 2024 cohort (`2,003` rows), coerced malformed strings, fixed scaled lab values (e.g., weight `/10`, height `/1000`, cholesterol `/10`, uric acid `/100`), parsed systolic blood pressure from `"120/80"` strings, and removed extreme outliers (`Cholesterol >= 500` or `BMI >= 50`), leaving **1,993** valid samples.
- **Feature Selection & Preprocessing:** Combined 6 top correlation-ranked lab markers (`Triglycerides`, `GAMMA_GT`, `SGOT`, `SGPT`, `Sugar`, `Uric_Acid`) with 2 clinically relevant metabolic indicators (`BMI`, `BP_Systolic`), applied Z-score standardization, and used a **70/30** train/test split (`1,395` train / `598` test, `random_state=42`).
- **From-Scratch NumPy Optimizers:** Implemented vectorized **Standard Gradient Descent** (`α = 1e-6`, 1,000 steps) and **Newton's Method** (computing the exact Hessian `2 Xᵀ X` and solving via `np.linalg.pinv`) without using high-level regression estimators.

## Results

Evaluated from the same initial random weights (**Initial Train SSE: `57,660,007.33`**):

| Metric | Standard Gradient Descent | Newton's Method |
| :--- | :---: | :---: |
| **Iterations to Converge** | 1,000 (still descending) | **1** |
| **Final Training SSE** | 1,847,642.83 | **1,631,574.87** (-11.7%) |
| **Holdout Test MSE** (`n=598`) | 1,248.56 | **1,123.23** (-10.0%) |
| **Holdout Test R²** | 0.066 | **0.160** |
| **Per-Iteration Complexity** | `O(mp)` | `O(mp² + p³)` |

| Newton's Method (Convergence & Test Fit) | Standard Gradient Descent (Convergence & Test Fit) |
| :---: | :---: |
| ![Newton's Method Results](assets/newton_method_results.png) | ![Gradient Descent Results](assets/gradient_descent_results.png) |

**Key takeaway:** Because linear regression SSE is strictly quadratic, Newton's Method jumps straight to the exact global minimum in one step—and with only 8 features, the `O(p³)` Hessian pseudo-inversion is negligible. Across Newton's standardized weights, **Triglycerides** (`+10.88`), **SGOT** (`+6.50`), and **Sugar** (`+4.78`) were the strongest positive predictors. The modest test R² (`0.160`) reflects the natural limit of a linear model on routine check-up markers without lipid sub-fractions (e.g., LDL/HDL) or lifestyle features.

## Tech Stack

`Python 3` · `NumPy` · `Pandas` · `scikit-learn` · `Matplotlib` · `Seaborn`

## Quick Start

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

- **Run the benchmark notebook:** Copy [`data/data 2 MCU.csv`](data/data%202%20MCU.csv) to the repo root (or update the CSV path in Cell 0 of [`project.ipynb`](project.ipynb)), then open and run [`project.ipynb`](project.ipynb).
- **View slides:** See [`Optimization Methods Presentation.pdf`](Optimization%20Methods%20Presentation.pdf) for the full course presentation.

---

**Team:** Lashka Vimala Zaid, Kreshnayogi Dava Berliansyach (Universitas Gadjah Mada)
