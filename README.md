# Cholesterol Level Prediction: Optimization Methods Benchmark

A numerical optimization study evaluating and comparing **First-Order Standard Gradient Descent** against **Second-Order Newton's Method** for multivariate linear regression modeling of serum cholesterol levels. Based on the project report *"Cholesterol Level Prediction Model Optimization"*, this study analyzes real-world occupational Medical Check-Up (MCU) data from PT Pupuk Sriwijaya (2020–2025 cohort), investigating convergence dynamics, loss trajectories, and curvature-informed step updates on a Sum of Squared Errors (SSE) objective function.

---

## 📸 Visual Results & Optimization Showdown

### Convergence Trajectory & Feature Correlation

| Convergence Race: Gradient Descent vs. Newton's Method | Clinical Feature Correlation with Cholesterol |
| :---: | :---: |
| ![Optimization Showdown](assets/optimization_showdown.png) | ![Feature Correlation](assets/feature_correlation.png) |
| *Newton's Method reaches optimal minimum in 1 step; GD requires hundreds of iterations* | *Top correlated predictors: Triglycerides ($r \approx 0.38$), Liver enzymes, and Sugar* |

### Model Predictions & Cost Minimization

| Newton's Method (Second-Order) | Standard Gradient Descent (First-Order) |
| :---: | :---: |
| ![Newton's Method Results](assets/newton_method_results.png) | ![Gradient Descent Results](assets/gradient_descent_results.png) |
| *Immediate convergence; Testing MSE = 1,123.23* | *Gradual asymptotic descent; Testing MSE = 1,248.10* |

---

## 🚀 Features & Highlights

* **First-Order vs. Second-Order Optimization:** Direct empirical and mathematical comparison between first-order steepest descent ($\nabla J$) and second-order curvature-guided updates using the Hessian matrix ($H = \nabla^2 J$).
* **Instantaneous 1-Step Quadratic Convergence:** Demonstrates that on a convex quadratic loss surface (such as the Sum of Squared Errors on a linear model), the Hessian matrix $H = 2X^T X$ captures the exact global curvature everywhere. Consequently, Newton's Method solves for the exact global minimum in **precisely one iteration** ($t=1$).
* **Real-World Clinical Data Preprocessing:**
  * **Unit Re-scaling:** Corrects anomalous raw data scale entries (e.g. weight entered as 650 instead of 65.0 kg; height entered as 1600 instead of 1.60 m).
  * **String Parsing:** Extracts systolic blood pressure (`BP_Systolic`) from composite clinical text strings (e.g., `"120/80"` $\rightarrow$ `120`).
  * **Physiological Outlier Cleaning:** Filters out non-physiological extremes ($\text{Cholesterol} < 500$ mg/dL, $\text{BMI} < 50$).
* **Hybrid Feature Selection (Statistical & Clinical):** Combines top correlation-ranked biochemical markers (`Triglycerides`, `GAMMA_GT`, `SGOT`, `SGPT`, `Sugar`, `Uric_Acid`) with clinically grounded metabolic syndrome drivers (`BMI`, `BP_Systolic`).
* **Vectorized Scratch Implementations:** Built from scratch using vectorized NumPy matrix routines and the Moore-Penrose pseudo-inverse (`np.linalg.pinv`) for numerical stability.

---

## 🛠️ Tech Stack & Dependencies

* **Python 3**
* **NumPy (`numpy`)** — Matrix dot products (`@`, `dot()`), vectorized gradients, Hessian computation ($2X^T X$), and pseudo-inversion (`np.linalg.pinv`)
* **Pandas (`pandas`)** — Health informatics data ingestion, string parsing, datetime filtering, and feature engineering
* **Matplotlib (`matplotlib.pyplot`)** & **Seaborn (`seaborn`)** — Loss convergence curves, actual vs. predicted scatter plots, and correlation bar charts
* **Scikit-Learn (`sklearn.model_selection`)** — Reproducible 70/30 train/test holdout partitioning

---

## 📂 Project Architecture

```plaintext
Optimization_Method/
├── assets/                                      # Optimization convergence & correlation charts
│   ├── feature_correlation.png
│   ├── gradient_descent_results.png
│   ├── newton_method_results.png
│   └── optimization_showdown.png
├── data/                                        # Occupational health check-up datasets
│   ├── data 1 Daily Activity.xlsx
│   ├── data 2 MCU.csv                           # Primary MCU dataset (PT Pupuk Sriwijaya)
│   ├── data 2 MCU.xlsx
│   └── data 3 access point.zip
├── Optimization Methods Presentation.pdf        # Academic project presentation slides
├── project.ipynb                                # Primary Jupyter notebook
├── .gitignore                                   # Git ignore rules
└── README.md                                    # Project documentation
```

### Mathematical Formulations

#### 1. Objective Function (Sum of Squared Errors)

For a multivariate linear regression model $\hat{y} = X\theta$ with $m$ samples and $p$ features, the objective function $J(\theta)$ is defined as:

$$J(\theta) = \sum_{i=1}^{m} (X_i \theta - y_i)^2 = (X\theta - y)^T (X\theta - y)$$

#### 2. Standard Gradient Descent (First-Order)

Standard Gradient Descent updates parameters in the opposite direction of the gradient vector:

* **Gradient Vector (First Derivative):**
  $$\nabla J(\theta) = 2 X^T (X\theta - y)$$
* **Update Step:**
  $$\theta^{(t+1)} = \theta^{(t)} - \alpha \nabla J(\theta)$$
* **Learning Rate:** Fixed at $\alpha = 10^{-6}$ ($0.000001$) to maintain numerical stability.

#### 3. Newton's Method (Second-Order)

Newton's Method incorporates second-order partial derivatives via the Hessian matrix:

* **Hessian Matrix (Second Derivative / Curvature):**
  $$H = \nabla^2 J(\theta) = 2 X^T X$$
* **Newton-Raphson Step:**
  $$\theta^{(t+1)} = \theta^{(t)} - H^{-1} \nabla J(\theta)$$
* **One-Step Convergence Property:** Because $J(\theta)$ is strictly quadratic, the second-order Taylor expansion is exact everywhere:
  $$J(\theta + \Delta\theta) = J(\theta) + \nabla J(\theta)^T \Delta\theta + \frac{1}{2}\Delta\theta^T H \Delta\theta$$
  Setting the gradient of the expansion to zero yields $\Delta\theta = -H^{-1}\nabla J(\theta)$, jumping directly to the optimal stationary point in a single step.

---

## 📊 Evaluation & Benchmark Results

### Optimization Benchmark (70/30 Split on 2024 MCU Cohort)

| Metric / Parameter | Standard Gradient Descent | Newton's Method | Performance Comparison |
| :--- | :---: | :---: | :--- |
| **Optimization Order** | First-Order ($\nabla J$) | Second-Order ($\nabla J, H$) | Newton utilizes complete curvature information |
| **Convergence Speed** | 1,000 iterations (gradual) | **1 iteration** | **Instant global convergence on quadratic loss** |
| **Initial Cost (SSE)** | 57,660,007.33 | 57,660,007.33 | Identical initial random parameter weights |
| **Final Training Cost (SSE)** | 1,847,642.83 | **1,631,574.87** | **Newton reaches lower final cost (-11.7%)** |
| **Testing MSE (30% Holdout)** | 1,248.10 | **1,123.23** | **10.0% lower generalization error** |
| **Testing $R^2$ Score** | 0.0668 | **0.1601** | Higher explained variance |
| **Per-Iteration Cost** | $\mathcal{O}(mp)$ operations | $\mathcal{O}(mp + p^3)$ operations | Newton requires matrix inversion $H^{-1}$ |

### Optimized Model Weights ($\theta$)

| Feature | Gradient Descent Weight | Newton's Method Weight | Clinical Interpretation |
| :--- | :---: | :---: | :--- |
| **Intercept** | `187.59` | `199.85` | Baseline expected total cholesterol (mg/dL) |
| **BMI** | `-0.029` | `+0.120` | Adiposity index contribution |
| **BP_Systolic** | `+0.963` | `+0.601` | Arterial pressure indicator |
| **Sugar** | `+3.941` | `+4.778` | Fasting blood glucose correlation |
| **Uric_Acid** | `+1.719` | `+1.502` | Metabolic purine breakdown |
| **Triglycerides** | `+10.095` | `+10.885` | **Strongest positive predictor** |
| **SGOT** | `+2.496` | `+6.496` | Liver enzyme marker (AST) |
| **SGPT** | `+0.197` | `-3.222` | Liver enzyme marker (ALT) |
| **GAMMA_GT** | `+2.115` | `+1.595` | Biliary system & hepatic function |

---

## 🚀 Getting Started

### Prerequisites

Install the required Python packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn openpyxl
```

### Dataset

The project utilizes employee Medical Check-Up records from PT Pupuk Sriwijaya, located in [`data/`](data):
* `data 2 MCU.csv`: Primary dataset containing demographic, physical, and laboratory test metrics from 2020 to 2025.

### Running the Notebook

1. Navigate to the project directory:
   ```bash
   cd Optimization_Method
   ```
2. Launch Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook project.ipynb
   ```
3. Execute all cells to run data cleaning, compute feature correlations, fit both optimization routines, and plot the comparative convergence curves.

---

## 👥 Authors

* **Kreshnayogi Dava Berliansyach**
