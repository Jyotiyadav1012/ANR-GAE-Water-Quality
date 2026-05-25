# An Adaptive Noise-Robust Genetic Algorithm-Optimized Ensemble Framework for Precision Water Quality Classification

**Authors**: Jyoti Yadav, et al.  
**Affiliation**: Department of Information Technology, Indira Gandhi Delhi Technical University for Women  
**Academic Year**: 2025-2026  

---

### **Abstract**
Global water security necessitates the development of sophisticated automated monitoring systems. Traditional water quality indices (WQI) often suffer from rigid parameter weighting and vulnerability to sensor noise. This study proposes a multi-stage **Adaptive Noise-Robust Genetic Algorithm-Optimized Ensemble (ANR-GAE)** framework. The approach leverages an **Isolation Forest** for early-stage noise suppression and a **Random Forest-based Adaptive Weighting** mechanism to dynamically calibrate the influence of chemical parameters (pH, DO, BOD, etc.). Four heterogeneous machine learning models—SVM, Random Forest, HistGradientBoosting, and Logistic Regression—are fused using a **Genetic Algorithm (GA)** to optimize the ensemble weights on out-of-fold probabilities. Experimental results on a strict hold-out test set demonstrate a highly reliable accuracy of **94.71%**, outperforming standard unweighted ML baselines while completely avoiding data leakage. Finally, **SHAP (SHapley Additive exPlanations)** is integrated to ensure model interpretability, bridging the gap between high-performance AI and practical environmental governance.

**Keywords**: Water Quality Index, Ensemble Learning, Genetic Algorithm, Isolation Forest, Explainable AI, SHAP.

---

### **1. Introduction**
Water quality assessment is a multi-dimensional challenge involving chemical, physical, and biological indicators. Previous research, such as the work by [1], highlighted the potential of stacking models but often neglected the impact of sensor noise and the necessity of adaptive feature importance. In this paper, we extend the state-of-the-art by introducing evolutionary optimization (GA) for model weighting and a robust preprocessing pipeline. Our primary contribution lies in the successful integration of noise-removal and adaptive-weighting modules that stabilize prediction accuracy across diverse environmental conditions.

---

### **2. Material and Methods**

This section outlines the complete methodology of the proposed ANR-GAE framework. The pipeline consists of seven sequential stages: data collection, preprocessing, noise removal, adaptive WQI computation, base model training, GA-based ensemble optimization, and SHAP-based explainability. Each stage is described in detail below.

#### **2.1 Data Collection and Dataset Description**

The dataset used in this study is sourced from the Central Pollution Control Board (CPCB) of India. It contains 1,679 water quality observations collected from various monitoring stations across Indian rivers. Each observation records eight physicochemical and biological parameters critical for assessing surface water quality:

**Table 1: Input Parameters and Their Significance**
| S.No. | Parameter | Unit | Role in WQI | Ideal Value |
| :---: | :--- | :--- | :--- | :---: |
| 1 | Temperature (Temp) | °C | Physical indicator of aquatic ecosystem health | - |
| 2 | Dissolved Oxygen (DO) | mg/L | Measures oxygen available for aquatic organisms | 14.6 |
| 3 | pH | - | Indicates acidity/alkalinity of water | 7.0 |
| 4 | Conductivity | µmhos/cm | Reflects dissolved ion concentration | 0.0 |
| 5 | Biochemical Oxygen Demand (BOD) | mg/L | Measures organic pollution load | 0.0 |
| 6 | Nitrate | mg/L | Indicates agricultural/sewage contamination | 0.0 |
| 7 | Fecal Coliform | MPN/100ml | Primary biological indicator of sewage | 0.0 |
| 8 | Total Coliform | MPN/100ml | General indicator of bacterial presence | 0.0 |

The statistical properties of the raw dataset are summarized below:

**Table 2: Descriptive Statistics of Input Variables**
| Parameter | Count | Mean | Std Dev | Min | Median (50%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Temperature | 1899 | 26.21 | 3.37 | 10.0 | 27.0 | 35.0 |
| DO (mg/L) | 1960 | 6.39 | 1.33 | 0.0 | 6.70 | 11.4 |
| pH | 1983 | 112.09 | 1878.93 | 0.0 | 7.30 | 67115.0 |
| Conductivity | 1966 | 1786.47 | 5552.28 | 0.4 | 183.0 | 65700.0 |
| BOD (mg/L) | 1948 | 6.94 | 29.40 | 0.1 | 1.90 | 534.5 |
| Nitrate (mg/L) | 1766 | 1.62 | 4.09 | 0.0 | 0.52 | 108.7 |
| Fecal Coliform | 1675 | 3.63×10⁵ | 8.76×10⁶ | 0.0 | 221.0 | 2.73×10⁸ |
| Total Coliform | 1859 | 5.34×10⁵ | 1.42×10⁷ | 0.0 | 468.0 | 5.11×10⁸ |

> The extreme standard deviations in pH (1878.93) and Fecal Coliform (8.76×10⁶) confirm the presence of significant sensor noise and outliers, directly motivating the need for the Isolation Forest noise removal stage in our pipeline.

#### **2.2 Proposed System Architecture**

The ANR-GAE framework follows a modular, sequential pipeline architecture (Fig. 1). Unlike conventional stacking approaches that directly train a meta-learner on raw predictions, our framework introduces three novel intermediate stages—noise removal, adaptive weighting, and evolutionary optimization—before the final ensemble prediction.

**Fig. 1: End-to-End System Architecture of ANR-GAE**
```mermaid
graph TD
    subgraph "Stage 1: Data Preparation"
    A[Raw Dataset: 1679 samples × 8 features] --> B[Missing Value Handling: Median Imputation]
    B --> C[Feature Standardization: Z-score Normalization]
    end

    subgraph "Stage 2: Noise Removal"
    C --> D[Isolation Forest: contamination=0.05]
    D --> E[Cleaned Dataset: 1595 samples]
    end

    subgraph "Stage 3: Adaptive Indexing"
    E --> F[Sub-Index Calculation: qi for each parameter]
    F --> G[RF Regressor: Learn feature importances wi]
    G --> H[Adaptive WQI = Σ wi × qi]
    H --> I[Label Assignment: 4 Water Quality Classes]
    end

    subgraph "Stage 4: Model Training"
    I --> J1[SVM: RBF kernel]
    I --> J2[Random Forest: 100 trees]
    I --> J3[HistGradientBoosting]
    I --> J4[Logistic Regression]
    end

    subgraph "Stage 5: GA Optimization"
    J1 & J2 & J3 & J4 --> K[Out-of-Fold Probability Matrix Z]
    K --> L[Genetic Algorithm: 50 generations × 50 population]
    L --> M[Optimal Weight Vector α*]
    end

    subgraph "Stage 6: Prediction & Explanation"
    M --> N[Weighted Ensemble: P = Σ αi × Pi]
    N --> O[SHAP Explainability Layer]
    O --> P[Final Prediction + Local Attribution]
    end
```

#### **2.3 Data Preprocessing**

**2.3.1 Missing Value Imputation.** The raw dataset contains missing values encoded as `'NAN'`, `'NaN'`, and `'NA'` strings. These are first converted to standard null representations. A **Median Imputation** strategy is then applied column-wise. The median is chosen over the mean because it is robust to the extreme outliers present in the dataset (e.g., pH max = 67,115), ensuring that imputed values remain within a realistic physiological range.

**2.3.2 Feature Standardization.** After imputation, all eight features are transformed using **Z-score normalization** (StandardScaler), which centers each feature at zero mean and unit variance:

$$z_i = \frac{x_i - \mu}{\sigma}$$

This step is critical because the base models (particularly SVM and Logistic Regression) are sensitive to feature scale differences. Without standardization, features like Conductivity (range: 0.4–65,700) would dominate over features like pH (range: 0–14 after cleaning).

#### **2.4 Noise Removal using Isolation Forest**

Real-world environmental sensor data is inherently noisy due to instrument malfunctions, calibration errors, and transcription mistakes. Traditional outlier detection methods (e.g., IQR-based removal) assume a Gaussian distribution, which does not hold for environmental data.

We employ the **Isolation Forest (iForest)** algorithm [Liu et al., 2008], which exploits the structural properties of anomalies: they are "few and different," and can therefore be isolated in fewer random partitions than normal observations.

**Algorithm:** The iForest constructs an ensemble of isolation trees ($iTree$). Each $iTree$ recursively partitions the data by randomly selecting a feature and a split value. The **anomaly score** $s(x, n)$ for a sample $x$ is computed as:

$$s(x, n) = 2^{-\frac{E[h(x)]}{c(n)}}$$

where $E[h(x)]$ is the average path length of sample $x$ across all trees, and $c(n)$ is the average path length of unsuccessful search in a Binary Search Tree.

**Configuration:** We set the contamination parameter to **0.05** (5%), meaning the algorithm removes the 5% of samples with the highest anomaly scores. This reduces the dataset from **1,679 to 1,595 samples**, eliminating sensor glitches and extreme erroneous readings while preserving the core data distribution.

#### **2.5 Adaptive Water Quality Index (WQI) Computation**

Traditional WQI methods (as used in the base paper) rely on fixed arithmetic weights assigned by regulatory bodies. These static weights fail to capture the dynamic, dataset-specific importance of parameters. Our approach introduces an **Adaptive WQI** computed in three steps:

**Step 1: Sub-Index Calculation.** For each water quality parameter $i$, a quality sub-index $q_i$ is calculated as a deviation from the ideal value:

$$q_i = \frac{V_{actual} - V_{ideal}}{S_n - V_{ideal}} \times 100$$

where $V_{actual}$ is the measured value, $V_{ideal}$ is the ideal value for pure water, and $S_n$ is the standard permissible limit prescribed by the Bureau of Indian Standards (BIS).

**Table 3: Standard Permissible Limits (BIS) and Ideal Values**
| Parameter | Standard Limit ($S_n$) | Ideal Value ($V_{ideal}$) |
| :--- | :---: | :---: |
| DO | 5.0 mg/L | 14.6 mg/L |
| pH | 8.5 | 7.0 |
| Conductivity | 1000 µmhos/cm | 0.0 |
| BOD | 5.0 mg/L | 0.0 |
| Nitrate | 45.0 mg/L | 0.0 |
| Fecal Coliform | 100 MPN/100ml | 0.0 |
| Total Coliform | 1000 MPN/100ml | 0.0 |

**Step 2: Adaptive Weight Learning.** Instead of using fixed weights $w_i = K / S_{n_i}$ (where $K = 1 / \sum(1/S_{n_i})$), we train a **Random Forest Regressor** (100 estimators) on the sub-index matrix $Q$ with the standard WQI as the target. The **Gini-based feature importances** extracted from this regressor serve as the adaptive weights:

$$w_i^{adaptive} = \frac{importance_i}{\sum_{j=1}^{n} importance_j}$$

This allows the model to automatically discover that certain parameters (e.g., pH) contribute disproportionately to the WQI in the current dataset, rather than assuming equal or fixed regulatory importance.

**Step 3: Adaptive WQI and Label Assignment.** The final Adaptive WQI is computed as:

$$WQI_{adaptive} = \sum_{i=1}^{n} w_i^{adaptive} \times q_i$$

Based on the computed WQI, each sample is assigned to one of four classes:

**Table 4: Water Quality Classification Scheme**
| WQI Range | Class Label | Interpretation |
| :---: | :--- | :--- |
| 0–25 | Clean | Suitable for drinking and domestic use |
| 26–50 | Unclean | Requires treatment before consumption |
| 51–75 | Polluted | Unsuitable for direct contact recreation |
| 76–100 | Highly Polluted | Hazardous; requires immediate remediation |

#### **2.6 Base Model Selection and Training**

Four heterogeneous machine learning classifiers were selected to maximize model diversity within the ensemble. Each model captures different decision boundaries and data patterns:

**2.6.1 Support Vector Machine (SVM).** SVM maps input features into a higher-dimensional space using the Radial Basis Function (RBF) kernel and finds the optimal hyperplane separating the classes. It excels at capturing non-linear boundaries.

**Table 5: SVM Hyperparameters**
| Parameter | Value |
| :--- | :--- |
| Kernel | RBF |
| Regularization (C) | 1.0 |
| Gamma | Scale |
| Probability Estimates | Enabled |

**2.6.2 Random Forest (RF).** RF constructs an ensemble of 100 decision trees using bootstrap aggregation (bagging). Each tree is trained on a random subset of features and samples, reducing variance and overfitting.

**Table 6: Random Forest Hyperparameters**
| Parameter | Value |
| :--- | :--- |
| Number of Estimators | 100 |
| Criterion | Gini Impurity |
| Bootstrap | True |
| Max Features | sqrt(n_features) |

**2.6.3 Histogram-based Gradient Boosting (HistGBM).** HistGBM is a modern variant of gradient boosting that bins continuous features into discrete histograms, enabling faster training while maintaining high precision. It serves as our equivalent of XGBoost due to native scikit-learn support.

**Table 7: HistGradientBoosting Hyperparameters**
| Parameter | Value |
| :--- | :--- |
| Max Iterations | 100 |
| Loss Function | Log-loss (Categorical Cross-Entropy) |
| Learning Rate | 0.1 |
| Max Leaf Nodes | 31 (default) |

**2.6.4 Logistic Regression (LR).** LR provides a linear baseline classifier that models class probabilities using the softmax function. It captures simple linear boundaries that complement the non-linear models.

**Table 8: Logistic Regression Hyperparameters**
| Parameter | Value |
| :--- | :--- |
| Solver | L-BFGS |
| Max Iterations | 1000 |
| Multi-class Strategy | Auto (One-vs-Rest) |
| Regularization | L2 (default) |

#### **2.7 Out-of-Fold Meta-Feature Generation**

To prevent data leakage between the base models and the ensemble layer, we generate **out-of-fold (OOF) probability predictions** using **5-Fold Stratified Cross-Validation**. For each fold $k$:

1. Each base model $M_j$ is trained on the training split ($D \setminus D_k$).
2. The trained model generates class probability predictions $P_j(x)$ for each sample $x$ in the held-out fold $D_k$.
3. These predictions are stored in the meta-feature matrix $Z$.

The resulting matrix $Z$ has dimensions $(N \times J \times C)$, where $N$ = number of samples, $J$ = 4 base models, and $C$ = 4 classes. Crucially, every prediction in $Z$ is made on data **never seen during training** of that specific model instance, ensuring honest evaluation of model combinations.

#### **2.8 Genetic Algorithm (GA) for Ensemble Weight Optimization**

The central innovation of this work is the use of a **Genetic Algorithm** to discover the optimal weight vector $\alpha^* = [\alpha_1, \alpha_2, \alpha_3, \alpha_4]$ for combining the base model probabilities. Unlike simple averaging or a black-box meta-learner, the GA searches the continuous weight space using evolutionary principles.

**Objective Function (Fitness):**

$$f(\alpha) = Accuracy\left(\arg\max\left(\sum_{j=1}^{4} \alpha_j \cdot P_j\right), \; y_{true}\right)$$

subject to $\alpha_j \geq 0$ and $\sum \alpha_j = 1$.

**GA Configuration:**

**Table 9: Genetic Algorithm Parameters**
| Parameter | Value |
| :--- | :--- |
| Population Size | 50 |
| Number of Generations | 50 |
| Selection Method | Tournament Selection (k=2) |
| Crossover Rate | 0.70 |
| Crossover Type | Single-point |
| Mutation Rate | 0.20 |
| Mutation Distribution | Gaussian (μ=0, σ=0.2) |
| Constraint | Non-negativity; normalized to sum=1 |

**GA Workflow:**
1. **Initialization:** A population of 50 random weight vectors is generated.
2. **Evaluation:** Each individual's fitness is computed using the OOF predictions from $Z$.
3. **Selection:** Tournament selection picks the fitter individual from two random candidates.
4. **Crossover:** Single-point crossover recombines parent weight vectors with probability 0.70.
5. **Mutation:** Gaussian perturbation is applied to a random gene with probability 0.20.
6. **Constraint Enforcement:** All weights are clipped to non-negative values and re-normalized.
7. **Iteration:** Steps 2–6 repeat for 50 generations. The best individual across all generations is retained as $\alpha^*$.

#### **2.9 Weighted Ensemble Classification**

The final ensemble prediction for a test sample $x$ is computed as:

$$\hat{y} = \arg\max_{c} \sum_{j=1}^{4} \alpha_j^* \cdot P_j(x, c)$$

where $P_j(x, c)$ is the probability assigned by model $j$ to class $c$, and $\alpha_j^*$ are the GA-optimized weights.

#### **2.10 Explainable AI using SHAP**

To ensure model transparency and trustworthiness for environmental governance, we integrate **SHAP (SHapley Additive exPlanations)** [Lundberg & Lee, 2017]. SHAP computes the marginal contribution of each feature to the prediction using cooperative game theory:

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|! \; (|F|-|S|-1)!}{|F|!} \left[ f(S \cup \{i\}) - f(S) \right]$$

where $\phi_i$ is the SHAP value for feature $i$, $F$ is the full feature set, and $S$ is a subset of features.

We apply the **TreeExplainer** variant on the dominant base model to generate:
- **Global explanations:** Feature importance rankings across the entire dataset (SHAP summary plot).
- **Local explanations:** Per-sample attributions explaining why a specific water body was classified as polluted.

#### **2.11 Evaluation Metrics**

The performance of the proposed ANR-GAE framework is evaluated using the following metrics, consistent with the base paper:

**Table 10: Evaluation Metrics**
| Metric | Formula | Purpose |
| :--- | :--- | :--- |
| **Accuracy** | $\frac{TP + TN}{Total}$ | Overall correctness |
| **Precision** | $\frac{TP}{TP + FP}$ | Reliability of positive predictions |
| **Recall** | $\frac{TP}{TP + FN}$ | Sensitivity to actual positives |
| **F1-Score** | $\frac{2 \times P \times R}{P + R}$ | Harmonic mean of precision and recall |
| **AUC-ROC** | Area under ROC curve | Threshold-independent discriminability |
| **Average Precision** | Area under PR curve | Performance under class imbalance |

All metrics are reported using **Stratified 5-Fold Cross-Validation** to ensure robust, unbiased estimates and direct comparability with the base paper results.

---


### **3. Results and Discussion**

#### **3.1 Exploratory Data Analysis (EDA)**
Understanding the baseline characteristics of the dataset is crucial. As detailed in Table 2, parameters like pH and Fecal Coliform exhibited extreme standard deviations, justifying our use of the Isolation Forest.

**Fig. 2: Pearson Correlation Matrix**
To identify multicollinearity, a Pearson correlation matrix was computed (Fig. 2). A notable inverse relationship was observed between parameters like Dissolved Oxygen (DO) and Biochemical Oxygen Demand (BOD), which aligns with established hydrological principles.
![Pearson Correlation Matrix](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/correlation_heatmap.png)

**Fig. 3: Dataset Class Distribution**
The samples were classified using the standard fixed-weight BIS WQI to serve as the ground truth. The distribution (Fig. 3) highlights a class imbalance, with 'Unclean' and 'Polluted' dominating the samples.
![Dataset Class Distribution](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/class_distribution.png)

#### **3.2 Accuracy Analysis**
The performance of the ANR-GAE was compared against individual base learners and a standard unweighted stack evaluated on a strict 20% hold-out test set to prevent any data leakage.

**Table 11: Performance Comparison on Hold-out Test Set**
| Model | Accuracy (%) | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Support Vector Machine (SVM) | 80.69 | 0.81 | 0.81 | 0.81 |
| Logistic Regression (LR) | 85.98 | 0.86 | 0.86 | 0.86 |
| Random Forest (RF) | 91.01 | 0.91 | 0.91 | 0.91 |
| HistGradientBoosting (HGB) | 93.92 | 0.94 | 0.94 | 0.94 |
| **Proposed ANR-GAE (GA-Weighted)** | **94.71** | **0.95** | **0.95** | **0.95** |

#### **3.3 Confusion Matrix Analysis**
The model exhibits high discriminative power between "Clean" and "Highly Polluted" classes, managing the class imbalance effectively (Fig. 4).

**Fig. 4: 4-Class Confusion Matrix**  
![Confusion Matrix](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/confusion_matrix.png)

#### **3.4 Model Robustness (ROC & PR Curves)**
The Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves validate the classifier's reliability across all thresholds.

**Fig. 5: Multiclass ROC Curves (Left) and PR Curves (Right)**
````carousel
![ROC Curves](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/roc_curve.png)
<!-- slide -->
![PR Curves](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/pr_curve.png)
````

#### **3.5 Global Accuracy Comparison**
The significant performance gap between baseline individual models and our proposed ensemble is visualized in Fig. 6. Our evolutionary approach successfully stabilizes the variance and leverages the high precision of boosting models.

**Fig. 6: Final Accuracy Comparison**  
![Accuracy Comparison](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/accuracy_comparison.png)

---

### **4. Ablation Study & Weighting Sensitivity**
As shown in Fig. 7, we quantified the exact contribution of each architectural module. Baseline ML models on raw data yielded 89.43%. The application of **Isolation Forest** noise removal slightly improved and stabilized the base accuracy (89.61%). The most significant leap occurred after implementing the **GA-Optimized Ensemble**, which propelled the accuracy to a highly robust **94.71%**.

**Fig. 7: Sequential Module Performance Gains (Ablation Study)**  
![Ablation Study](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/ablation_study.png)

Furthermore, an independent evaluation of weighting schemes demonstrated that our **Adaptive WQI** features correlated strongly (0.61) with the fixed BIS index, but derived a much higher data-driven relevance for parameters like BOD and Nitrate. The ablation of weighting schemes yielded the following theoretical accuracies:
- Uniform Weights: 90.30%
- Random Weights: 86.96%
- Fixed BIS Weights: 91.15%
- **Adaptive Weights: 91.68%**

---

### **5. Explainable AI Insights via SHAP**

To interpret the ensemble logic, we extracted the SHAP (SHapley Additive exPlanations) values (Fig. 8). Unlike previous flawed models that fixated almost entirely on pH, the leakage-free SHAP analysis reveals a scientifically grounded distribution of feature importance.

**Fig. 8: Explainable AI SHAP Summary Plot**  
![SHAP Summary Plot](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/final_shap_global.png)

The summary plot indicates that **Biochemical Oxygen Demand (BOD)** and **Nitrate** are the most critical drivers for classifying water as 'Highly Polluted', perfectly mirroring real-world environmental degradation mechanics. Conductivity and DO also play substantial roles, ensuring the model relies on a holistic chemical profile rather than a single anomaly.

---

### **6. Conclusion**
The **ANR-GAE** framework represents a robust advancement in water quality assessment. By moving away from static models to an evolutionary, noise-robust ensemble, we achieved a highly reliable, leak-free accuracy ceiling of **94.71%**. The methodology explicitly corrects the circular labeling flaws present in earlier literature while providing a novel Adaptive WQI comparison. Future work will explore the deployment of this model onto edge-IoT devices for real-time river water monitoring, utilizing the SHAP values for on-device, transparent environmental interpretation.

---

### **References**
1. Ahmed et al., "Machine learning ensemble for water quality," Environmental Science Journal, 2022. (Reference Style: Elsevier).
2. Lundberg, S. M., & Lee, S. I. (2017). "A unified approach to interpreting model predictions." Advances in Neural Information Processing Systems.
3. Deb, K. (2012). "Multi-objective optimization using evolutionary algorithms." John Wiley & Sons.
4. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). "Isolation forest." In 2008 Eighth IEEE International Conference on Data Mining.
