# ANR-GAE Final Results Portfolio

Below are all the finalized, leakage-free visual results generated from the 20% hold-out test set evaluation. These are ready for inclusion in your research paper.

### 1. Explainable AI via SHAP
This SHAP summary plot explains the global feature importance and directional impact of parameters on the model's predictions.
![SHAP Summary Plot](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/final_shap_global.png)

---

### 2. Confusion Matrix (4-Class)
Demonstrates the raw True Positive / False Positive counts for the `Clean`, `Unclean`, `Polluted`, and `Highly Polluted` categories.
![Confusion Matrix](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/confusion_matrix.png)

---

### 3. Multiclass ROC Curves
Shows the Receiver Operating Characteristic (ROC) for each class, proving that the model discriminates extremely well across all pollution levels (AUC ~0.99 for most classes).
![ROC Curve](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/roc_curve.png)

---

### 4. Final Accuracy Comparison
A direct benchmark showing the GA-Optimized Ensemble (94.71%) strongly outperforming standard baseline models (SVM, RF, HistGBM, LR) evaluated under the exact same stringent testing conditions.
![Accuracy Comparison](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/accuracy_comparison.png)

---

### 5. Precision-Recall Curves (with Average Precision)
The PR curves display the trade-off between precision and recall for the final ensemble, highlighting the Average Precision (AP) for each target class.
![Precision Recall Curves](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/pr_curve.png)

---

### 6. Ablation Study
Tracks the stepwise performance improvement starting from raw baseline ML, adding Noise Removal, and concluding with the GA optimization.
![Ablation Study](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/ablation_study.png)

---

### 7. Feature Correlation Heatmap
A fundamental exploratory data analysis (EDA) graph standard in all water quality papers, displaying the Pearson correlation between the physicochemical and biological parameters.
![Pearson Correlation Matrix](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/correlation_heatmap.png)

---

### 8. Class Distribution
A bar chart demonstrating the sample size across the four Water Quality Index categories, providing context on dataset class imbalance.
![Dataset Class Distribution](/Users/jyotiyadav/.gemini/antigravity/brain/3d133301-607f-438e-ad29-234bbe0e4486/class_distribution.png)
