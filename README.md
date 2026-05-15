# Predictive Modeling Using Machine Learning

This project demonstrates predictive modeling by building and evaluating machine learning models on a classification dataset.

## Project Overview
The objective is to build a model that predicts outcomes based on given data, focusing on supervised learning and model evaluation techniques. We use the Breast Cancer Wisconsin dataset for a binary classification task.

### Key Features Implemented:
*   **Algorithms Applied:** Logistic Regression (baseline) and Random Forest Classifier.
*   **Advanced Evaluation:** Implemented **K-Fold Cross-Validation (5-Fold)** to prove model robustness and avoid overfitting. Included a detailed **Precision/Recall Classification Report**.
*   **Training & Testing:** The dataset is split into training (80%) and testing (20%) sets to evaluate model accuracy on unseen data.
*   **Performance Visualization:**
    *   **Confusion Matrices:** To visualize true positives, true negatives, false positives, and false negatives.
    *   **ROC Curves:** To evaluate the trade-off between the true positive rate and false positive rate, including AUC (Area Under the Curve) scores.
    *   **Feature Importance:** To identify which features contribute most to the Random Forest model's predictions.

## Folder Structure
*   `main.py`: The main Python script that runs the data loading, model training, and evaluation pipeline.
*   `data/`: Contains the raw dataset used for training (`breast_cancer_dataset.csv`).
*   `output/`: Contains the generated visualizations (`confusion_matrices.png`, `roc_curves.png`, `feature_importance.png`).
*   `requirements.txt`: Python dependencies required to run the project.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Execute the script:
   ```bash
   python main.py
   ```

## Expected Outcome Achieved
Through this project, practical experience in supervised learning, model evaluation, and understanding performance metrics (accuracy, confusion matrix, ROC-AUC) was gained.
