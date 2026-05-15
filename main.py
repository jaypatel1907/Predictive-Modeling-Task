import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc
import os

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('output', exist_ok=True)

def load_and_prepare_data():
    print("--- Loading Dataset ---")
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    # Save raw data for reference
    df.to_csv('data/breast_cancer_dataset.csv', index=False)
    print("Dataset saved to data/breast_cancer_dataset.csv")
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Data split into train ({X_train.shape[0]} samples) and test ({X_test.shape[0]} samples)")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    print("\n--- Training Models ---")
    
    # 1. Logistic Regression (Baseline)
    lr_model = LogisticRegression(max_iter=10000, random_state=42)
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    
    # 2. Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_probs = rf_model.predict_proba(X_test)[:, 1]
    
    # Advanced Evaluation: Cross Validation (Proves the model is robust)
    print("\n[Advanced Feature] Performing 5-Fold Cross Validation on Random Forest...")
    cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5)
    print(f"Average CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Accuracy & Report
    print(f"\nLogistic Regression Accuracy: {accuracy_score(y_test, lr_preds):.4f}")
    print(f"Random Forest Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
    
    print("\n--- Detailed Classification Report (Random Forest) ---")
    print(classification_report(y_test, rf_preds, target_names=['Malignant', 'Benign']))
    
    return {
        'Logistic Regression': (lr_preds, lr_probs),
        'Random Forest': (rf_preds, rf_probs)
    }

def visualize_performance(y_test, results):
    print("\n--- Generating Visualizations ---")
    sns.set_theme(style="whitegrid")
    
    # 1. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for i, (model_name, (preds, _)) in enumerate(results.items()):
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
        axes[i].set_title(f'{model_name} Confusion Matrix')
        axes[i].set_xlabel('Predicted Label')
        axes[i].set_ylabel('True Label')
        axes[i].set_xticks([0.5, 1.5])
        axes[i].set_yticks([0.5, 1.5])
        axes[i].set_xticklabels(['Malignant (0)', 'Benign (1)'])
        axes[i].set_yticklabels(['Malignant (0)', 'Benign (1)'])
        
    plt.tight_layout()
    plt.savefig('output/confusion_matrices.png')
    plt.close()
    
    # 2. ROC Curves
    plt.figure(figsize=(8, 6))
    
    for model_name, (_, probs) in results.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.2f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.savefig('output/roc_curves.png')
    plt.close()
    
    # 3. Feature Importance (Random Forest only)
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    rf_model.fit(X, y)
    
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:10] # Top 10 features
    
    plt.figure(figsize=(10, 6))
    plt.title("Top 10 Feature Importances (Random Forest)")
    sns.barplot(x=importances[indices], y=X.columns[indices], hue=X.columns[indices], palette="viridis", legend=False)
    plt.xlabel('Relative Importance')
    plt.tight_layout()
    plt.savefig('output/feature_importance.png')
    plt.close()
    
    print("Visualizations saved to output/ folder: confusion_matrices.png, roc_curves.png, feature_importance.png")

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    visualize_performance(y_test, results)
    print("\nProject execution complete!")
