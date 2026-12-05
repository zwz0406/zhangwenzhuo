from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "heart_failure_clinical_records_dataset.csv"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # 1. Data Exploratory & Preprocessing
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    missing_total = int(df.isnull().sum().sum())
    print(f"Missing values total: {missing_total} (no missing values in dataset).")
    print("\nDescriptive statistics:\n", df.describe().T[["count", "mean", "std", "min", "50%", "max"]])
    print(
        "\nOutlier & skew note: Clinical variables like creatinine_phosphokinase (max=7861), "
        "serum_creatinine (max=9.4), and platelets (min=25100, max=850000) are right-skewed with "
        "clinically real extreme cases; all 299 records are retained to preserve high-risk patients."
    )
    print(
        "\nScaling note: StandardScaler is applied only to Logistic Regression and MLP (gradient/distance-based "
        "models sensitive to feature scales), whereas tree ensembles (Random Forest, Gradient Boosting, XGBoost) "
        "use unscaled features because split thresholds are invariant to monotonic scaling."
    )

    # 2. Risk Factor Detection
    corr = df.corr(numeric_only=True)
    print("\nPearson correlation with DEATH_EVENT:\n", corr["DEATH_EVENT"].drop("DEATH_EVENT"))

    t_rows = []
    for col in df.columns:
        if col != "DEATH_EVENT":
            g0 = df.loc[df["DEATH_EVENT"] == 0, col]
            g1 = df.loc[df["DEATH_EVENT"] == 1, col]
            t_stat, p_val = stats.ttest_ind(g0, g1, equal_var=False)
            t_rows.append((col, g0.mean(), g1.mean(), t_stat, p_val))
    t_df = pd.DataFrame(t_rows, columns=["feature", "mean_0", "mean_1", "t_stat", "p_val"]).sort_values("p_val")
    print("\nWelch's t-test results:\n", t_df.to_string(index=False))

    X = df.drop(columns=["DEATH_EVENT"])
    y = df["DEATH_EVENT"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), True),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42), False),
        "Gradient Boosting": (
            GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                eval_metric="logloss",
                random_state=42,
            ),
            False,
        ),
        "MLP (Bonus)": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42), True),
    }

    rf_clf = models["Random Forest"][0]
    rf_clf.fit(X_train, y_train)
    feat_imp = pd.Series(rf_clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nRandom Forest feature importances:\n", feat_imp)
    top3 = feat_imp.head(3).index.tolist()
    print(f"\nTop 3 risk factors: {top3}")
    print(
        "Medical interpretation: Shorter follow-up time reflects earlier event windows; elevated "
        "serum_creatinine indicates impaired renal clearance/cardio-renal strain; lower ejection_fraction "
        "reflects reduced left ventricular pumping efficiency."
    )

    # 3. Probability Prediction & Model Evaluation
    results = []
    probs_dict = {}
    for name, (clf, needs_scale) in models.items():
        x_tr = X_train_scaled if needs_scale else X_train
        x_te = X_test_scaled if needs_scale else X_test
        clf.fit(x_tr, y_train)
        y_pred = clf.predict(x_te)
        y_prob = clf.predict_proba(x_te)[:, 1]
        probs_dict[name] = y_prob
        results.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "AUC": round(roc_auc_score(y_test, y_prob), 4),
            }
        )

    print("\nModel evaluation metrics:\n", pd.DataFrame(results).to_string(index=False))

    sample_patient = pd.DataFrame(
        [
            {
                "age": 72.0,
                "anaemia": 1,
                "creatinine_phosphokinase": 580,
                "diabetes": 0,
                "ejection_fraction": 25,
                "high_blood_pressure": 1,
                "platelets": 220000.0,
                "serum_creatinine": 2.1,
                "serum_sodium": 132,
                "sex": 1,
                "smoking": 0,
                "time": 45,
            }
        ]
    )
    print("\nSample patient predicted death probabilities:")
    for name, (clf, needs_scale) in models.items():
        x_in = scaler.transform(sample_patient) if needs_scale else sample_patient
        p_death = clf.predict_proba(x_in)[0, 1]
        print(f"  - {name}: {p_death:.4f}")

    # 4. Visualizations
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of Heart Failure Clinical Features")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    feat_imp.sort_values().plot(kind="barh", color="steelblue")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, y_prob in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "roc_curves.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()