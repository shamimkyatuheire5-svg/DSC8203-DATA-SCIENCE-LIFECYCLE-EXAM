"""
DSC8203 Data Science Lifecycle
Script 2: Statistical Modelling, Machine Learning, Tuning, and Evaluation
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss

SEED = 42
np.random.seed(SEED)
ACCESS_PREFIX = "B40082_A12345"

def train_and_evaluate():
    print("--- 1. Loading Data & Group Split ---")
    df = pd.read_csv(f"../data/{ACCESS_PREFIX}_clean.csv")
    
    # GroupShuffleSplit to prevent household leakage
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(df, groups=df["hh_group_id"]))
    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Baseline
    baseline_prob = np.full(len(test_df), train_df["dropout"].mean())
    print(f"Baseline ROC-AUC: {roc_auc_score(test_df['dropout'], baseline_prob):.3f}")

    print("\n--- 2. Statistical Model (Logistic Regression) ---")
    # EXCLUDING log_edu_spend and is_overage_primary to prevent target leakage/separation
    stat_formula = (
        "dropout ~ R07 + C(R02) + C(Residence) + C(region) + E15 + C(Residence):E15 "
        "+ C(HE02) + hh_school_age_count"
    )
    stat_model = smf.logit(stat_formula, data=train_df).fit(
        cov_type="cluster", cov_kwds={"groups": train_df["hh_group_id"]}, disp=False, maxiter=100
    )
    print(stat_model.summary())
    joblib.dump(stat_model, f"../models/{ACCESS_PREFIX}_Stat_model.pkl")

    stat_probs = stat_model.predict(test_df)
    print(f"Stat Model Test ROC-AUC: {roc_auc_score(test_df['dropout'], stat_probs):.3f}")

    print("\n--- 3. Machine Learning Models ---")
    # Fixed Feature List
    feature_cols = ["R07", "R02", "Residence", "region", "E15", "HE02", "hh_school_age_count"]
    num_features = ["R07", "E15", "hh_school_age_count"]
    cat_features = ["R02", "Residence", "region", "HE02"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_features)
    ])

    models = {
        "Regularized_Logit": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "Random_Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=SEED),
        "Gradient_Boosting": GradientBoostingClassifier(random_state=SEED),
    }

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(train_df[feature_cols], train_df["dropout"])
        probs = pipe.predict_proba(test_df[feature_cols])[:, 1]
        print(f"{name} -> Test ROC-AUC: {roc_auc_score(test_df['dropout'], probs):.3f}")

    print("\n--- 4. Hyperparameter Tuning (GroupKFold) ---")
    gkf = GroupKFold(n_splits=5)
    gb_pipe = Pipeline([("prep", preprocessor), ("clf", GradientBoostingClassifier(random_state=SEED))])
    param_dist = {
        "clf__n_estimators": [100, 200, 300],
        "clf__learning_rate": [0.03, 0.05, 0.1],
        "clf__max_depth": [2, 3, 4],
    }
    search = RandomizedSearchCV(gb_pipe, param_dist, n_iter=12, scoring="roc_auc", cv=gkf, random_state=SEED, n_jobs=-1)
    search.fit(train_df[feature_cols], train_df["dropout"], groups=train_df["hh_group_id"])
    best_ml_model = search.best_estimator_
    print(f"Best Params: {search.best_params_}")
    
    joblib.dump(best_ml_model, f"../models/{ACCESS_PREFIX}_ML_model.pkl")
    joblib.dump(best_ml_model, f"../models/{ACCESS_PREFIX}_recommended_model.pkl")

    print("\n--- 5. Final Evaluation & Comparison ---")
    ml_probs = best_ml_model.predict_proba(test_df[feature_cols])[:, 1]
    ml_preds = (ml_probs >= 0.5).astype(int)
    stat_preds = (stat_probs >= 0.5).astype(int)

    comp_table = pd.DataFrame([
        {"Model": "Baseline", "ROC_AUC": 0.500, "F1": 0.0, "Brier": brier_score_loss(test_df["dropout"], baseline_prob)},
        {"Model": "Statistical (Logit)", "ROC_AUC": roc_auc_score(test_df["dropout"], stat_probs), "F1": f1_score(test_df["dropout"], stat_preds), "Brier": brier_score_loss(test_df["dropout"], stat_probs)},
        {"Model": "Tuned Gradient Boosting", "ROC_AUC": roc_auc_score(test_df["dropout"], ml_probs), "F1": f1_score(test_df["dropout"], ml_preds), "Brier": brier_score_loss(test_df["dropout"], ml_probs)}
    ])
    print(comp_table.round(4))

if __name__ == "__main__":
    import os
    os.makedirs("../models", exist_ok=True)
    train_and_evaluate()