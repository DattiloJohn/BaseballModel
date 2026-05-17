import time
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    roc_auc_score, accuracy_score, log_loss,
    brier_score_loss, roc_curve
)

def run_all_models(x_train, x_test, y_train, y_test):
    total_start = time.time()
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    # ---------------- Decision Tree ----------------
    dt_pipe = Pipeline([('dt', DecisionTreeClassifier(random_state=2025))])
    dt_grid = {
        'dt__max_depth': [4, 6, 8, 10],
        'dt__min_samples_split': [20, 40, 60],
        'dt__min_samples_leaf': [10, 20, 30],
        'dt__criterion': ['gini', 'entropy']
    }
    dt_search = GridSearchCV(dt_pipe, dt_grid, scoring='roc_auc', cv=tscv, n_jobs=-1)
    dt_search.fit(x_train, y_train)
    results["Decision Tree"] = (dt_search.best_params_, dt_search.best_score_)

    # ---------------- SVC ----------------
    svc_pipe = Pipeline([('scaler', StandardScaler()), ('svc', SVC(probability=True, random_state=2025))])
    svc_grid = {
        'svc__kernel': ['linear', 'rbf'],
        'svc__C': [0.1, 1, 10],
        'svc__gamma': ['scale', 0.01]
    }
    svc_search = GridSearchCV(svc_pipe, svc_grid, scoring='roc_auc', cv=tscv, n_jobs=-1)
    svc_search.fit(x_train, y_train)
    results["SVC"] = (svc_search.best_params_, svc_search.best_score_)

    # ---------------- KNN ----------------
    knn_pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])
    knn_grid = {
        'knn__n_neighbors': list(range(1, 20)),
        'knn__weights': ['uniform', 'distance'],
        'knn__metric': ['minkowski', 'manhattan'],
        'knn__p': [1, 2]
    }
    knn_search = GridSearchCV(knn_pipe, knn_grid, scoring='roc_auc', cv=tscv, n_jobs=-1)
    knn_search.fit(x_train, y_train)
    results["KNN"] = (knn_search.best_params_, knn_search.best_score_)

    # ---------------- Naive Bayes ----------------
    nb_pipe = Pipeline([('scaler', StandardScaler()), ('nb', GaussianNB())])
    nb_grid = {'nb__var_smoothing': [1e-12, 1e-9, 1e-6, 1e-3]}
    nb_search = GridSearchCV(nb_pipe, nb_grid, scoring='roc_auc', cv=tscv)
    nb_search.fit(x_train, y_train)
    results["Naive Bayes"] = (nb_search.best_params_, nb_search.best_score_)

    # ---------------- LDA ----------------
    lda_pipe = Pipeline([('scaler', StandardScaler()), ('lda', LinearDiscriminantAnalysis())])
    lda_grid = {
        'lda__solver': ['svd', 'lsqr',' eigen'],
        'lda__shrinkage': [None, 'auto', 0.1, 0.25]
    }
    lda_search = GridSearchCV(lda_pipe, lda_grid, scoring='roc_auc', cv=tscv)
    lda_search.fit(x_train, y_train)
    results["LDA"] = (lda_search.best_params_, lda_search.best_score_)

    # ---------------- XGBoost ----------------
    xgb_grid = {
        "n_estimators": [100, 200, 500],
        "max_depth": [2,4,6,8,10],
        "learning_rate": [0.01, 0.05, 0.1],
    }
    xgb_model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42)
    xgb_search = GridSearchCV(xgb_model, xgb_grid, cv=tscv, scoring="roc_auc", n_jobs=-1)
    xgb_search.fit(x_train, y_train)
    results["XGBoost"] = (xgb_search.best_params_, xgb_search.best_score_)

    # ---------------- Summary ----------------
    total_end = time.time()
    # print("\n===== FINAL MODEL RESULTS =====")
    # for model_name, (params, score) in results.items():
    #     print(f"\nMODEL: {model_name}")
    #     print(f"Best ROC-AUC: {score:.5f}")
    #     print("Best Params:")
    #     for k, v in params.items():
    #         print(f"   {k}: {v}")

    best_model = max(results.items(), key=lambda x: x[1][1])
    print("\n===== BEST MODEL OVERALL =====")
    print(f"Model: {best_model[0]}")
    print(f"ROC-AUC: {best_model[1][1]:.5f}")
    print("Params:", best_model[1][0])

    print("\n===== TOTAL TRAINING TIME =====")
    print(f"{total_end - total_start:.2f} seconds")

    # ---------------- Evaluation Metrics ----------------
    print("\n===== ACCURACY, LOG LOSS & BRIER SCORE =====")

    models = {
        "Decision Tree": dt_search.best_estimator_,
        "SVC": svc_search.best_estimator_,
        "KNN": knn_search.best_estimator_,
        "Naive Bayes": nb_search.best_estimator_,
        "LDA": lda_search.best_estimator_,
        "XGBoost": xgb_search.best_estimator_
    }

    for name, model in models.items():
        model.fit(x_train, y_train)

        # Probabilities
        y_test_prob = model.predict_proba(x_test)[:, 1]
        y_test_pred = (y_test_prob >= 0.5).astype(int)

        # Metrics
        acc = accuracy_score(y_test, y_test_pred)
        ll = log_loss(y_test, y_test_prob)
        bs = brier_score_loss(y_test, y_test_prob)

        print(f"\n{name}")
        print(f"Accuracy:   {acc:.4f}")
        print(f"Log Loss:   {ll:.4f}")
        print(f"Brier Score:{bs:.4f}")

    # ---------------- ROC Curves ----------------
    plt.figure(figsize=(10, 6))
    for name, model in models.items():
        y_test_prob = model.predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y_test, y_test_prob)
        fpr, tpr, _ = roc_curve(y_test, y_test_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color='red', label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves for All Models")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.show()

    best_model_name = max(results.items(), key=lambda x: x[1][1])[0]
    best_estimator = models[best_model_name]

    return best_estimator, best_model_name, results



