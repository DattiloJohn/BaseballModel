import time
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)


from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, accuracy_score, log_loss,
    brier_score_loss, roc_curve
)
from sklearn.calibration import calibration_curve

def run_all_models(x_train, x_test, y_train, y_test):
    total_start = time.time()
    tscv = TimeSeriesSplit(n_splits=5)
    results = {}

    # Hold out 20% of train for calibration — GridSearchCV runs on x_fit so that
    # the hyperparameters are optimised for the same data the model actually trains on.
    x_fit, x_cal, y_fit, y_cal = train_test_split(x_train, y_train, test_size=0.2, shuffle=False)

    # ---------------- Decision Tree ----------------
    dt_pipe = Pipeline([('dt', DecisionTreeClassifier(random_state=2025))])
    dt_grid = {
        'dt__max_depth': [4, 6, 8, 10],
        'dt__min_samples_split': [20, 40, 60],
        'dt__min_samples_leaf': [10, 20, 30],
        'dt__criterion': ['gini', 'entropy']
    }
    dt_search = GridSearchCV(dt_pipe, dt_grid, scoring='neg_brier_score', cv=tscv, n_jobs=-1)
    dt_search.fit(x_fit, y_fit)
    results["Decision Tree"] = (dt_search.best_params_, dt_search.best_score_)

    # ---------------- SVC ----------------
    svc_pipe = Pipeline([('scaler', StandardScaler()), ('svc', SVC(probability=True, random_state=2025))])
    svc_grid = {
        'svc__kernel': ['linear', 'rbf'],
        'svc__C': [0.1, 1, 10],
        'svc__gamma': ['scale', 0.01]
    }
    svc_search = GridSearchCV(svc_pipe, svc_grid, scoring='neg_brier_score', cv=tscv, n_jobs=-1)
    svc_search.fit(x_fit, y_fit)
    results["SVC"] = (svc_search.best_params_, svc_search.best_score_)

    # ---------------- KNN ----------------
    knn_pipe = Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])
    knn_grid = {
        'knn__n_neighbors': list(range(1, 20)),
        'knn__weights': ['uniform', 'distance'],
        'knn__metric': ['minkowski', 'manhattan'],
        'knn__p': [1, 2]
    }
    knn_search = GridSearchCV(knn_pipe, knn_grid, scoring='neg_brier_score', cv=tscv, n_jobs=-1)
    knn_search.fit(x_fit, y_fit)
    results["KNN"] = (knn_search.best_params_, knn_search.best_score_)

    # ---------------- Naive Bayes ----------------
    nb_pipe = Pipeline([('scaler', StandardScaler()), ('nb', GaussianNB())])
    nb_grid = {'nb__var_smoothing': [1e-12, 1e-9, 1e-6, 1e-3]}
    nb_search = GridSearchCV(nb_pipe, nb_grid, scoring='neg_brier_score', cv=tscv)
    nb_search.fit(x_fit, y_fit)
    results["Naive Bayes"] = (nb_search.best_params_, nb_search.best_score_)

    # ---------------- LDA ----------------
    lda_pipe = Pipeline([('scaler', StandardScaler()), ('lda', LinearDiscriminantAnalysis())])
    # svd solver does not support shrinkage; only lsqr/eigen do
    lda_grid = [
        {'lda__solver': ['svd'], 'lda__shrinkage': [None]},
        {'lda__solver': ['lsqr', 'eigen'], 'lda__shrinkage': [None, 'auto', 0.1, 0.25]},
    ]
    lda_search = GridSearchCV(lda_pipe, lda_grid, scoring='neg_brier_score', cv=tscv)
    lda_search.fit(x_fit, y_fit)
    results["LDA"] = (lda_search.best_params_, lda_search.best_score_)

    # ---------------- XGBoost ----------------
    xgb_grid = {
        "n_estimators": [100, 200, 500],
        "max_depth": [2,4,6,8,10],
        "learning_rate": [0.01, 0.05, 0.1],
    }
    xgb_model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=42)
    xgb_search = GridSearchCV(xgb_model, xgb_grid, cv=tscv, scoring="neg_brier_score", n_jobs=-1)
    xgb_search.fit(x_fit, y_fit)
    results["XGBoost"] = (xgb_search.best_params_, xgb_search.best_score_)

    # ---------------- Light GBM ----------------
    lgb_grid = {
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.01, 0.05, 0.1],
        "n_estimators": [200, 500, 800],
        "verbose":[-1]
    }

    lgb_model = LGBMClassifier(objective="binary", random_state=2025, verbose=1)
    lgb_search = GridSearchCV(lgb_model, lgb_grid, cv=tscv, scoring="neg_brier_score", n_jobs=-1)
    lgb_search.fit(x_fit, y_fit)
    results["LightGBM"] = (lgb_search.best_params_, lgb_search.best_score_)

    # ---------------- CatBoost ----------------

    cat_model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        verbose=False,
        random_seed=2025
    )

    cat_grid = {
        "depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "iterations": [200, 500]
    }

    cat_search = GridSearchCV(cat_model, cat_grid, cv=tscv, scoring="neg_brier_score", n_jobs=-1)
    cat_search.fit(x_fit, y_fit)
    results["CatBoost"] = (cat_search.best_params_, cat_search.best_score_)

    # ---------------- Random Forest----------------

    rf_grid = {
        "n_estimators": [200, 500],
        "max_depth": [4, 6, 10],
        "min_samples_split": [10, 20],
    }

    rf_model = RandomForestClassifier(random_state=2025)
    rf_search = GridSearchCV(rf_model, rf_grid, cv=tscv, scoring="neg_brier_score", n_jobs=-1)
    rf_search.fit(x_fit, y_fit)
    results["Random Forest"] = (rf_search.best_params_, rf_search.best_score_)

    # ---------------- Gradient Boosting----------------
    gb_grid = {
        "n_estimators": [200, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3, 4]
    }

    gb_model = GradientBoostingClassifier()
    gb_search = GridSearchCV(gb_model, gb_grid, cv=tscv, scoring="neg_brier_score", n_jobs=-1)
    gb_search.fit(x_fit, y_fit)
    results["Gradient Boosting"] = (gb_search.best_params_, gb_search.best_score_)

    # ---------------- Neural Network (MLP) ----------------
    # mlp_pipe = Pipeline([
    #     ('scaler', StandardScaler()),
    #     ('mlp', MLPClassifier(max_iter=10000, random_state=2025))
    # ])
    #
    # mlp_grid = {
    #     'mlp__hidden_layer_sizes': [
    #         (64,), (128,), (256,),
    #         (128, 64), (256, 128),
    #         (256, 128, 64)
    #     ],
    #     'mlp__activation': ['relu', 'tanh'],
    #     'mlp__solver': ['adam', 'lbfgs'],
    #     'mlp__alpha': [0.0001, 0.001, 0.01, 0.1],
    #     'mlp__learning_rate_init': [0.0005, 0.001, 0.005],
    #     'mlp__learning_rate': ['constant', 'adaptive'],
    #     'mlp__momentum': [0.8, 0.9, 0.95],
    #     'mlp__batch_size': ['auto', 32, 64, 128],
    #     'mlp__early_stopping': [True],
    #     'mlp__validation_fraction': [0.1, 0.2]
    # }
    #
    # mlp_search = GridSearchCV(
    #     mlp_pipe,
    #     mlp_grid,
    #     scoring='neg_brier_score',
    #     cv=tscv,
    #     n_jobs=-1
    # )
    #
    # mlp_search.fit(x_train, y_train)
    # results["Neural Network"] = (mlp_search.best_params_, mlp_search.best_score_)
    #
    # mlp_search.fit(x_train, y_train)
    # results["Neural Network"] = (mlp_search.best_params_, mlp_search.best_score_)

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
    print(f"Neg Brier Score (CV): {best_model[1][1]:.5f}")
    print("Params:", best_model[1][0])

    print("\n===== TOTAL TRAINING TIME =====")
    print(f"{total_end - total_start:.2f} seconds")

    # ---------------- Evaluation Metrics ----------------
    print("\n===== ACCURACY, LOG LOSS & BRIER SCORE =====")

    raw_models = {
        "Decision Tree": dt_search.best_estimator_,
        "SVC": svc_search.best_estimator_,
        "KNN": knn_search.best_estimator_,
        "Naive Bayes": nb_search.best_estimator_,
        "LDA": lda_search.best_estimator_,
        "XGBoost": xgb_search.best_estimator_,
        "LightGBM": lgb_search.best_estimator_,
        "CatBoost": cat_search.best_estimator_,
        "Random Forest": rf_search.best_estimator_,
        "Gradient Boosting": gb_search.best_estimator_,
    }

    models = {}
    for name, model in raw_models.items():
        model.fit(x_fit, y_fit)
        calibrated = CalibratedClassifierCV(model, method='isotonic', cv='prefit')
        calibrated.fit(x_cal, y_cal)
        models[name] = calibrated

        # Probabilities from calibrated model
        y_test_prob = calibrated.predict_proba(x_test)[:, 1]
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

    # ---------------- Calibration Curves ----------------
    plt.figure(figsize=(10, 6))
    plt.plot([0, 1], [0, 1], linestyle="--", color='gray', label="Perfectly calibrated")
    for name, model in models.items():
        y_test_prob = model.predict_proba(x_test)[:, 1]
        fraction_of_positives, mean_predicted = calibration_curve(y_test, y_test_prob, n_bins=10)
        bs = brier_score_loss(y_test, y_test_prob)
        plt.plot(mean_predicted, fraction_of_positives, marker='o', label=f"{name} (BS={bs:.4f})")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title("Calibration Curves (Reliability Diagrams)")
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    plt.tight_layout()
    plt.show()

    best_model_name = max(results.items(), key=lambda x: x[1][1])[0]
    best_estimator = models[best_model_name]

    return best_estimator, best_model_name, results, models



