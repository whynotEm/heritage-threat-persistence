"""Small, fixed CPU comparators. Each object covers one absent threat."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

SEED = 42
REF = ["Historical frequency", "First-order transition"]
CLASSIC = REF + ["Logistic", "Random Forest", "XGBoost", "LightGBM", "CatBoost",
                 "MLP", "Probit", "Classifier chain", "SVM", "Extra Trees"]
DEEP = ["TabM", "TabICLv2", "FT-Transformer"]


class Probit(ClassifierMixin, BaseEstimator):
    """Independent ridge probit. Standardized slopes, unpenalized intercept."""
    def fit(self, X, y):
        z = np.c_[np.ones(len(X)), X] * (2*y.astype(float)-1)[:,None]
        def objective(b):
            t = z @ b
            log_p = log_ndtr(t)
            ratio = np.exp(-.5*t*t - .5*np.log(2*np.pi) - log_p)
            return -log_p.sum() + .5*b[1:]@b[1:], -z.T@ratio + np.r_[0., b[1:]]
        res = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
        if not res.success:
            raise RuntimeError(res.message)
        self.coef_ = res.x
        self.classes_ = np.array([0,1])
        return self

    def predict_proba(self, X):
        p = ndtr(self.coef_[0] + X @ self.coef_[1:])
        return np.c_[1-p,p]


def inner_window(fit):
    # A time-ordered tuning tail within fitting only. No temporal validation/test labels.
    years = fit.year.to_numpy()
    cut = int(np.quantile(years, .80, method="lower"))
    a = fit.next_year.to_numpy() < cut
    b = years >= cut
    return a,b


def train_mlp(X, y, window):
    a,b = window
    def fresh():
        return MLPClassifier(hidden_layer_sizes=(32,16), batch_size="auto", alpha=.001,
                             learning_rate_init=.003, random_state=SEED)
    from sklearn.metrics import log_loss
    chosen = 20
    if np.unique(y[a]).size==2 and b.any():
        scaler = StandardScaler().fit(X[a])
        model = fresh()
        best = np.inf
        for epoch in range(1,61):
            model.partial_fit(scaler.transform(X[a]),y[a],classes=[0,1])
            loss = log_loss(y[b],model.predict_proba(scaler.transform(X[b])),labels=[0,1])
            if loss < best - 1e-4:
                best,chosen = loss,epoch
            if epoch-chosen >= 6:
                break
    scaler = StandardScaler().fit(X)
    model = fresh()
    z = scaler.transform(X)
    for _ in range(chosen):
        model.partial_fit(z,y,classes=[0,1])
    return make_pipeline(scaler,model),chosen


def fit_one(name, X, y, fit):
    if name=="MLP":
        return train_mlp(X,y,inner_window(fit))
    if name in DEEP:
        from .bench_neural import train_neural
        return train_neural(name,X,y,inner_window(fit))
    if name in ("Logistic","Classifier chain"):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=800,random_state=SEED))
    elif name=="Probit":
        model = make_pipeline(StandardScaler(),Probit())
    elif name=="SVM":
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=SEED))
    elif name in ("Random Forest","Extra Trees"):
        cls = RandomForestClassifier if name=="Random Forest" else ExtraTreesClassifier
        model = cls(n_estimators=200, min_samples_leaf=3, random_state=SEED, n_jobs=1)
    elif name=="XGBoost":
        model = XGBClassifier(n_estimators=120, max_depth=4, learning_rate=.05, tree_method="hist",
                              random_state=SEED, n_jobs=1)
    elif name=="LightGBM":
        model = LGBMClassifier(n_estimators=120, num_leaves=15, learning_rate=.05, verbosity=-1,
                               random_state=SEED,n_jobs=1)
    elif name=="CatBoost":
        model = CatBoostClassifier(iterations=120, depth=4, learning_rate=.05, verbose=False,
                                   random_seed=SEED,thread_count=1,allow_writing_files=False)
    else:
        raise ValueError(name)
    return model.fit(X,y),None
