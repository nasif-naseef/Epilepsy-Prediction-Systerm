"""The classifiers the app can train, keyed by a short id."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .features import EEGFeatures

RANDOM_STATE = 0


def with_features(classifier):
    """Every model sees EEG features (see features.py), not raw samples."""
    return make_pipeline(EEGFeatures(), classifier)


def make_adaboost():
    stump = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE)
    return with_features(
        AdaBoostClassifier(estimator=stump, n_estimators=100, learning_rate=0.1, random_state=RANDOM_STATE)
    )


def make_bagging():
    svc = Pipeline([("scale", StandardScaler()), ("svc", SVC(kernel="rbf", random_state=RANDOM_STATE))])
    return with_features(
        BaggingClassifier(
            estimator=svc,
            n_estimators=10,
            max_samples=0.5,
            max_features=0.5,
            bootstrap=True,
            bootstrap_features=True,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )


def make_random_forest():
    return with_features(
        # 150 trees with leaves of at least 20 samples score as well in
        # cross-validation as 300 unrestricted trees, at a quarter of the size.
        RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=20,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )


def make_gradient_boosting():
    return with_features(HistGradientBoostingClassifier(random_state=RANDOM_STATE))


def make_majority_voting():
    """Hard (majority) vote of an SVM, logistic regression and a decision tree."""
    svm = Pipeline([("scale", StandardScaler()), ("svc", SVC(kernel="rbf", gamma="auto"))])
    lr = Pipeline(
        [
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(solver="liblinear", random_state=RANDOM_STATE)),
        ]
    )
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    return with_features(VotingClassifier([("svm", svm), ("lr", lr), ("dt", dt)], voting="hard"))


class PrefitMajorityVote(ClassifierMixin, BaseEstimator):
    """Majority vote over classifiers that are already trained.

    scikit-learn's ``VotingClassifier`` always refits its members, so it
    cannot combine saved models as they are.
    """

    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def vote_share(self, X):
        """Share of members predicting seizure, per segment."""
        return np.array([est.predict(X) for _, est in self.estimators]).astype(int).mean(axis=0)

    def predict(self, X):
        # Binary labels: seizure wins when more than half the members say so.
        return (self.vote_share(X) > 0.5).astype(int)


@dataclass(frozen=True)
class ModelSpec:
    label: str
    build: Callable[[], BaseEstimator]
    # Ids of saved models this one is built from, instead of training.
    members: tuple = ()


MODELS = {
    "rf": ModelSpec("Random Forest", make_random_forest),
    "mv": ModelSpec("Majority Voting [SVM, LR, DT]", make_majority_voting),
    "bag": ModelSpec("Bagging (SVM)", make_bagging),
    "ada": ModelSpec("AdaBoost", make_adaboost),
    "gb": ModelSpec("Gradient Boosting", make_gradient_boosting),
    "ensemble": ModelSpec("Majority Voting [AdaBoost, Bagging, RF]", None, ("ada", "bag", "rf")),
}
