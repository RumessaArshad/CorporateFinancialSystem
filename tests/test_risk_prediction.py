import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from student_1.risk_prediction import get_models


def _data():
    X, y = make_classification(n_samples=600, n_features=10, weights=[0.95], random_state=0)
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


def test_models_dict_has_four_models():
    names = " ".join(get_models().keys()).lower()
    for kind in ["logistic", "tree", "forest", "svm"]:
        assert kind in names


def test_tree_model_predicts_probabilities():
    X_tr, X_te, y_tr, y_te = _data()
    models = get_models()
    key = next(k for k in models if "tree" in k.lower())
    model = models[key]
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()
