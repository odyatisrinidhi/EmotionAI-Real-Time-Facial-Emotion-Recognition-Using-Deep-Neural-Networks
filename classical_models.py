# classical_models.py
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from utils import save_sklearn_model, plot_confusion_matrix
import os

def train_classical_models(X_train, y_train, X_test, y_test, save_path, class_names):
    results = {}

    models = {
        "svm": SVC(kernel='linear', probability=True),
        "random_forest": RandomForestClassifier(n_estimators=100)
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        save_sklearn_model(model, os.path.join(save_path, f"{name}.pkl"))
        print(f"{name} Accuracy: {acc:.4f}")
        plot_confusion_matrix(y_test, preds, class_names)

    return results
