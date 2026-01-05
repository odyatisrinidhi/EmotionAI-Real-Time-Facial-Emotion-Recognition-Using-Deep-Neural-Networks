# run.py
from hybrid_pipeline import run_hybrid_pipeline

if __name__ == "__main__":
    results = run_hybrid_pipeline()
    for model, report in results.items():
        print(f"== {model} Performance ==")
        print(f"Accuracy: {report['accuracy']:.4f}")
        print(f"F1 Score: {report['macro avg']['f1-score']:.4f}")
