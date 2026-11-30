"""Entry point: train the classification pipeline and save artifacts.

    python train.py
"""

from ml.train import run_training

if __name__ == "__main__":
    report = run_training()
    print(f"Best model: {report['best_model']}")
    best_metrics = report["model_comparison"][report["best_model"]]
    print(f"Accuracy:        {best_metrics['accuracy']:.4f}")
    print(f"Precision (macro): {best_metrics['precision_macro']:.4f}")
    print(f"Recall (macro):    {best_metrics['recall_macro']:.4f}")
    print(f"F1 (macro):        {best_metrics['f1_macro']:.4f}")
