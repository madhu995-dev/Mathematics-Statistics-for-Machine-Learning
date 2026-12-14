"""
Week 2: Mathematics & Statistics for Machine Learning
Study-time Statistics

Run:
    python src/study_time_statistics.py

Dependencies:
    numpy
    matplotlib
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Eight paired observations: daily study hours and quiz marks.
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0], dtype=float)
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)


def describe(values):
    """Return descriptive statistics using explicit population/sample conventions."""
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance": float(np.var(values, ddof=0)),
        "sample_variance": float(np.var(values, ddof=1)),
        "population_std_dev": float(np.std(values, ddof=0)),
        "sample_std_dev": float(np.std(values, ddof=1)),
    }


def safe_correlation(x, y):
    """Pearson correlation; return None if either vector has zero variance."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def gradient_descent(x, y, learning_rate, iterations=1000):
    """
    Fit y = w*z + b using batch gradient descent.
    z is standardized x, which keeps both learning rates stable and comparable.
    Loss is mean squared error (MSE).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x_mean, x_std = np.mean(x), np.std(x)
    if x_std == 0:
        raise ValueError("Gradient descent cannot fit a model when all x values are equal.")
    z = (x - x_mean) / x_std
    w, b = 0.0, float(np.mean(y))
    losses = []
    n = len(y)

    for _ in range(iterations):
        predictions = w * z + b
        errors = predictions - y
        losses.append(float(np.mean(errors ** 2)))
        dw = (2 / n) * np.sum(errors * z)
        db = (2 / n) * np.sum(errors)
        w -= learning_rate * dw
        b -= learning_rate * db

    return w, b, losses, x_mean, x_std


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    x, y = study_hours, quiz_marks
    x_stats, y_stats = describe(x), describe(y)
    dot = float(np.dot(x, y))
    covariance = float(np.cov(x, y, ddof=1)[0, 1])
    correlation = safe_correlation(x, y)

    print("WEEK 2 - STUDY-TIME STATISTICS")
    print("--------------------------------")
    print("Study hours:", x.tolist())
    print("Quiz marks :", y.tolist())
    print("\nStudy-hour statistics:", x_stats)
    print("Quiz-mark statistics :", y_stats)
    print(f"\nDot product (study_hours . quiz_marks): {dot:.4f}")
    print(f"Sample covariance: {covariance:.4f}")
    print(f"Pearson correlation: {correlation:.6f}")

    # Gradient descent comparison
    loss_curves = {}
    for rate in (0.01, 0.1):
        w, b, losses, x_mean, x_std = gradient_descent(x, y, rate)
        loss_curves[rate] = losses
        print(f"\nLearning rate {rate}:")
        print(f"  Final MSE: {losses[-1]:.6f}")
        print(f"  Model in standardized-x form: y = {w:.4f}*z + {b:.4f}")
        print(f"  z = (study_hours - {x_mean:.4f}) / {x_std:.4f}")

    plt.figure(figsize=(8, 5))
    for rate, losses in loss_curves.items():
        plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {rate}")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_vs_iteration.png", dpi=160)
    plt.close()

    # Outlier experiment: replace the last study-hour value 5.0 with 25.0.
    outlier_x = x.copy()
    outlier_x[-1] = 25.0
    print("\nOUTLIER EXPERIMENT (5.0 hours replaced by 25.0 hours)")
    print("Original study-hour stats:", describe(x))
    print("Outlier study-hour stats :", describe(outlier_x))
    print(f"Original correlation: {safe_correlation(x, y):.6f}")
    print(f"Outlier correlation : {safe_correlation(outlier_x, y):.6f}")

    # Constant-vector experiment and clean zero-variance handling.
    constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
    const_stats = describe(constant)
    const_corr = safe_correlation(constant, y)
    print("\nCONSTANT VECTOR EXPERIMENT")
    print("Constant vector:", constant.tolist())
    print("Statistics:", const_stats)
    print("Correlation with quiz marks:", const_corr)
    print("Interpretation: correlation is undefined because the constant vector has zero standard deviation.")

    # Save paired dataset and a machine-readable summary.
    write_csv(OUTPUT_DIR / "study_data.csv",
              ["study_hours", "quiz_marks"],
              zip(x.tolist(), y.tolist()))
    summary = {
        "study_hours": x_stats,
        "quiz_marks": y_stats,
        "dot_product": dot,
        "sample_covariance": covariance,
        "pearson_correlation": correlation,
        "gradient_descent_final_mse": {str(k): v[-1] for k, v in loss_curves.items()},
        "outlier_study_hours": describe(outlier_x),
        "constant_vector": const_stats,
        "constant_vector_correlation": const_corr,
    }
    import json
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved outputs in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
