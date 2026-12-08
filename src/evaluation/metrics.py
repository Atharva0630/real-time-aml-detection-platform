
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(
    y_true,
    y_scores,
    threshold=0.5,
    print_report=True
):
    """
    Evaluate a binary classification model.

    Parameters
    ----------
    y_true : array-like
        Actual target labels (0 or 1).

    y_scores : array-like
        Predicted probability or risk score for class 1.

    threshold : float
        Decision threshold used to classify positive transactions.

    print_report : bool
        Whether to print the evaluation report.

    Returns
    -------
    dict
        Dictionary containing evaluation metrics and counts.
    """

    # Convert inputs into NumPy arrays
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    # Input validation
    if len(y_true) != len(y_scores):
        raise ValueError(
            "y_true and y_scores must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if not np.isfinite(y_scores).all():
        raise ValueError("y_scores contains invalid values.")

    if np.any((y_scores < 0) | (y_scores > 1)):
        raise ValueError(
            "y_scores must contain probabilities between 0 and 1."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    # Convert probabilities into class predictions
    y_pred = (y_scores >= threshold).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Calculate metrics
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    # ROC-AUC and PR-AUC require both classes in y_true
    if len(np.unique(y_true)) == 2:
        roc_auc = roc_auc_score(y_true, y_scores)
        pr_auc = average_precision_score(y_true, y_scores)
    else:
        roc_auc = None
        pr_auc = None

    total = len(y_true)

    results = {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "total_transactions": int(total),
        "flagged_transactions": int(tp + fp),
        "flagged_percentage": (tp + fp) / total * 100
    }

    if print_report:

        print("\n========== MODEL EVALUATION ==========")

        print(f"Decision Threshold : {threshold:.2f}")
        print(f"Precision          : {precision:.4f}")
        print(f"Recall             : {recall:.4f}")
        print(f"F1 Score           : {f1:.4f}")

        print(
            f"ROC-AUC            : "
            f"{roc_auc:.4f}" if roc_auc is not None
            else "ROC-AUC            : Not available"
        )

        print(
            f"PR-AUC             : "
            f"{pr_auc:.4f}" if pr_auc is not None
            else "PR-AUC             : Not available"
        )

        print("\n========== CONFUSION MATRIX ==========")
        print(np.array([[tn, fp], [fn, tp]]))

        print("\n========== INVESTIGATION WORKLOAD ==========")
        print(f"Total transactions       : {total}")
        print(f"Flagged transactions     : {tp + fp}")
        print(f"False positive alerts    : {fp}")
        print(f"Missed positive cases    : {fn}")
        print(f"Percentage flagged      : {results['flagged_percentage']:.2f}%")

        print("\n========== CLASSIFICATION REPORT ==========")
        print(
            classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                zero_division=0
            )
        )

        print("========================================")

    return results
