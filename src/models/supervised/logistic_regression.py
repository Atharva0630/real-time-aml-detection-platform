
from sklearn.linear_model import LogisticRegression


def train_logistic_regression(
    X_train,
    y_train,
    class_weight="balanced",
    random_state=42
):
    """
    Train a Logistic Regression model.

    Parameters:
        X_train: Training features
        y_train: Training target
        class_weight: Class imbalance handling
        random_state: Reproducibility

    Returns:
        Trained Logistic Regression model
    """

    model = LogisticRegression(
        class_weight=class_weight,
        max_iter=1000,
        random_state=random_state
    )

    model.fit(X_train, y_train)

    return model
