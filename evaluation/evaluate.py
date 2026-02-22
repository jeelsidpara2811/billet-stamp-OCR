def evaluate(predictions, truths):
    """
    Evaluate the performance of the OCR results against ground truth values.

    Args:
        predictions (list): List of predicted values from OCR.
        truths (list): List of ground truth values.

    Returns:
        dict: A dictionary containing evaluation metrics such as accuracy and error rate.
    """
    if len(predictions) != len(truths):
        raise ValueError("The length of predictions and truths must be the same.")

    correct = sum(p == t for p, t in zip(predictions, truths))
    total = len(truths)
    accuracy = correct / total if total > 0 else 0
    error_rate = 1 - accuracy

    return {
        "accuracy": accuracy,
        "error_rate": error_rate,
        "total": total,
        "correct": correct
    }