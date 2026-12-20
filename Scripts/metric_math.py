"""Shared metric arithmetic without model or notebook dependencies."""

METRIC_EPSILON = 1e-8
METRIC_POLICY_VERSION = "complete-labels-epsilon-v1"
F1_DEFINITION = (
    "harmonic mean of samples-averaged Precision and Recall; "
    "P=mean(TP/(TP+FP+epsilon)), R=mean(TP/(TP+FN+epsilon)), "
    "F1=2*P*R/(P+R+epsilon)"
)


def prec_recall(tp: int, fp: int, fn: int) -> tuple[float, float]:
    return tp / (tp + fp + METRIC_EPSILON), tp / (tp + fn + METRIC_EPSILON)


def harmonic_f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall + METRIC_EPSILON)
