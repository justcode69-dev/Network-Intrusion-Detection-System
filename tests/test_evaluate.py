import pandas as pd
import pytest

from nids.evaluate import best_model, build_results, compute_metrics, save_evaluation

TRUE = ["BENIGN"] * 6 + ["Bot"] * 2 + ["DDoS"] * 2
PRED = ["BENIGN"] * 5 + ["Bot"] + ["Bot", "BENIGN"] + ["Bot", "DDoS"]


def test_metrics_match_a_hand_computed_example():
    m = compute_metrics(TRUE, PRED)
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["per_class"]["Bot"] == pytest.approx(
        {"precision": 1 / 3, "recall": 0.5, "f1": 0.4, "support": 2}
    )
    assert m["macro_f1"] == pytest.approx((5 / 6 + 0.4 + 2 / 3) / 3)
    assert m["attack_recall"] == pytest.approx(0.75)  # DDoS called Bot still counts as caught
    assert m["false_alarm_rate"] == pytest.approx(1 / 6)


def test_always_benign_has_high_accuracy_but_low_macro_f1():
    m = compute_metrics(["BENIGN"] * 95 + ["Bot"] * 5, ["BENIGN"] * 100)
    assert m["accuracy"] == pytest.approx(0.95)
    assert m["macro_f1"] < 0.5
    assert m["attack_recall"] == 0


def test_supported_macro_f1_ignores_tiny_classes():
    m = compute_metrics(["BENIGN"] * 100 + ["Bot"], ["BENIGN"] * 101)
    assert m["macro_f1_supported"] == m["per_class"]["BENIGN"]["f1"]


def test_saved_files_feed_the_report(tmp_path):
    y = {"val": pd.Series(TRUE), "test": pd.Series(TRUE)}
    save_evaluation("model_a", y, {"val": PRED, "test": PRED}, tmp_path)
    save_evaluation("model_b", y, {"val": TRUE, "test": TRUE}, tmp_path)
    confusion = pd.read_csv(tmp_path / "model_a_confusion.csv", index_col=0)
    assert confusion.loc["DDoS", "Bot"] == 1
    assert confusion.to_numpy().sum() == len(TRUE)

    assert best_model(tmp_path) == "model_b"
    report = build_results(tmp_path)
    assert report.index("| model_b |") < report.index("| model_a |")  # best first
    assert "| Bot | 2 | 0.5 | 1.0 |" in report
