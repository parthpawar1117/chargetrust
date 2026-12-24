import numpy as np
import pandas as pd

from src.operator_alerts import alert_metrics, choose_threshold


DF = pd.DataFrame({"p_up": [0.1, 0.2, 0.9, 0.95, 0.3, 0.8], "feed_offline": [0, 0, 0, 0, 1, 0],
                   "y_up": [0, 0, 1, 1, 0, 0], "mins_since_start": [400, 10, 20, 500, 600, 30]})


def test_metrics_only_count_outages_the_feed_hides():
    m = alert_metrics(DF, flag=DF.p_up < 0.5)
    # hidden outages: rows 0, 1, 5 (row 4 is already shown offline by the feed)
    assert m["hidden_outages"] == 3 and m["flagged"] == 2
    assert m["precision"] == 1.0 and m["recall"] == round(2 / 3, 4)


def test_threshold_chosen_on_given_data_maximises_f1():
    tau = choose_threshold(DF)
    assert 0.2 < tau <= 0.9
    assert alert_metrics(DF, DF.p_up < tau)["f1"] >= alert_metrics(DF, DF.p_up < 0.15)["f1"]


def test_idle_rule_baseline_shape():
    m = alert_metrics(DF, DF.mins_since_start >= 180)
    assert set(m) >= {"precision", "recall", "f1", "flagged", "hidden_outages"}
