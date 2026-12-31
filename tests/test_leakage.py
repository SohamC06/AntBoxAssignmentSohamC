import pandas as pd

from src.features import HORIZON, build_features, build_labels, check_no_leakage, get_cutoffs

CUT = pd.Timestamp("2011-06-01")


def tx(rows):
    df = pd.DataFrame(rows, columns=["CustomerID", "Invoice", "InvoiceDate", "Quantity", "Price"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["revenue"] = df["Quantity"] * df["Price"]
    df["is_cancel"] = df["Quantity"] < 0
    return df.assign(StockCode="10000", Country="United Kingdom")


BASE = [(1, "100", "2011-05-01", 10, 5.0), (2, "101", "2011-03-01", 2, 3.0)]


def test_future_rows_do_not_change_features():
    future = BASE + [(1, "C200", "2011-06-05", -10, 5.0),  # late cancellation
                     (2, "201", "2011-06-10", 100, 9.0)]
    pd.testing.assert_frame_equal(build_features(tx(BASE), CUT), build_features(tx(future), CUT))
    check_no_leakage(tx(future), CUT)


def test_cancellation_before_cutoff_is_netted():
    f = build_features(tx(BASE + [(1, "C102", "2011-05-02", -10, 5.0)]), CUT)
    assert f.loc[1, "monetary"] == 0 and f.loc[1, "spend_90"] == 0


def test_labels_use_only_the_window():
    data = tx(BASE + [(2, "201", "2011-06-10", 1, 9.0), (1, "202", "2011-12-01", 1, 9.0)])
    y = build_labels(data, CUT, build_features(data, CUT).index)
    assert y.loc[1] == 1 and y.loc[2] == 0


def test_label_windows_do_not_overlap():
    cuts = get_cutoffs(tx(BASE))
    assert all(a + HORIZON <= b for a, b in zip(cuts, cuts[1:]))
