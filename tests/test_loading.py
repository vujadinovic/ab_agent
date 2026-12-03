import pandas as pd

from ab_agent.agent.loading import MAX_NAME_LEN, MAX_VALUE_LEN, load_csv


def _write(tmp_path, text):
    path = tmp_path / "data.csv"
    path.write_text(text, encoding="utf-8")
    return path


def test_whitespace_variants_of_a_label_are_merged(tmp_path):
    path = _write(tmp_path, "variant,y\ncontrol,1\n   control   ,2\ntreatment,3\n")
    df = load_csv(path)
    assert sorted(df["variant"].unique()) == ["control", "treatment"]


def test_long_labels_with_same_prefix_stay_different(tmp_path):
    prefix = "checkout_redesign_experiment_2026_q4_variant_"
    path = _write(tmp_path, f"variant,y\n{prefix}control,1\n{prefix}treatment,2\n{prefix}control,3\n")
    df = load_csv(path)
    labels = df["variant"].unique()
    assert len(labels) == 2
    assert all(len(label) <= MAX_VALUE_LEN for label in labels)
    # Rows of the same original group still share one label.
    assert df["variant"].iloc[0] == df["variant"].iloc[2]


def test_long_column_names_with_same_prefix_stay_different(tmp_path):
    long = "x" * 70
    path = _write(tmp_path, f"g,{long}_a,{long}_b\nA,1,2\nB,3,4\n")
    df = load_csv(path)
    assert len(set(df.columns)) == 3
    assert all(len(col) <= MAX_NAME_LEN for col in df.columns)
    assert isinstance(df[df.columns[1]], pd.Series)


def test_columns_that_differ_only_in_whitespace_stay_different(tmp_path):
    path = _write(tmp_path, "a,a ,b\n1,2,3\n")
    df = load_csv(path)
    assert len(set(df.columns)) == 3


def test_missing_values_stay_missing(tmp_path):
    path = _write(tmp_path, "variant,y\ncontrol,1\n,2\ntreatment,3\n")
    df = load_csv(path)
    assert df["variant"].isna().sum() == 1