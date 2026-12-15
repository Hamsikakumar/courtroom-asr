import pandas as pd

df = pd.read_csv("data/fleurs_ta_baseline.csv")
pd.set_option("display.max_colwidth", 120)
print(df[["reference", "hypothesis", "wer"]].head(5).to_string())
print("\nempty hypotheses:", df["hypothesis"].isna().sum())
print(df["wer"].describe())