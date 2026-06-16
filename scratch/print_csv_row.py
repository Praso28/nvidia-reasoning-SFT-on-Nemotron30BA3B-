import pandas as pd
df = pd.read_csv("train.csv")
row = df[df["id"] == "826bf843"].iloc[0]
print(row)
