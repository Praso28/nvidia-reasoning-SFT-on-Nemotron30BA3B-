import pandas as pd
import os

details_path = "project/reports/solver_benchmark_details.csv"
if os.path.exists(details_path):
    df = pd.read_csv(details_path)
    row = df[df["id"] == "2d3547af"]
    if not row.empty:
        print("Row in benchmark details:")
        print(row.iloc[0].to_dict())
    else:
        print("ID 2d3547af not found in benchmark details.")
else:
    print(f"{details_path} does not exist.")
