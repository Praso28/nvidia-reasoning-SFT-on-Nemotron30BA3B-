import pandas as pd

df = pd.read_csv('reports/solver_benchmark_details.csv')
df_crypt = df[df['category'] == 'cryptarithm']

no_sol = df_crypt[df_crypt['error'] == 'No valid backtracking solution found']
correct = df_crypt[df_crypt['is_correct'] == True]
wrong_ans = df_crypt[
    (df_crypt['is_correct'] == False) &
    (df_crypt['prediction'].notna()) &
    (df_crypt['prediction'].astype(str) != '') &
    (df_crypt['error'].isna())
]

print(f"Total cryptarithm: {len(df_crypt)}")
print(f"Correct: {len(correct)}")
print(f"No solution found: {len(no_sol)}")
print(f"Wrong answer: {len(wrong_ans)}")

# Analyze lengths of ground truth answers for failures
print("\n--- GT length distribution for failures ---")
fails = df_crypt[df_crypt['is_correct'] == False]
print(fails['ground_truth'].astype(str).str.len().value_counts().sort_index())

# Sample of no-solution failures
print("\n--- Sample no-solution prompts ---")
for _, row in no_sol.head(5).iterrows():
    print(f"  ID: {row['id']}  GT: {repr(row['ground_truth'])}")

# Sample of wrong-answer failures
print("\n--- Sample wrong-answer failures ---")
for _, row in wrong_ans.head(10).iterrows():
    print(f"  ID: {row['id']}  GT: {repr(row['ground_truth'])}  Pred: {repr(row['prediction'])}")
