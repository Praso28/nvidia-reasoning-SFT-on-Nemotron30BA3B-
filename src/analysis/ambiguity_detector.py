"""Very early ambiguity detector based on answer variability and token entropy."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def detect_ambiguity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # simple heuristic: short answers with high prompt entropy => ambiguous
    ent = pd.read_csv(Path("./reports") / "prompt_char_entropy.csv")
    df["char_entropy"] = ent["char_entropy"]
    df["ambiguous_score"] = df["char_entropy"] * (1.0 / (1 + df["answer_len_chars"]))
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=str, default="./reports")
    args = parser.parse_args()
    rdir = Path(args.reports_dir)
    df = pd.read_csv(rdir / "annotated_samples.csv")
    out = detect_ambiguity(df)
    out[["id", "ambiguous_score"]].to_csv(rdir / "ambiguity_report.csv", index=False)
    print("Wrote ambiguity_report.csv")
