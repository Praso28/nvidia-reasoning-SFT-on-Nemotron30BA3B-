import os
import subprocess
from dotenv import load_dotenv

def main():
    load_dotenv()
    os.environ["KAGGLE_USERNAME"] = os.getenv("KAGGLE_USERNAME", "pesola")
    token = os.getenv("KAGGLE_API_TOKEN") or os.getenv("KAGGLE_KEY")
    if token:
        os.environ["KAGGLE_KEY"] = token
        os.environ["KAGGLE_API_TOKEN"] = token

    import sys
    cmd = [sys.executable, "-m", "kaggle", "kernels", "status", f"{os.environ['KAGGLE_USERNAME']}/final-adapter-conv"]
    print(f"Executing: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    print("STDOUT:")
    print(res.stdout)
    print("STDERR:")
    print(res.stderr)

if __name__ == "__main__":
    main()
