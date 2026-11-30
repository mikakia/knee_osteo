from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PIPELINE = (
    ROOT / "src" / "datafunctions" / "prepare_data.py",
    ROOT / "src" / "models" / "train.py",
    ROOT / "src" / "models" / "test.py",
)


def main():
    for script in PIPELINE:
        print(f"\n=== Running {script.relative_to(ROOT)} ===", flush=True)
        subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
