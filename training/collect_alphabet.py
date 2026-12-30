"""Guide collection of the static ASL alphabet using the existing camera collector."""

import subprocess
import sys
from pathlib import Path

from collect_data import SAMPLE_TARGET, count_existing_samples


def main() -> None:
    letters = "ABCDEFGHIKLMNOPQRSTUVWXY"
    print("Collecting static letters; J and Z need motion sequences.")
    print("For each letter: pose your hand, press S, then Q when finished.")
    print("Vary your hand position and distance while keeping the letter correct.")
    collector = Path(__file__).with_name("collect_data.py")
    for letter in letters:
        if count_existing_samples(letter) >= SAMPLE_TARGET:
            print(f"Skipping {letter}: already has {SAMPLE_TARGET} samples.")
            continue
        print(f"Next letter: {letter}", flush=True)
        subprocess.run([sys.executable, str(collector), letter], check=True)
        if count_existing_samples(letter) < SAMPLE_TARGET:
            print("Collection stopped early. Run this script again to resume.")
            return
    print("Collection complete. Train with:")
    print(f"{sys.executable} training/pytorch_model.py")


if __name__ == "__main__":
    main()
