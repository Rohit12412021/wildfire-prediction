"""
run_project.py
--------------
Master runner — executes the full wildfire prediction pipeline in order:
  1. Generate dataset
  2. Explore data
  3. Train models
  4. Evaluate best model

Run from the wildfire_prediction/ folder:
    python run_project.py
"""

import subprocess
import sys
import os

def run_step(script_path, step_name):
    print("\n" + "=" * 60)
    print(f"  STEP: {step_name}")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, script_path],
        capture_output=False
    )
    if result.returncode != 0:
        print(f"\n[ERROR] Step '{step_name}' failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    print(f"\n[OK] {step_name} finished successfully.")

if __name__ == "__main__":
    # Ensure we run from the project root
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    run_step("scripts/generate_dataset.py", "Generate Dataset")
    run_step("scripts/explore_data.py",     "Explore Data")
    run_step("scripts/train_model.py",      "Train Models")
    run_step("scripts/evaluate_model.py",   "Evaluate Best Model")

    print("\n" + "=" * 60)
    print("  ALL STEPS COMPLETE")
    print("=" * 60)
    print("\nOutputs:")
    print("  data/fire_weather_dataset.csv  — generated dataset")
    print("  models/best_model.pkl          — saved best model")
    print("  plots/                         — all charts and figures")
    print("\nProject ready for demonstration!")
