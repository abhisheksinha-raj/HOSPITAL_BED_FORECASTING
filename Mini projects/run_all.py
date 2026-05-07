import subprocess
import sys

commands = [
    [sys.executable, "data_pipeline.py"],
    [sys.executable, "feature_engineering.py"],
    [sys.executable, "train.py"]
]

for cmd in commands:
    print("Running:", " ".join(cmd))
    completed = subprocess.run(cmd)
    if completed.returncode != 0:
        print(f"Command failed with exit code {completed.returncode}: {' '.join(cmd)}")
        sys.exit(completed.returncode)

print("\nAll steps completed. You can now run: streamlit run streamlit_app.py")
