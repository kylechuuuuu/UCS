import subprocess
import sys
import os
import re
import csv

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHT_DIR = os.path.join(ROOT, "weight/models/sam")
DATA_PATH = os.path.join(ROOT, "datasets/wire")
WORK_DIR = os.path.join(ROOT, "results")
CSV_OUT = os.path.join(WORK_DIR, "wire_metrics.csv")

weights = sorted(
    [f for f in os.listdir(WEIGHT_DIR) if f.endswith(".pth")],
    key=lambda x: int(re.search(r'_(\d+)\.pth$', x).group(1))
)

os.makedirs(WORK_DIR, exist_ok=True)

results = []
metric_keys = ['iou', 'dice', 'f1', 'pre', 'rec']

for i, w in enumerate(weights):
    weight_path = os.path.join(WEIGHT_DIR, w)
    epoch = re.search(r'_(\d+)\.pth$', w).group(1)
    run_name = f"wire_{epoch}"
    print(f"\n[{i+1}/{len(weights)}] Testing {w} ...")

    result = subprocess.run(
        [sys.executable, "test.py",
         "--data_path", DATA_PATH,
         "--sam_checkpoint", weight_path,
         "--model_type", "vit_l",
         "--encoder_adapter", "True",
         "--work_dir", WORK_DIR,
         "--run_name", run_name,
         "--save_pred", "False",
         "--device", "cuda"],
        capture_output=True, text=True, cwd=ROOT
    )

    for line in result.stdout.split("\n"):
        print(f"  {line}")
    for line in result.stderr.split("\n"):
        if line.strip():
            print(f"  [ERR] {line}")

    metrics = {}
    for m in metric_keys:
        match = re.search(rf"'{m}':\s*'([\d.]+)'", result.stdout)
        metrics[m] = match.group(1) if match else "N/A"

    loss_match = re.search(r"Test loss: ([\d.]+)", result.stdout)
    loss = loss_match.group(1) if loss_match else "N/A"

    results.append({"epoch": epoch, "weight": w, "loss": loss, **metrics})

    with open(CSV_OUT, "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=["epoch", "weight", "loss"] + metric_keys)
        w_csv.writeheader()
        w_csv.writerows(results)

    print(f"  Result: loss={loss}, metrics={metrics}")

print("\n" + "="*80)
print("ALL TESTS COMPLETE")
print("="*80)
print(f"\n{'Epoch':>5} | {'Loss':>8} | {'IoU':>8} | {'Dice':>8} | {'F1':>8} | {'Pre':>8} | {'Rec':>8} | Weight")
print("-"*90)
for r in results:
    print(f"{r['epoch']:>5} | {r['loss']:>8} | {r['iou']:>8} | {r['dice']:>8} | {r['f1']:>8} | {r['pre']:>8} | {r['rec']:>8} | {r['weight']}")
