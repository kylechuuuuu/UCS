import subprocess
import sys
import os
import re
import json
import csv

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHT = os.path.join(ROOT, "weight/models/sam/sam_l_1024_halfadap_pca_ldsbmt_20.pth")
WORK_DIR = os.path.join(ROOT, "results")
CSV_OUT = os.path.join(WORK_DIR, "all_datasets_metrics.csv")

# Define dataset configs: name -> data_path
DATASETS = {}

root = os.path.join(ROOT, "datasets")
for d in sorted(os.listdir(root)):
    if d in (".ipynb_checkpoints", "uniformv4_data_demo", "wire"):
        continue
    dp = os.path.join(root, d)
    if not os.path.isdir(dp):
        continue
    # OCTA datasets have JSON inside test/
    test_json = os.path.join(dp, "test", "label2image_test.json")
    if os.path.exists(test_json):
        DATASETS[d] = os.path.join(dp, "test")
    else:
        DATASETS[d] = dp

# Also test wire again for completeness
DATASETS["wire"] = "/data/UCS/datasets/wire"

metric_keys = ['iou', 'dice', 'f1', 'pre', 'rec']
os.makedirs(WORK_DIR, exist_ok=True)

results = []

for i, (name, data_path) in enumerate(DATASETS.items()):
    run_name = f"{name}_weight20"
    print(f"\n[{i+1}/{len(DATASETS)}] Testing {name} (data_path={data_path}) ...")

    result = subprocess.run(
        [sys.executable, "test.py",
         "--data_path", data_path,
         "--sam_checkpoint", WEIGHT,
         "--model_type", "vit_l",
         "--encoder_adapter", "True",
         "--work_dir", WORK_DIR,
         "--run_name", run_name,
         "--save_pred", "False",
         "--device", "cuda"],
        capture_output=True, text=True, cwd=ROOT
    )

    # Print only the final result line
    for line in result.stdout.split("\n"):
        if "Test loss" in line or "*******load" in line or "Test data" in line:
            print(f"  {line}")

    metrics = {}
    for m in metric_keys:
        match = re.search(rf"'{m}':\s*'([\d.]+)'", result.stdout)
        metrics[m] = match.group(1) if match else "N/A"

    loss_match = re.search(r"Test loss: ([\d.]+)", result.stdout)
    loss = loss_match.group(1) if loss_match else "N/A"

    results.append({"dataset": name, "samples": "...", "loss": loss, **metrics})

    # Also count samples
    try:
        with open(os.path.join(data_path, "label2image_test.json")) as f:
            samples = len(json.load(f))
        results[-1]["samples"] = str(samples)
    except:
        pass

    with open(CSV_OUT, "w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=["dataset", "samples", "loss"] + metric_keys)
        w_csv.writeheader()
        w_csv.writerows(results)

    print(f"  Result: loss={loss}, metrics={metrics}")

print("\n" + "="*90)
print("ALL DATASETS TEST COMPLETE")
print("="*90)
print(f"\n{'Dataset':>14} | {'Samples':>7} | {'Loss':>8} | {'IoU':>8} | {'Dice':>8} | {'F1':>8} | {'Pre':>8} | {'Rec':>8}")
print("-"*90)
for r in results:
    print(f"{r['dataset']:>14} | {r['samples']:>7} | {r['loss']:>8} | {r['iou']:>8} | {r['dice']:>8} | {r['f1']:>8} | {r['pre']:>8} | {r['rec']:>8}")
