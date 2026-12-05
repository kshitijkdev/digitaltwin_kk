# Shared-test handoff

Use baseline_ml/shared/split_manifest_70_15_15.csv. Train on the 801 rows marked train, select a checkpoint on the 173 validation rows, then run that checkpoint on the 171 test rows. Exclude duplicate rows and supplied augmentations. Copy the image_id from the manifest exactly, including its directory. The five numeric classes are listed in baseline_ml/shared/class_mapping.json.

Return a CSV with image_id, class_id and predicted_id. One row represents one test image. Also record the backbone actually trained, selected epoch, manifest fingerprint and the training notebook revision. The scorer verifies test identity and labels. Confirm training and validation membership from the training run before treating the score as a fair comparison.

From the project root, run the following after receiving the real predictions. The command writes a new table and preserves existing results.

```powershell
.\.venv\Scripts\python.exe baseline_ml/src/compare_shared_test.py predictions.csv --model Piyush_classifier --output baseline_ml/results/metrics/team_comparison.csv
```
