# Sunflower Digital Twin

Kshitij's completed baseline module covers dataset exploration, preprocessing, three trained classifiers and their held-out evaluation.

- [Baseline benchmark and reproduction instructions](baseline_ml/docs/baseline_benchmark.md)
- [Dataset audit](baseline_ml/docs/dataset_analysis_report.md)
- [Final grouped 70/15/15 split](baseline_ml/shared/split_manifest_70_15_15.csv)
- [Class IDs](baseline_ml/shared/class_mapping.json)
- [Model results](baseline_ml/results/metrics/comparison.csv)
- [Six project notebooks](baseline_ml/notebooks)
- [Trained checkpoints](baseline_ml/models) (Git LFS)

Use the [original sunflower dataset, version 2](https://data.mendeley.com/datasets/byftmdzg4g/2). Set SUNFLOWER_ZIP to the downloaded ZIP and run notebooks 01 and 02 to reproduce the audit and extracted images. Use Git LFS when cloning to download all three trained checkpoints.

For team comparisons, use the versioned 70/15/15 manifest and its 171 held-out image IDs. The unversioned split_manifest.csv records the earlier exploratory split.

The [advanced classifier handoff](advanced_ml/README.md) includes the Swin-T run, its test predictions, and the [four-model comparison](advanced_ml/results/team_comparison.csv).
