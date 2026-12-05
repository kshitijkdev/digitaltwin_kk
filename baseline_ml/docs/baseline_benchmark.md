# Kshitij's baseline benchmark

Three classifiers were trained and evaluated on the same five growth stages. ResNet50 led on validation macro F1 (0.9826) and scored 0.9363 on the held-out test set. The custom CNN classified one additional test photograph correctly. This single split gives limited evidence for ranking the architectures.

| Model | Selected epoch | Validation macro F1 | Test correct / 171 | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 10 | 0.9375 | 161 | 0.9415 | 0.9420 | 0.9409 | 0.9413 |
| ResNet50 | 19 | 0.9826 | 160 | 0.9357 | 0.9363 | 0.9404 | 0.9363 |
| EfficientNetV2-S | 22 | 0.9529 | 160 | 0.9357 | 0.9325 | 0.9385 | 0.9347 |

## Dataset and evaluation

The benchmark manifest is [split_manifest_70_15_15.csv](../shared/split_manifest_70_15_15.csv). The earlier audit's 60/20/20 manifest is retained as a historical proposal. The agreed 70/15/15 protocol uses 801 training, 173 validation and 171 test originals after removing 110 exact repeats. For each stage, assign whole similarity groups in descending size to the fold with the largest remaining image deficit. Seed 42 breaks equal-size group ordering. Original class IDs and image IDs are preserved. All supplied augmentations are excluded.

Select the highest validation macro F1 checkpoint for each model, breaking ties in favor of the first epoch. Each model has one saved checkpoint. After training all three, load each checkpoint and predict the same 171 held-out images. Macro metrics weight the five stages equally. ResNet50's most frequent error was classifying Wilted as Full Bloom (6 of 42 Wilted images). These are folder-label comparisons. Repeated views of individual plants can survive the similarity screen. Generalization to new plants, farms and capture conditions needs independently grouped data.

## Training

The custom CNN uses three convolutional blocks and an adaptive pooled classifier, trained from scratch for 16 epochs on 80 × 80 RGB images with random horizontal batch flips. ResNet50 and EfficientNetV2-S use frozen torchvision ImageNet backbones and train a linear five-stage head for 40 epochs on features from 160 × 160 images. All models use ImageNet RGB normalization, AdamW (learning rate 0.001), cross-entropy, batch size 32 and seed 42. The square resize changes the source aspect ratio. Input resolution, initialization and augmentation differ, so the comparison measures these complete training configurations. Single-run CPU timings in the results exclude file loading and preprocessing.

## Reproduce and integrate

Use Python 3.12.10 and the library versions in results/run.json, with torch 2.14.1, torchvision 0.29.1 and matplotlib 3.9.3. Run notebooks 01 through 06 in order. Initial transfer training downloads torchvision's default pretrained weights. Alternatively, after notebooks 01 and 02, run these commands from the project root.

```
python baseline_ml/src/baselines.py train
python baseline_ml/src/baselines.py evaluate
python baseline_ml/src/figures.py
```

The models directory contains the full inference weights, class labels, input size, selected epoch and manifest fingerprint for each classifier. The metrics directory includes training histories, test predictions by image ID, five-class reports and confusion matrices. During integration, evaluate Piyush's independently trained model against the same versioned test image IDs and report the same macro metrics.
