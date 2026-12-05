# Advanced sunflower classifier and segmentation handoff

This local implementation follows the original Swin Transformer assignment. Piyush's published Colab experiment used its own split and is a separate run.

## Reproduce the classifier

From the project root, using the existing baseline Python environment:

```powershell
.\.venv\Scripts\python.exe advanced_ml/swin_classifier.py train
.\.venv\Scripts\python.exe advanced_ml/swin_classifier.py evaluate
```

The classifier uses torchvision Swin-T with ImageNet initialization and 160 × 160 normalized RGB images. Training caches features from the frozen early layers and updates the last transformer block, final normalization and five-class head. AdamW uses learning rates of 0.00003 for the transformer block and normalization and 0.0005 for the head. Cosine scheduling runs over 12 epochs with shuffled batches of 32 and seed 42. Validation macro F1 selects the first highest-scoring checkpoint. The model saves the SHA-256 of the manifest alongside the weights. The inference function predict_stage accepts a Pillow image and returns a zero-based class ID, stage name and confidence.

## Segmentation annotation handoff

The dataset ZIP contains stage photographs and supplied augmentations. No ground-truth pixel masks were identified. The pilot CSV selects one image per similarity group, balanced across stages within each split. It lists 40 training, 15 validation and 15 held-out test photographs. This is a proposed initial annotation batch. Adequacy for segmentation training must be assessed once annotations are available.

For each listed original, create a single-channel PNG at the original image dimensions. Assign background 0, bud or green head tissue 1, petals 2 and central disc 3. Agree on handling occlusion and ambiguous tissue with the annotator before labeling the full batch. Review masks overlaid on the original photos, and reserve test masks for final scoring. Train SegFormer after reviewed training and validation masks are available. Report per-class IoU and Dice on held-out masks.

## Completed run

Selected epoch 8. Validation macro F1 was 0.9826. On the shared test set, 164 of 171 predictions were correct (95.91% accuracy, 0.9591 macro F1). See results/team_comparison.csv for all four models. The weights are stored in models/swin_t.pt through Git LFS. The training manifest SHA-256 was b027385823564a71ca3af2a4c6fade7b81db3e1dba8bc40963db609fac4a69c2. These figures describe a single image-level split. Generalization to unseen plants remains unverified.
