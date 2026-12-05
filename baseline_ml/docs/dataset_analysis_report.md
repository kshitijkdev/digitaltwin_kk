# Kshitij's sunflower dataset audit

The split figures below document the initial proposal. The completed benchmark uses the agreed 70/15/15 manifest. See [baseline benchmark](baseline_benchmark.md) for final counts and results.

The downloaded ZIP contains two nested archives. All 1,255 originals and 2,500 supplied augmentations passed ZIP member reading, Pillow verification and full decoding. Every file decoded as RGB JPEG. Width by height took six values in each source: 479 × 854, 480 × 638, 480 × 640 and their landscape counterparts. The most frequent size was 480 × 638 (838 originals, 1,595 augmentations).

| Internal ID | Stage | Original | Supplied augmented | Repeated originals excluded | Train | Validation | Test |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | Young Bud | 238 | 500 | 19 | 137 | 42 | 40 |
| 1 | Mature Bud | 272 | 500 | 19 | 148 | 51 | 54 |
| 2 | Early Bloom | 218 | 500 | 19 | 122 | 37 | 40 |
| 3 | Full Bloom | 213 | 500 | 23 | 110 | 41 | 39 |
| 4 | Wilted | 314 | 500 | 30 | 175 | 60 | 49 |
| | Total | 1,255 | 2,500 | 110 | 692 | 231 | 222 |

The contact sheet shows three files per stage and source in filename order. Some Wilted examples retain yellow petals. The augmented center crops sometimes remove the edge of the flower head. These observations describe the sample only. The stage labels come from folders.

## Leakage evidence

Across both archives, 528 files belong to 253 repeated byte-hash groups. Decoded pixel hashing gives the same totals. The archives share 42 distinct byte hashes. The augmented filenames name operations such as rotation, cropping and blur. The 2,135 close original–augmented pairs found by the perceptual hash screen are candidate relationships, not a verified parent map.

## Shared evaluation proposal

Use the manifest in this module for Kshitij and Piyush's comparison once the team adopts it. The path inside the original archive is the common image ID. Internal class IDs are zero-based. Preserve the distinction between these IDs and the one-based stage numbers in the folder names.

Across originals there are 475 close pairs and 903 connected groups at the chosen perceptual-hash threshold. No detected pair crosses stage labels. Keep one file per decoded-pixel hash, group the remaining images, then assign five stratified group folds with seed 42. The proposed 60/20/20 target leaves every stage represented in each split. Rows marked duplicate are excluded. Supplied augmentations are excluded throughout. Create fresh augmentations only after selecting the training rows.

The manifest supports an image-level benchmark. Cropped views and repeated photographs of one plant may evade the similarity screen. Plant and capture-session independence remain unverified. If source identifiers become available, regroup by those identifiers before using the test set. Use validation for model selection and reserve test for the final shared comparison.

## Reproduction

Run notebooks 01 and 02 in order. Set SUNFLOWER_ZIP to the downloaded archive path if needed. Notebook 01 writes the inventory, dimensions, duplicate lists, candidate pairs, sample sheet, class mapping and manifest. Notebook 02 checks the archive fingerprint and exports the selected original JPEGs. The tested Python and library versions and the input SHA-256 are in results/run.json. This run used Python 3.12.10. The earlier proposed environment was Python 3.11.
