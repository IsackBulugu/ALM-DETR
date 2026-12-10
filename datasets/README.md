# Dataset acquisition and access

Images were described as sourced from arecanut field acquisition at CRI-CATAS, Wenchang, Hainan Province, China. Verify these particulars with the original records before release. This repository does **not** redistribute any private photographs, datasets, or annotation rights.

## Expected local layout

```
data/images/train/*.jpg
(data/images/val/, data/images/test/ similarly)
data/labels/train/*.txt
```

Single-class YOLO `.txt`: one line `0 center_x center_y width height` with values normalized to the **original uncropped image**. An empty `.txt` denotes a manually confirmed healthy/negative image. Paths must be unique and each image must have a label file.

## Required manifest

`data/split_manifest.csv`: `image,label,group,split` at minimum, where `group` is the same plant/acquisition source grouping for all related photos and derivatives. Prefer also `original_image_id`, `plant_id`, `date`, `camera`, `annotator`, `review_status`, `sha256` if permitted. All entries in a group must be in the same split.

Manuscript specification targets: 1200 source images, approximately 6000 lesions, 70/15/15 partition and 800 anthracnose vs 400 healthy images. **These numbers are not independently validated by the repository**. Run the audit tool on actual local assets to generate measured counts. For size strata, normalized original-image area <0.0025 is small, 0.0025–<0.0225 medium, >=0.0225 large; these are custom thresholds, not official COCO small/medium/large.

## Privacy and permission

Check permission to redistribute plantation photography and annotations. If public redistribution is prohibited, give the repository a request-access mechanism plus approved sample images. Never push unauthorized original datasets, personally identifying annotations, credential files, or model weights covered by third-party restrictions.
