# Baseline provenance and execution tracking

This folder deliberately does **not** contain fictional executable configs for official baseline implementations. For each baseline reported in the article, create a verified experiment record only after installing the actual external repository and confirming its original configuration:

- Faster R-CNN, RetinaNet, EfficientDet-D2;
- YOLOv8s/m, YOLOv10s, YOLO11s/m;
- Deformable DETR, DINO, RT-DETR-L, RT-DETRv2;
- Bian's method and AF-RT-DETR (identify exact source papers and released code).

For each real run, record `name`, `upstream_repo`, `upstream_commit`, `license`, `pretrained_checkpoint_source`, `pretrained_checkpoint_sha256`, `dataset_version`, `split_manifest_sha256`, `input_size`, `augmentations`, `batch_size`, `optimizer`, `learning_rate`, `schedule`, `epochs`, `seed`, `hardware`, `checkpoint`, and `prediction_file`. Avoid mixing test results from different splits or datasets.

Do not label the internal A0 from `configs/A0.json` as official RT-DETR-L.
