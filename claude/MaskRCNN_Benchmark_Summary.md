# Mask R-CNN Benchmark: Results and Decision

## Conclusion

A second detection model — Mask R-CNN with a ResNet-50 backbone — was trained on the same data as the existing YOLOv8 detector and evaluated on the same three held-out plates (1B010N, 1B08N, 1B17N). Mask R-CNN matched YOLOv8 on recall (the share of real barnacles found) but produced many more false alarms, so its precision (the share of detections that were genuine barnacles) was substantially lower. It also trained roughly 2.5 times more slowly per epoch on the same hardware. YOLOv8 remains the detection model going forward; Mask R-CNN has been dropped.

---

## Why We Tried It

The closest published work to BarnacleCounter — Huang et al. (2026, *Materials* 19:691; https://doi.org/10.3390/ma19040691) — used Mask R-CNN to count encrusting organisms on settlement panels and reported precision 0.89 and recall 0.86. Those panels held at most about 110 organisms each. Our plates hold 3,000–8,700 barnacles and are photographed at 5408×3600 pixels, so the two settings differ greatly in density. We ran Mask R-CNN anyway to understand whether that published approach would transfer to our much denser images.

Mask R-CNN is a two-stage detector: it first proposes candidate regions, then examines each region individually to decide whether it contains an object and what species it belongs to. This design has worked well on images with tens to a few hundred objects. YOLOv8 is a one-stage detector: it scans the entire image in a single pass and outputs all predictions at once, without a separate proposal step.

---

## How the Models Were Compared

Both models were trained on the same 1,024×1,024 pixel tiles cut from 11 training plates, using labels generated from the researcher's hand-placed dots (58% from SAM2 outlines, 42% fallback circles where barnacles were too tightly packed to separate automatically). Three plates were held out for evaluation and never seen during training.

A detection was scored as correct if one of the researcher's dots fell inside the predicted bounding box. Precision is the fraction of predicted barnacles that had a dot inside them; recall is the fraction of dots covered by at least one prediction. Both metrics were computed at the confidence threshold that maximised the harmonic mean of precision and recall (the F1 score). Because both models can produce overlapping duplicate predictions in densely tiled images, overlapping detections were removed from both using the same procedure before final scoring.

---

## How Mask R-CNN Performed Worse

Before duplicate removal, Mask R-CNN's precision and recall were 0.78 and 0.69 (treating species identity as irrelevant), compared with 0.85 and 0.90 for YOLOv8. After duplicate removal, both models improved, but Mask R-CNN improved less:

- **Ignoring species:** Mask R-CNN precision 0.74 / recall 0.89; YOLOv8 precision 0.89 / recall 0.89.
- **Species must be correct:** Mask R-CNN 0.65 / 0.78 (precision / recall); YOLOv8 0.80 / 0.80.
- **By species:** for dark barnacles, Mask R-CNN reached precision 0.65 and recall 0.84; YOLOv8 reached 0.85 and 0.86. For white barnacles, Mask R-CNN reached precision 0.85 and recall 0.95; YOLOv8 reached 0.93 and 0.93.

The practical consequence is clearest when precision is held constant. At a threshold where precision approaches 0.90, Mask R-CNN covered only about 35% of barnacles; YOLOv8 covered 89% at the same precision level. Mask R-CNN's false alarms were concentrated in the darker species and would inflate apparent barnacle counts substantially unless filtered aggressively, which then costs recall.

---

## How Mask R-CNN Trained More Slowly

Mask R-CNN processed one tile per gradient step and took approximately 39 minutes per epoch (one complete pass through the 968 training tiles). It ran for 16 epochs in 10.4 hours before early stopping; the best checkpoint was saved at epoch 6, meaning the model stopped improving after less than four hours of training. YOLOv8 processed two tiles per step and took approximately 15 minutes per epoch; it ran for 66 epochs in 17.1 hours with its best checkpoint at epoch 41. The per-epoch overhead was 2.5 times higher for Mask R-CNN on the same Apple-silicon GPU.

---

## Why: Measured Causes and Reasonable Inferences

**What was measured.** The most direct cause of lower precision is cross-species duplicate detections. Mask R-CNN scores each species independently, so a single barnacle often produced both a "white" and a "dark" prediction. Measured across the validation data, 31% of Mask R-CNN's raw detections overlapped a detection of the opposite species. Removing these duplicates recovered much of the lost precision, but duplicates accounted for only about one quarter of the total false alarms. The remaining three quarters were boxes with no barnacle dot inside at all — genuine false detections, not just misclassified duplicates.

Overfitting was also clearly measured. Training loss fell at every epoch, while validation loss stopped improving after epoch 6 and then rose through epoch 16. The model was memorising features of the 11 training plates rather than learning patterns that transfer to new plates.

**What is inferred, not tested.** The two-stage architecture is designed for images with tens to a few hundred objects. To handle tiles holding up to 900 barnacles, the default detection limit of 100 had to be raised tenfold, and the model had no other structural adjustment for extreme density. Mask R-CNN also has many more parameters than YOLOv8n-seg — it is a considerably larger network — which makes overfitting more likely given only 11 training plates. The slower training speed follows from the same sources: a larger network, the two-stage pipeline, and the per-barnacle mask preparation at every step.

The implementation also differed from Huang et al. in respects that were not reproduced: the Dice loss term they included for mask quality was not implemented here (standard mask loss only); empty background tiles were excluded from training, so the model never trained on pure-background patches; and the best checkpoint was selected by validation loss, which is a rough proxy for detection quality. Any of these choices may have cost some accuracy. The result therefore shows that this particular implementation performed clearly worse than YOLOv8, not that Mask R-CNN could never be competitive in this application at higher barnacle densities.

---

## Caveats Applying to Both Models

The confidence threshold and the duplicate-removal parameters were chosen on the same three plates used for evaluation, so the reported numbers will likely be slightly lower on new plates. Scoring is based on dot positions, not mask outline quality. And species classification accuracy appears to be bounded at roughly 90% by the quality of the hand-placed training labels, a ceiling that affects any model trained on these data.

---

## Stored Artefacts

| Artefact | Location |
|---|---|
| Model weights (best checkpoint) | `models/maskrcnn_v2/` |
| Training log (per-epoch losses and timings) | `models/maskrcnn_v2_train.log` |
| Evaluation predictions and metrics | `data/maskrcnn_v2_eval/` |
| Training script | `scripts/train_maskrcnn.py` |
| Evaluation script | `scripts/eval_maskrcnn.py` |
| COCO-format conversion script | `scripts/yolo_to_coco.py` |
