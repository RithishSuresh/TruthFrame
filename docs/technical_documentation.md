# TruthFrame AI — Technical & Forensic Methodology

## 1. Why Pair-Aware Splitting Matters
The dataset consists of 106 videos arranged as 53 matched pairs (`v1..v53` genuine, `vs1..vs53` manipulated). Random frame-level or video-level splitting would place a real video and its corresponding swapped/manipulated counterpart into both training and test splits, causing severe identity/background leakage and artificially inflated accuracy. `ml/create_splits.py` groups strictly by `pair_id`, guaranteeing disjoint subjects across Train (37 pairs / 74 videos), Validation (8 pairs / 16 videos), and Test (8 pairs / 16 videos).

## 2. Model Input Preprocessing Consistency
Inspection of the saved `models/truthframe_cnn_lstm.keras` model revealed an embedded `Rescaling(scale=1/127.5, offset=-1)` layer expecting `[0, 255]` (`uint8`-range) RGB inputs of shape `(None, 10, 224, 224, 3)`. Both `backend/services/video_forensics.py` and `ml/evaluate_model.py` supply `uint8` RGB sequences matching `X_validation_uint8.npy` and `X_test_uint8.npy`.

## 3. Sequence-Aware Grad-CAM Validity & Caveats
In `TruthFrame_CNN_LSTM`, `TimeDistributed` wraps `mobilenetv2_1.00_224`, whose final spatial activation layer `out_relu` outputs a `(7, 7, 1280)` feature tensor before `GlobalAveragePooling2D`. Using `tf.GradientTape`, `backend/services/model_service.py` differentiates the **pre-sigmoid logit** (toward `FAKE` if $p \ge 0.5$, or `REAL` if $p < 0.5$) through `LSTM(128)` and `GlobalAveragePooling2D` back to `out_relu` across all 10 timesteps.

**Technical Limitations:**
- Spatial activations are `7×7` upsampled to `224×224`, providing coarse regional attribution rather than pixel-exact tampering masks.
- Because gradients flow back through the `LSTM`, frame $t$'s heatmap reflects frame $t$'s contribution to the *sequence-level* decision, not isolated single-frame authenticity.
- The `MobileNetV2` weights are frozen ImageNet weights; attention overlays are exploratory diagnostics and never forensic proof.

## 4. Experimental Calibration & `INCONCLUSIVE` Band
Measured performance on the held-out `16`-video test split is **50.0% accuracy** (ROC-AUC `0.5469`, Confusion Matrix `[[4, 4], [4, 4]]`), and validation probabilities (`n=16`) cluster in `[0.2333, 0.6709]`. Using only the validation split (never touching the test split), we evaluated an experimental `[0.42, 0.58]` `INCONCLUSIVE` uncertainty band and experimental Platt scaling (`LogisticRegression` on validation logits). Because `n=16` is very small, calibration and threshold bands are explicitly flagged as **experimental** in the UI, API responses, and PDF reports.
