# PolypScope

Real-time polyp segmentation in colonoscopy video, running entirely in the browser.
CIS 5810 (Computer Vision & Computational Photography) final project, University of Pennsylvania, Fall 2026.

**Live demo:** https://joekojima.github.io/polypscope/ (best in a recent Chrome or Edge with WebGPU)

## What it does
- **Live AI monitor:** real colonoscopy videos play back to back while every frame is segmented live, with a debounced "polyp detected" alert, detections flagged on the timeline, and optional temporal smoothing.
- **Beat the AI:** outline the polyp on 5 held-out test images in 15 seconds each; you and the AI are both scored (Dice) against the expert's outline.
- **Analyze an image:** drop in a frame and get the outline from our best model, a 3-model ensemble with 4 flips each (12 network passes).
- Everything runs locally through [ONNX Runtime Web](https://onnxruntime.ai) on WebGPU, with a CPU (WebAssembly) fallback. No image leaves the computer.

## Model
U-Net with a SegFormer MiT-B2 encoder (27.5M parameters, 256 × 256 input), trained on Kvasir-SEG (800 images), CVC-ClinicDB (612) and PolypGen (1,329 frames from 5 hospitals), with size-balanced sampling and augmentation that imitates other hospitals' scopes. The live view uses one model; the image analyzer averages three models trained with different seeds.

| Test set | Dice |
|---|---|
| Kvasir-SEG test (100 images, our fixed split) | 0.933 |
| CVC-ColonDB + ETIS-Larib + CVC-300 (636 images; no model trains on these) | 0.832 |

The browser models are half-precision (fp16) ONNX exports that reproduce the PyTorch test Dice to within 0.0001. The CPU fallback uses an 8-bit copy, which is faster to download but slightly less accurate.

## Run locally
```bash
python3 -m http.server 8000
```
Then open http://localhost:8000.

## Credits
- Kvasir-SEG: Jha et al., MMM 2020. HyperKvasir (demo videos, CC BY 4.0): Borgli et al., Scientific Data 2020.
- PolypGen: Ali et al., Scientific Data 2023. CVC-ClinicDB: Bernal et al., 2015. CVC-ColonDB: Tajbakhsh et al., 2016. ETIS-Larib: Silva et al., 2014. CVC-300: Vázquez et al., 2017.
- SegFormer / MiT: Xie et al., NeurIPS 2021. segmentation_models.pytorch (Iakubovskii).
- Datasets are used for research and education under their own terms.

**Research demo only: not a medical device, not clinically validated, not for diagnosis.**
