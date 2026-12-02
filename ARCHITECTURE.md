# Architecture: ADAS & Autonomous Robot Vision in Adverse Weather

## System Overview

The adverse weather perception pipeline utilizes single-pass (T=1) lightweight RGB Convolutional Neural Networks (CNNs) to provide real-time noise filtering, scene reconstruction, hazard detection, and classification. The system operates in three primary stages to ensure safety-critical latency (under 33ms) and compliance with ISO 26262 ASIL-B.

> [!IMPORTANT]
> The end-to-end processing latency must remain under 33ms to ensure a minimum of 30 FPS. Any sub-component exceeding its timing budget will trigger thermal or processing degradation modes.

> [!CAUTION]
> If the CNN pipeline fails or times out, the raw unedited camera frames must instantly bypass the processing pipeline directly to the downstream perception blocks. Never suppress the raw visual feed.

## Architectural Pipeline

```mermaid
flowchart TD
    subgraph Input
        Cam[RGB Camera Feed] --> ZeroCopy[pybind11 Zero-Copy Bridge]
    end

    subgraph Stage 1: Adverse Weather Denoiser
        ZeroCopy --> LightweightUNet[LightweightUNet CNN]
        LightweightUNet -- Sigmoid Readout --> CleanImage[Weather-Stripped RGB Image]
    end

    subgraph Stage 2: Scene Anomaly Detector
        CleanImage --> CNNAutoencoder[CNNAutoencoder]
        CleanImage --> MSEDiff[AnomalyCalculus]
        CNNAutoencoder --> Recon[Reconstructed Baseline]
        Recon --> MSEDiff
        MSEDiff -- C++ Pixel-wise MSE --> Heatmap[Anomaly Heatmap]
        Heatmap --> TDL[TacticalDecisionLogic NMS]
    end

    subgraph Stage 3: Hazard Classifier
        TDL -- Bounding Boxes --> Crop[64x64 ROI Cropping]
        Crop --> MobileNetV3[MobileNetV3Classifier]
        MobileNetV3 -- Temperature-Scaled Softmax --> ClassPred[Hazard Classification]
    end

    subgraph Infrastructure
        ClassPred --> Logger[SHARPOfflineResilienceManager]
        Logger --> OfflineDB[(SQLite Telemetry)]
    end
```

## Shared Infrastructure Mapping

| Component | Repository Path | Specific Implementation |
|-----------|-----------------|-------------------------|
| Denoiser CNN | `models/denoiser/model.py` | `LightweightUNet` with `ConvBlock`, `UpConvBlock` (`Conv2d` + `BN` + `SiLU`) |
| Anomaly Detector | `models/detector/autoencoder.py` | `CNNAutoencoder` single-pass RGB convolutional autoencoder |
| Hazard Classifier | `models/classifier/mobilenet_v3.py` | `MobileNetV3Classifier` with depthwise separable inverted residuals |
| Synthetic Corruptions | `models/denoiser/corruption.py` | Deterministic `corrupt_image` / `generate_pair` |
| Logic & Filtering | `src/python/tactical_logic.py` | `TacticalDecisionLogic` morphological filtering, NMS with IoU |
| Heatmap Generation | `src/cpp/anomaly_calculus.hpp` | `AnomalyCalculus` C++ pixel-wise MSE, Gaussian smoothing |
| Frame Ingestion | `src/cpp/pybind_bridge.cpp` | `pybind11` bridge `cv::Mat` ↔ numpy |
| System Resilience | `src/python/sharp_resilience.py` | `SHARPOfflineResilienceManager` SQLite offline telemetry, heartbeat |

## Key Design Decisions Explained

| Decision | Rationale |
|----------|-----------|
| **Single-Pass RGB CNN (`T=1`)** | Dense-tensor automotive NPUs (NVIDIA DRIVE Orin, Qualcomm Ride, TI TDA4) execute single-pass CNNs 5×–8× faster than statically unrolled SNNs with mature INT8/FP16 compilation. Multi-frame temporal filtering can be added via channel-stacked `(t-2, t-1, t)` inputs at `1×` compute. |
| **Nearest-Neighbor Upsample + 3×3 Conv** | Eliminates transposed-convolution checkerboard artifacts and lowers cleanly across TensorRT, QNN, and TIDL. |
| **Zero Anomaly Training (Stage 2)** | `CNNAutoencoder` learns the manifold of safe, normal driving conditions. Any unknown object or road defect yields elevated reconstruction error. |
| **Temperature-Scaled Softmax** | Provides calibrated confidence scores for `64x64` ROI classification, critical for safe autonomous decision-making. |
| **Pybind11 Zero-Copy Bridge** | Eliminates memory copy overhead between C++ frame grabbers and Python inference, required to meet the 33ms latency budget. |

> [!NOTE]
> Training for `CNNAutoencoder` uses clear-weather datasets such as BDD100K, Cityscapes, and SUIM; `LightweightUNet` pairs clear frames with synthetic corruptions from `models/denoiser/corruption.py`.

## Export Deliverables

* `adas_denoiser_cnn.onnx`: Single-pass `LightweightUNet` for Stage 1.
* `adas_anomaly_autoencoder_cnn.onnx`: `CNNAutoencoder` for normal scene reconstruction.
* `adas_hazard_classifier_mobilenetv3.onnx`: `MobileNetV3Classifier` fixed `64x64` input hazard classifier.
* `calibration_data/`: Quantization and calibration dataset for hardware accelerators (NVIDIA Orin / Qualcomm Ride / TI TDA4).
* `validation_suite.py`: E2E latency and accuracy validation script enforcing ASIL-B bounds.

## Project Structure

```text
adas/
├── src/
│   ├── cpp/
│   │   ├── anomaly_calculus.hpp
│   │   ├── pybind_bridge.cpp
│   └── python/
│       ├── tactical_logic.py
│       └── sharp_resilience.py
├── models/
│   ├── denoiser/
│   │   ├── model.py                 # LightweightUNet
│   │   ├── corruption.py            # Synthetic corruption
│   │   ├── train.py
│   │   ├── export.py
│   │   └── validate.py
│   ├── detector/
│   │   ├── autoencoder.py           # CNNAutoencoder
│   │   └── train_cnn_autoencoder.py
│   └── classifier/
│       └── mobilenet_v3.py          # MobileNetV3Classifier
├── tests/
│   └── test_cnn_models.py           # Unit & ONNX parity tests
├── PRD.md
└── ARCHITECTURE.md
```
