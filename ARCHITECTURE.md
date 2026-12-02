# Architecture: ADAS & Autonomous Robot Vision in Adverse Weather

## System Overview

The adverse weather perception pipeline utilizes Spiking Neural Networks (SNNs) to provide real-time noise filtering, scene reconstruction, hazard detection, and classification. The system operates in three primary stages to ensure safety-critical latency (under 33ms) and compliance with ISO 26262 ASIL-B.

> [!IMPORTANT]
> The end-to-end processing latency must remain under 33ms to ensure a minimum of 30 FPS. Any sub-component exceeding its timing budget will trigger thermal or processing degradation modes.

> [!CAUTION]
> If the SNN pipeline fails or times out, the raw unedited camera frames must instantly bypass the processing pipeline directly to the downstream perception blocks. Never suppress the raw visual feed.

## Architectural Pipeline

```mermaid
flowchart TD
    subgraph Input
        Cam[RGB Camera Feed] --> ZeroCopy[pybind11 Zero-Copy Bridge]
    end

    subgraph Stage 1: Adverse Weather Denoiser
        ZeroCopy --> SpikingUNet[SpikingUNet S-UNet]
        SpikingUNet -- V_mem Readout --> CleanImage[Weather-Stripped Image]
    end

    subgraph Stage 2: Scene Anomaly Detector
        CleanImage --> SNNAutoencoder[SNNAutoencoder]
        CleanImage --> MSEDiff[AnomalyCalculus]
        SNNAutoencoder --> Recon[Reconstructed Baseline]
        Recon --> MSEDiff
        MSEDiff -- C++ Pixel-wise MSE --> Heatmap[Anomaly Heatmap]
        Heatmap --> TDL[TacticalDecisionLogic NMS]
    end

    subgraph Stage 3: Hazard Classifier
        TDL -- Bounding Boxes --> Crop[64x64 ROI Cropping]
        Crop --> MobileNetV3[Spiking MobileNetV3]
        MobileNetV3 -- Rate Coding Readout --> ClassPred[Hazard Classification]
    end

    subgraph Infrastructure
        ClassPred --> Logger[SHARPOfflineResilienceManager]
        Logger --> OfflineDB[(SQLite Telemetry)]
    end
```

## Shared Infrastructure Mapping

| Component | Battlefield Codebase Origin | Specific Implementation |
|-----------|-----------------------------|-------------------------|
| Denoiser SNN | `models/despeckler/model.py` | `SpikingUNet` with `SpikingConvBlock`, `SpikingTransConvBlock`, LIF (β=0.85) |
| Hazard Detector | `model_training/SNN_Architecture.py` | `SNNAutoencoder` convolutional SNN |
| Hazard Classifier | PRD Specification | `Spiking MobileNetV3` with Depthwise separable convolutions |
| Synthetic Corruptions | `models/despeckler/corruption.py` | `Corruption Engine` adapted for rain, haze, snow, marine turbidity |
| Logic & Filtering | `src_python/tactical_logic.py` | `TacticalDecisionLogic` morphological filtering, NMS with IoU |
| Heatmap Generation | `src_cpp/include/anomaly_calculus.hpp` | `AnomalyCalculus` C++ pixel-wise MSE, Gaussian smoothing |
| Frame Ingestion | `src_cpp/src/pybind_bridge.cpp` | `pybind11` Zero-Copy Bridge cv::Mat ↔ numpy |
| System Resilience | `src_python/sharp_resilience.py` | `SHARPOfflineResilienceManager` SQLite offline telemetry, heartbeat |

## Key Design Decisions Explained

| Decision | Rationale |
|----------|-----------|
| **LIF Neurons for Denoising** | Fast-moving artifacts (rain, snow) lack temporal persistence and are attenuated by membrane leak (β=0.85), whereas static objects accumulate V_mem robustly. |
| **V_mem Readout in S-UNet** | Continuous readout from the membrane potential provides smooth image reconstruction, superior to discrete spike trains for dense visual tasks. |
| **Zero Anomaly Training (Stage 2)** | SNNAutoencoder learns the manifold of safe, normal driving conditions. Any unknown object or road defect intrinsically yields high reconstruction error. |
| **Rate Coding with Temperature Scaling** | Provides calibrated confidence scores for the 64x64 ROI classification, critical for safe autonomous decision-making. |
| **Pybind11 Zero-Copy Bridge** | Eliminates memory copy overhead between C++ frame grabbers and Python inference, strictly required to meet the 33ms latency budget. |

> [!NOTE]
> Training for the SNNAutoencoder uses synthetic data from datasets like Foggy Cityscapes, BDD100K, and SUIM for underwater deployment. The corruption engine ensures 1:1 mapping between clean and synthetically weathered images.

## Export Deliverables

* `adas_denoiser_sunet_static_unrolled.onnx`: Static temporal unrolled SpikingUNet for Stage 1.
* `adas_anomaly_autoencoder.onnx`: SNNAutoencoder for normal scene reconstruction.
* `adas_hazard_classifier_mobilenetv3.onnx`: Spiking MobileNetV3 fixed 64x64 input hazard classifier.
* `calibration_data/`: Quantization and calibration dataset for hardware accelerators (NVIDIA Orin/TI TDA4).
* `validation_suite.py`: E2E latency and accuracy validation script enforcing ASIL-B bounds.

## Suggested Project Structure

```text
adas_adverse_weather/
├── src/
│   ├── cpp/
│   │   ├── anomaly_calculus.hpp
│   │   ├── pybind_bridge.cpp
│   ├── python/
│   │   ├── tactical_logic.py
│   │   ├── sharp_resilience.py
├── models/
│   ├── denoiser/
│   │   ├── model.py         # SpikingUNet
│   │   ├── corruption.py    # Weather and marine corruption
│   ├── detector/
│   │   ├── autoencoder.py   # SNNAutoencoder
│   ├── classifier/
│   │   ├── mobilenet_v3.py  # Spiking MobileNetV3
├── export/
│   ├── onnx_exporter.py     # Static temporal unrolling logic
├── tests/
│   ├── test_latency.py      # Validates < 33ms budget
│   ├── test_fallback.py     # Validates raw frame pass-through
├── PRD.md
└── ARCHITECTURE.md
```
