PRD 1: ADAS & Autonomous Robot Vision in Adverse Weather (Adverse Weather Perception CNN Pipeline)

1. Objective
⚬ Build a single-pass (T=1) lightweight RGB CNN pipeline for real-time ADAS and autonomous robotics vision.
⚬ Provide robust scene reconstruction, hazard detection, and classification under severe weather (heavy rain, fog, snow, dust, underwater turbidity).
⚬ Achieve end-to-end pipeline latency under 33ms (≥30 FPS) to meet safety-critical ISO 26262 ASIL-B requirements.
⚬ Ensure continuous operation independent of connectivity, with robust black-box logging for post-incident analysis.

2. Data Synthesis & Preprocessing
⚬ Adapt the Corruption Engine (models/denoiser/corruption.py) to simulate adverse weather conditions (rain streak overlays, atmospheric scattering haze, snow occlusion, underwater marine snow).
⚬ Generate strict 1:1 corrupted-to-clean training pairs from clear-weather datasets.
⚬ Source baseline data from BDD100K, Foggy Cityscapes, RainCityscapes, nuScenes, ACDC, SUIM, and Brackish Underwater Dataset.
⚬ Feed real-time RGB frames from GMSL2/MIPI CSI-2 buses into the pipeline via pybind11 zero-copy bridge (src/cpp/pybind_bridge.cpp).
⚬ Enforce a critical constraint for Stage 2: Training data must contain ZERO hazard/anomaly samples.

3. Model Architecture
Component	Specification
Adverse Weather Denoiser	LightweightUNet (models/denoiser/model.py); Conv2d + BatchNorm2d + SiLU + nearest-neighbor upsampling; single-pass RGB (or 3-frame stack); MSE + SSIM loss
Scene Anomaly Detector	CNNAutoencoder (models/detector/autoencoder.py); convolutional RGB autoencoder; Pixel-wise MSE subtraction; trained on normal scenes ONLY
Tactical Decision Logic	TacticalDecisionLogic (src/python/tactical_logic.py); Morphological filtering (open+close); NMS with IoU
Hazard Classifier	MobileNetV3Classifier (models/classifier/mobilenet_v3.py); Depthwise separable inverted residuals; temperature-scaled softmax readout; 64x64 RGB input crop; Cross-Entropy loss
Real-time Bridge & Heatmap	AnomalyCalculus (src/cpp/anomaly_calculus.hpp); pybind11 zero-copy; C++ pixel-wise MSE; Gaussian smoothing
Offline Logger	SHARPOfflineResilienceManager (src/python/sharp_resilience.py); SQLite telemetry buffer; background network heartbeat

4. Export & Hardware Handoff
⚬ Export models directly to ONNX format (opset 17, T=1 single-pass) for deterministic INT8/FP16 compilation on automotive-grade compute (NVIDIA DRIVE Orin TensorRT, Qualcomm Ride QNN, TI TDA4 TIDL).
⚬ Implement a direct raw frame pass-through fallback to ensure downstream perception receives unmodified feed if the CNN pipeline fails.
⚬ Integrate graceful degradation mechanisms under thermal throttling, ensuring partial system capability is maintained.
