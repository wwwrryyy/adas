PRD 1: ADAS & Autonomous Robot Vision in Adverse Weather (Adverse Weather Perception SNN Pipeline)

1. Objective
⚬ Repurpose battlefield SNN architectures for real-time ADAS and autonomous robotics vision.
⚬ Provide robust scene reconstruction, hazard detection, and classification under severe weather (heavy rain, fog, snow, dust, underwater turbidity).
⚬ Achieve end-to-end pipeline latency under 33ms (≥30 FPS) to meet safety-critical ISO 26262 ASIL-B requirements.
⚬ Ensure continuous operation independent of connectivity, with robust black-box logging for post-incident analysis.

2. Data Synthesis & Preprocessing
⚬ Adapt the Corruption Engine (models/despeckler/corruption.py) to simulate adverse weather conditions (rain streak overlays, atmospheric scattering haze, snow occlusion, underwater marine snow).
⚬ Generate strict 1:1 corrupted-to-clean training pairs from clear-weather datasets.
⚬ Source baseline data from BDD100K, Foggy Cityscapes, RainCityscapes, nuScenes, ACDC, SUIM, and Brackish Underwater Dataset.
⚬ Feed real-time RGB frames from GMSL2/MIPI CSI-2 buses into the pipeline via pybind11 zero-copy bridge (src_cpp/src/pybind_bridge.cpp).
⚬ Enforce a critical constraint for Stage 2: Training data must contain ZERO hazard/anomaly samples.

3. Model Architecture
Component	Specification
Adverse Weather Denoiser	SpikingUNet (S-UNet) (models/despeckler/model.py); LIF (β=0.85); Fast Sigmoid (slope=25); V_mem readout; MSE + SSIM loss
Scene Anomaly Detector	SNNAutoencoder (model_training/SNN_Architecture.py); convolutional SNN; Pixel-wise MSE subtraction; trained on normal scenes ONLY
Tactical Decision Logic	TacticalDecisionLogic (src_python/tactical_logic.py); Morphological filtering (open+close); NMS with IoU
Hazard Classifier	Spiking MobileNetV3; Depthwise separable convs; Rate coding readout with temperature scaling; 64x64 input crop; Cross-Entropy loss
Real-time Bridge & Heatmap	AnomalyCalculus (src_cpp/include/anomaly_calculus.hpp); pybind11 zero-copy; C++ pixel-wise MSE; Gaussian smoothing
Offline Logger	SHARPOfflineResilienceManager (src_python/sharp_resilience.py); SQLite telemetry buffer; background network heartbeat

4. Export & Hardware Handoff
⚬ Export models to ONNX format, with static temporal unrolling for embedding on automotive-grade compute (NVIDIA DRIVE Orin, Qualcomm Ride, TI TDA4).
⚬ Implement a direct raw frame pass-through fallback to ensure downstream perception receives unmodified feed if the SNN pipeline fails.
⚬ Integrate graceful degradation mechanisms under thermal throttling, ensuring partial system capability is maintained.
