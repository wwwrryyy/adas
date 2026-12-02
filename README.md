# ADAS Adverse Weather Perception

Camera perception pipeline for detecting road hazards in adverse weather (rain, fog, snow, dust), combining Python neural models with a C++ processing bridge.

For full specifications and system design, see [`PRD.md`](./PRD.md) and [`ARCHITECTURE.md`](./ARCHITECTURE.md).

## Directory Layout

```text
adas/
├── models/
│   ├── denoiser/      # Stage 1 lightweight RGB CNN denoiser, training, validation, and ONNX export
│   ├── detector/      # Stage 2 RGB CNN autoencoder and training script
│   └── classifier/    # Stage 3 MobileNetV3 ROI hazard classifier
├── src/
│   ├── cpp/           # C++ frame ingestion, anomaly helpers, and pybind11 bridge
│   └── python/        # Decision logic and offline SQLite logger
├── tests/             # Unit and ONNX Runtime parity tests
└── requirements.txt
```

## Setup

Requires Python 3.10+.

```bash
git clone git@github.com:wwwrryyy/adas.git
cd adas
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To build the C++ extension, use CMake (3.14+) with `src/cpp/CMakeLists.txt`.
