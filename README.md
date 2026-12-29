---
title: VisionSeq AI Static Studio
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: mit
short_description: Interactive CNN and sequence learning studio
---

# 🧠 VisionSeq AI Static Studio

**VisionSeq AI** is an educational project exploring two important deep learning domains: Convolutional Neural Networks (CNNs) and Recurrent Neural Networks (RNNs).

The repository contains two separate application experiences:

1. **FastAPI Local Application:** A Python-based CNN and sequence-model demonstration environment using PyTorch.
2. **Hugging Face Static Studio:** A browser-based educational simulation built with HTML, CSS, and JavaScript.

These applications have separate execution environments and deployment configurations.

> **Educational disclaimer:** This project is intended for learning and experimentation. Its synthetic demonstrations and outputs are not validated medical diagnoses, financial forecasts, or real-world predictive services.

## Project Features

- **VisionCNN:** CNN classification demonstration and feature-map exploration.
- **SequenceRNN:** RNN, LSTM, and GRU sequence forecasting demonstrations.
- **Model Comparison:** Compare sequence-model evaluation metrics.
- **Conv2D Filter Sandbox:** Explore convolution operations and image-filter behavior.
- **Architectural Learning Guide:** Understand spatial feature extraction and temporal sequence modeling.
- **Interactive Static Studio:** Browser-based convolution, sequence, and learning simulations.

## Repository Architecture

| Component | Technology | Execution |
|---|---|---|
| CNN and RNN backend | Python, FastAPI, PyTorch | Local |
| CNN model | PyTorch | Local |
| RNN, LSTM, GRU models | PyTorch | Local |
| Static Studio | HTML, CSS, JavaScript | Browser |
| Visualizations | Chart.js | Browser |
| Automated tests | Python unittest | Local |

## Windows Local Setup — FastAPI Application

### Prerequisites

- Windows 10 or Windows 11
- Python 3.13
- PowerShell
- Git

### 1. Clone the repository

```powershell
git clone https://github.com/Chinmy2201/VisionSeq-AI-Static-Studio.git
cd VisionSeq-AI-Static-Studio
```

### 2. Create a virtual environment

```powershell
py -3.13 -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Launch the application

```powershell
.\run.ps1
```

The Windows launcher verifies the virtual environment, required model-weight files, scaler file, and port availability before starting FastAPI.

Application URL:

`http://127.0.0.1:8090`

Interactive API documentation:

`http://127.0.0.1:8090/docs`

Press `Ctrl+C` in the launcher terminal to stop the server.

### 5. Run the command-line demonstration

```powershell
.\.venv\Scripts\python.exe .\demo_cli.py
```

### 6. Run automated tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Hugging Face Static Studio

The Hugging Face deployment runs a separate, fully client-side educational application.

### Static Studio features

- Interactive 3×3 convolution kernels.
- Input patterns and convolution sweeps.
- Normalized feature-map visualizations.
- Sequence patterns and forecast-horizon controls.
- Hidden-state unrolling demonstrations.
- CNN versus RNN architectural comparison.
- Learning Center and knowledge quiz.
- Responsive dark interface.

**The Static Space does not run the FastAPI backend or load the PyTorch model weights.** Its calculations run in the browser.

### Run the Static Studio locally

Open `index.html` in a modern browser, or run:

```powershell
python -m http.server 7860
```

Visit:

`http://localhost:7860`

Chart.js is loaded from a CDN. A canvas fallback is available when Chart.js is unavailable.

### Hugging Face deployment

Create a public Hugging Face Static Space and configure its repository metadata using the YAML front matter at the beginning of this README.

The upload utility targets:

`chinmyan-hurukadli/visionseq-ai-static-studio`

It uploads only these four files:

- `README.md`
- `index.html`
- `assets/styles.css`
- `assets/app.js`

The FastAPI backend, model weights, notebooks, tests, and Windows launcher are not uploaded to the Static Space.

### Upload using Windows PowerShell

Install the optional Hugging Face uploader dependency into the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -U huggingface_hub
```

Run the upload utility:

```powershell
.\.venv\Scripts\python.exe .\upload_hf_static_space.py
```

The utility accepts an `HF_TOKEN` environment variable or prompts for a token without displaying its input. Use a fine-grained token with write access to the target Space.

The utility does not create the Space.

## Model and Data Files

The local FastAPI application expects the following files:

```text
data/
├── cnn_weights.pth
├── rnn_weights.pth
├── lstm_weights.pth
├── gru_weights.pth
└── scaler_bounds.npy
```

The Windows launcher checks for these files before starting the application.

## Testing and Validation

The project includes automated model-readiness tests.

Run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Python compilation checks:

```powershell
.\.venv\Scripts\python.exe -m py_compile app.py demo_cli.py
```

## Important Notes

- The FastAPI application and Hugging Face Static Studio are separate execution environments.
- Model weights are required for the local FastAPI application.
- The Static Space is independent of the local Python environment.
- The project uses synthetic demonstration data; its outputs should not be interpreted as validated real-world predictions.
- Keep access tokens and other credentials out of source control.

## License

This project is released under the MIT License. See `LICENSE` for details.
