---
title: VisionSeq AI Static Studio
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: mit
short_description: Learn CNN and sequence concepts interactively
---

# 🧠 VisionSeq AI Static Studio

**VisionSeq AI Static Studio** is a polished, fully client-side Hugging Face Static Space for learning the high-level intuition behind convolutional neural networks and recurrent sequence models.

> **This project is an educational simulation.** It does not provide trained-model inference, medical diagnosis, financial forecasting, or other real-world predictions.

## Features

- **CNN Filter / Feature Map Explorer** - Interactive 3×3 kernels, input patterns, convolution sweeps, and normalized feature maps
- **RNN / Sequence Forecast Lab** - Sequence patterns, noise and horizon controls, step-by-step hidden-state unrolling, and Chart.js visualization
- **Vision vs. Sequence comparison** - Side-by-side spatial and temporal representation concepts
- **Learning Center** - Concise explanations of filters, pooling, RNNs, LSTM gates, and GRUs
- **Short knowledge quiz** - Immediate feedback and answer review
- **Responsive dark modern UI** - Desktop navigation and mobile layout
- **No backend or API** - All calculations run locally in the browser

## Run locally

Open `index.html` in a modern browser. For the smoothest local experience, serve the folder:

```bash
python -m http.server 7860
```

Then visit `http://localhost:7860`.

## Offline behavior

The interface and simulations use only HTML, CSS, and vanilla JavaScript. Chart.js is loaded from a CDN, and the sequence chart includes a canvas fallback if Chart.js is unavailable. After the first successful CDN load, normal browser caching may allow cached assets to remain available; the complete interface does not require a server-side process or API.

## Hugging Face deployment

Create a public Hugging Face **Static** Space named `visionseq-ai-static-studio`, then upload only these files:

- `README.md`
- `index.html`
- `assets/styles.css`
- `assets/app.js`

The repository also contains a separate FastAPI application, model weights, and notebooks. Those are not part of the Static Space upload; the Space runs only the browser-based simulation.

For Windows PowerShell, run the uploader from the project folder after creating the Space and a fine-grained token with write access to that Space:

```powershell
python -m pip install -U huggingface_hub
python .\upload_hf_static_space.py
```

The script prompts for the token without echoing it and uploads only the four listed static files. It does not create the Space or upload the backend, weights, notebook, or other project files.
