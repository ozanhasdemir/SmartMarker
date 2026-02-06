# SmartMarker

SmartMarker is a local, privacy-focused AI tool that intelligently applies watermarks to images. It uses free LLM models via OpenRouter to analyze image metadata (not pixel data) and decide the optimal watermark and placement.

## Features

- **Privacy First**: No images are ever uploaded. Only text metadata is sent to the AI.
- **AI-Powered**: Intelligently selects the best watermark and position (e.g., placing a white logo on a dark background).
- **Free**: Uses discovered free models on OpenRouter.
- **Batch Processing**: Processes entire folders at once.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure API Key:
   - Copy `.env.example` to `.env`
   - Add your OpenRouter API Key to `.env`

3. Prepare folders:
   - Put your source images in `images/`
   - Put your watermark files (PNG) in `watermarks/`

## Usage

```bash
python smartmarker.py --images ./images --watermarks ./watermarks --output ./output
```

## Structure

- `images/`: Input directory
- `output/`: Processed images
- `watermarks/`: Available watermarks
- `smartmarker.py`: Main CLI tool
- `ai_selector.py`: AI decision logic
- `image_utils.py`: Image analysis and manipulation
