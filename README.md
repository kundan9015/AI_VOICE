# AI-Powered Voice Bot for Customer Support Automation

## Overview
This project implements a production-style voice bot system for customer support automation.

The system supports end-to-end speech interaction:
1. Accept audio from microphone recording flow or uploaded file
2. Convert speech to text with ASR
3. Classify user intent from recognized text
4. Generate a contextual customer-support response
5. Convert response text into speech

The implementation demonstrates an ML + API pipeline integrating speech processing, NLP modeling, and deployment-ready service design.

## Functional Scope
The voice bot is designed to:
1. Accept voice input (uploaded audio and browser recording flow)
2. Support WAV audio input for backend processing
3. Handle noisy or unclear inputs with graceful error responses
4. Return intent confidence and contextual response
5. Provide synthesized response output

## Technical Stack
1. API Framework: FastAPI
2. ASR: Whisper (transformers pipeline)
3. Intent Classification: Fine-tuned DistilBERT sequence classifier
4. Response Generation: FLAN-T5 text2text generation
5. TTS: gTTS

## Model Choices and Justification
1. Whisper (ASR): Strong open-source speech recognition model with good robustness on real-world audio.
2. DistilBERT (Intent): Lightweight transformer suitable for fast supervised intent classification.
3. FLAN-T5 (Response): Instruction-tuned generator appropriate for short, scoped customer support responses.
4. gTTS (Speech output): Simple and reliable speech synthesis for playable response audio.

## System Architecture
The project follows modular separation of concerns:
1. API layer for endpoint contracts and HTTP error mapping
2. Service layer for ASR, intent, response generation, TTS, and orchestration
3. Config layer for model names, paths, and runtime settings
4. Artifacts layer for trained models and evaluation outputs

### Architecture Diagram
```mermaid
flowchart LR
		A[Client UI or API Caller] --> B[/voicebot or step endpoints]
		B --> C[ASR Service - Whisper]
		C --> D[Intent Service - DistilBERT]
		D --> E[Response Service - FLAN-T5]
		E --> F[TTS Service - gTTS]
		F --> G[Audio Response]

		B --> H[/transcribe]
		B --> I[/predict-intent]
		B --> J[/generate-response]
		B --> K[/synthesize]
```

## API Endpoints
Minimum required endpoints are available:
1. POST /transcribe
2. POST /predict-intent
3. POST /generate-response
4. POST /synthesize

Unified endpoint:
1. POST /voicebot (audio to audio)

Support endpoint:
1. GET /audio/{name}

## Setup and Run Instructions
1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Train intent model
```bash
python scripts/train_intent_model.py
```

3. Evaluate intent model
```bash
python scripts/evaluate_intent_model.py
```

4. Run API server
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

5. Open application
1. UI: http://127.0.0.1:8000/
2. Health: http://127.0.0.1:8000/health
3. OpenAPI: http://127.0.0.1:8000/docs

## Evaluation Metrics
Intent metrics are generated at:
1. artifacts/metrics/intent_metrics.json
2. artifacts/metrics/intent_confusion_matrix.png

Current intent evaluation snapshot:
1. Accuracy: 0.5455
2. Precision (macro): 0.4750
3. Recall (macro): 0.6000
4. F1-score (macro): 0.5067

ASR WER requirement:
1. Assignment requires Word Error Rate reporting on a small evaluation set
2. Add a dedicated ASR evaluation script and sample set to report WER in this README

## API Usage Examples

### 1) Transcribe Audio
```bash
curl -X POST "http://127.0.0.1:8000/transcribe" \
	-H "accept: application/json" \
	-H "Content-Type: multipart/form-data" \
	-F "file=@sample.wav"
```

### 2) Predict Intent
```bash
curl -X POST "http://127.0.0.1:8000/predict-intent" \
	-H "Content-Type: application/json" \
	-d '{"text":"Where is my order ORD-10001?"}'
```

### 3) Generate Response
```bash
curl -X POST "http://127.0.0.1:8000/generate-response" \
	-H "Content-Type: application/json" \
	-d '{"text":"Where is my order ORD-10001?","intent":"order_status"}'
```

### 4) Synthesize Speech
```bash
curl -X POST "http://127.0.0.1:8000/synthesize" \
	-H "Content-Type: application/json" \
	-d '{"text":"Your order is in transit.","speaking_rate":1.0}'
```

### 5) End-to-End Voice Bot
```bash
curl -X POST "http://127.0.0.1:8000/voicebot" \
	-H "accept: application/json" \
	-H "Content-Type: multipart/form-data" \
	-F "file=@sample.wav" \
	-F "speaking_rate=1.0"
```

## Dataset Notes
1. Intent training data is in data/intent_dataset.csv
2. Dummy order records with order IDs are in data/order_dummy_dataset.csv
3. Example order format: ORD-10001

## Performance and Production Considerations
1. Target latency: 3-5 seconds for local inference (depends on model load and hardware)
2. GPU is optional; CPU mode is supported
3. Error handling is implemented for invalid or unclear inputs
4. Logging is enabled for request tracing

## Submission Checklist (Drive Link)
Prepare an open-access drive folder containing:
1. Source code
2. This README
3. Trained model artifacts (if required)
4. Evaluation outputs (metrics and confusion matrix)
5. Sample test audio files
6. Screenshots or 3-5 minute demo video

Add your drive URL below:
1. Drive Link: TODO
