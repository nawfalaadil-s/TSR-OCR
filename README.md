\# TSR OCR V2



A lightweight, CPU-based Tamil and English OCR system

developed for TSR document verification.



\## Model Overview



\- Base architecture: PaddleOCR PP-OCRv5

\- Detection: PP-OCRv5 Mobile Detection

\- Recognition: Custom fine-tuned V2 recognition model

\- Languages: Tamil and English

\- Combined model size: Approximately 13 MB

\- Runtime: PaddlePaddle CPU

\- API framework: FastAPI

\- Training: V1 fine-tuning followed by V2 fine-tuning



\## Features



\- Tamil and English text extraction

\- Automatic text detection

\- Line-level confidence scores

\- Bounding box coordinates

\- JSON response

\- CPU-based inference without GPU

\- API key authentication

\- REST API integration support



\## Installation



Python 3.13 was used for local testing.



Create a virtual environment:



```bash

python -m venv venv

```



Activate on Windows:



```cmd

venv\\Scripts\\activate

```



Activate on Linux:



```bash

source venv/bin/activate

```



Install dependencies:



```bash

python -m pip install -r requirements.txt

```



\## Standalone Inference



```bash

python ocr\_engine.py test.png

```



\## Start the API



Windows CMD:



```cmd

set OCR\_API\_KEY=local-test-key

```



Linux:



```bash

export OCR\_API\_KEY=local-test-key

```



Start the server:



```bash

python -m uvicorn app:app --host 127.0.0.1 --port 8001

```



Swagger documentation:



http://127.0.0.1:8001/docs



\## API Endpoints



| Method | Endpoint | Description |

|--------|----------|-------------|

| GET | /health | Service health check |

| POST | /ocr | Extract text from an image |



The OCR endpoint accepts a multipart image upload

using the field name `file` and requires the

`x-api-key` request header.



The response contains extracted text, confidence,

text regions, bounding boxes and processing time.



\## Performance



Local CPU testing:



| Metric | Result |

|--------|--------|

| Processor | Intel Core i3-10110U |

| RAM | 8 GB |

| Sample page inference | 2.83 seconds |

| Sample model confidence | 87.07% |

| Local API test | HTTP 200 Successful |



These results are from a single sample page.

Model confidence is not measured OCR accuracy.



\## Current Limitations



\- Spacing and spelling errors may occur.

\- Complex table reconstruction is not supported.

\- The API currently accepts images, not PDF files.

\- Linux and cloud performance require validation.



\## Deployment Status



\- Model fine-tuning: Completed

\- Model export: Completed

\- Windows CPU inference: Tested

\- FastAPI integration: Tested locally

\- AWS deployment: Pending

\- TSR integration: Pending



Use a secure API key and private networking or

HTTPS for production deployment.



\## Attribution



Based on PaddleOCR PP-OCRv5 by PaddlePaddle.

This project contains a custom fine-tuned

recognition model and inference pipeline.



Original project:

https://github.com/PaddlePaddle/PaddleOCR



Retain applicable upstream licenses and notices.


## Model Developer

**Name:** Nithin V S  
**Intern ID:** [A2957]  
**Role:** AI/ML Intern  
**Organization:** VDart Academy

### Development Contributions

- OCR model research, evaluation and selection.
- Tamil and English dataset preparation.
- Synthetic training data generation.
- V1 and V2 model fine-tuning.
- Model evaluation and CPU performance benchmarking.
- Standalone OCR inference pipeline development.
- FastAPI development and API testing.
- Model export and deployment configuration.
- Technical documentation for TSR integration.

Developed and fine-tuned the TSR OCR V2 model based on the PaddleOCR PP-OCRv5 architecture.



