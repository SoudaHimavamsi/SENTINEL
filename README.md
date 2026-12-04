# SENTINEL
### Intelligent Predictive Maintenance System for Industrial IoT

SENTINEL is a machine learning-based predictive maintenance system that detects abnormal industrial sensor behaviour and estimates the Remaining Useful Life (RUL) of equipment.

It combines time-series anomaly detection, historical fault analysis, optional LLM-based decision support, human review, and LSTM-based RUL prediction in a unified dashboard.

## Live Demo

- **Frontend Dashboard:** [SENTINEL](https://sentinel-frontend-foxi.onrender.com/)

## Key Features

- **Anomaly Detection:** Temporal CNN and Isolation Forest models for industrial sensor data.
- **Decision Support:** Agreement analysis, historical fault memory, and optional Groq-based tie-breaking.
- **Human Review:** Review and resolution of detector disagreements.
- **RUL Prediction:** LSTM-based Remaining Useful Life estimation using NASA C-MAPSS FD004.
- **Interactive Dashboard:** Sensor telemetry, anomaly monitoring, model evaluation, and RUL visualization.
- **Backend API:** FastAPI REST endpoints and WebSocket-based telemetry communication.

## System Architecture

```mermaid
flowchart TB
    A["SKAB Dataset"] --> B["Preprocessing"]
    B --> C["Temporal CNN"]
    B --> D["Isolation Forest"]
    C --> E["Agreement Engine"]
    D --> E
    E --> F{"Predictions Agree?"}

    F -->|Yes| G["Record Detector Results"]
    F -->|No| H["Retrieve Historical Fault Cases"]
    H --> I["Groq Tie-Breaker"]
    I --> J["Human Review"]
    J --> K["Resolve Fault Case"]
    K --> H

    L["NASA C-MAPSS FD004"] --> M["Preprocessing"]
    M --> N["LSTM Model"]
    N --> O["RUL Prediction"]

    G --> P["FastAPI Backend"]
    K --> P
    O --> P
    P --> Q["React Dashboard"]

    classDef anomaly fill:#ffffff,stroke:#168bd2,color:#111827,stroke-width:1.5px
    classDef rul fill:#ffffff,stroke:#16a36a,color:#111827,stroke-width:1.5px
    classDef decision fill:#ffffff,stroke:#9254d6,color:#111827,stroke-width:2px
    classDef platform fill:#ffffff,stroke:#9254d6,color:#111827,stroke-width:2px

    class A,B,C,D,E,G,H,I,J,K anomaly
    class L,M,N,O rul
    class F decision
    class P,Q platform
```

The anomaly detection and RUL workflows use separate datasets, models, and preprocessing pipelines. The Groq and human-review path is available when the decision pipeline is configured with a valid API key.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Styling | Tailwind CSS |
| Visualization | Recharts |
| Backend | Python, FastAPI, Uvicorn |
| Machine Learning | PyTorch, Scikit-learn |
| Data Processing | NumPy, Pandas, SciPy |
| Fault Memory | ChromaDB, Sentence Transformers |
| LLM Integration | Groq API |

## Models and Datasets

### Anomaly Detection

Uses the SKAB dataset with eight sensor channels:

- Accelerometer1RMS
- Accelerometer2RMS
- Current
- Pressure
- Temperature
- Thermocouple
- Voltage
- Volume Flow RateRMS

The Temporal CNN and Isolation Forest independently identify abnormal patterns. Their predictions are compared by the agreement engine.

### Remaining Useful Life Prediction

Uses a PyTorch LSTM model trained on NASA C-MAPSS FD004.

| Parameter | Value |
|---|---|
| Input features | 24 |
| Hidden size | 64 |
| Layers | 2 |
| Dropout | 0.2 |
| Window size | 50 |
| RUL cap | 125 cycles |

## Project Structure

```text
SENTINEL/
├── backend/
├── data/
│   ├── SKAB/
│   └── C-MAPSS/
├── frontend/
├── models/
├── results/
├── runs/
├── src/
│   ├── api_server.py
│   ├── data_stream.py
│   ├── fault_memory.py
│   ├── hitl.py
│   ├── isolation_forest.py
│   ├── preprocess.py
│   ├── sentinel_decision_pipeline.py
│   └── temp_CNN.py
├── test/
├── requirements.txt
├── main.py
└── howtorun.txt
```

## Installation

**Prerequisites:** Python 3.11, Node.js, and npm.

Clone the repository:

```bash
git clone https://github.com/SoudaHimavamsi/SENTINEL.git
cd SENTINEL
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\\Scripts\\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install backend dependencies:

```bash
pip install -r requirements.txt
```

Install frontend dependencies:

```bash
cd frontend
npm install
```

## Configuration

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

The Groq API key is optional. Without it, detector inference remains available, but Groq-based tie-breaking and the associated decision pipeline are unavailable.

Configure the frontend backend URL when required:

```env
VITE_SENTINEL_API_URL=http://127.0.0.1:8000
VITE_SENTINEL_WS_URL=ws://127.0.0.1:8000/ws/telemetry
```

## Running the Application

Start the backend from the project root:

```bash
python -m uvicorn src.api_server:app --reload --host 0.0.0.0 --port 8000
```

Start the frontend in a separate terminal:

```bash
cd frontend
npm run dev
```

Access the application:

- Frontend: `http://localhost:3000`
- Backend: `http://127.0.0.1:8000`
- API Documentation: `http://127.0.0.1:8000/docs`

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/status` | Backend status |
| GET | `/api/experiments` | Available SKAB experiments |
| POST | `/api/stream/start` | Start telemetry replay |
| POST | `/api/stream/pause` | Pause telemetry |
| POST | `/api/stream/resume` | Resume telemetry |
| POST | `/api/stream/stop` | Stop telemetry |
| GET | `/api/reviews` | Retrieve review cases |
| POST | `/api/reviews/{case_id}/resolve` | Submit review decision |
| GET | `/api/rul/status` | RUL model status |
| GET | `/api/rul/history` | RUL prediction history |
| POST | `/api/rul/replay` | Run RUL replay |
| GET | `/api/evaluation` | Retrieve saved evaluation outputs |
| WebSocket | `/ws/telemetry` | Stream telemetry updates |

## Notes

- The SKAB and C-MAPSS workflows are independent.
- The backend loads existing trained model checkpoints. It does not train models at startup.
- The Groq integration requires a valid API key.
- The evaluation endpoint reads saved result files. It does not recompute benchmark metrics.
- Results on research datasets do not establish reliability in real industrial environments.

## Author

**Souda Himavamsi**  
B.Tech, Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning

[GitHub Profile](https://github.com/SoudaHimavamsi) | [Project Repository](https://github.com/SoudaHimavamsi/SENTINEL)
