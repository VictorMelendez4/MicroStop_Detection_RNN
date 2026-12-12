# MicroStop Detection RNN (SCADA)

Deep Learning pipeline based on **LSTM + Attention** for detecting, predicting, and analyzing the causes of industrial micro-stops in SCADA time-series data.

## Project Structure

```text
├── data/
│   └── generacion_dataset_microparada.py   # Synthetic SCADA dataset generator
├── notebooks/
│   └── main_project.ipynb                  # End-to-end experiment & evaluation notebook
├── results/                                # Performance, SCADA, interpretability & ROI plots
└── src/
    ├── attention_layer.py                  # Custom Attention mechanism
    ├── data_preprocessing.py               # Time-series windowing & normalization
    ├── lstm_cell.py                        # Custom LSTM cell implementation
    ├── model_cause.py                      # Root-cause classification model
    ├── model_detection.py                  # Micro-stop detection model
    ├── model_prediction.py                 # Predictive forecasting model
    └── train_evaluate.py                   # Training and evaluation pipeline
```

## Key Capabilities

- **Detection & Prediction:** Identifies active micro-stops and forecasts upcoming stops from SCADA signals.
- **Root-Cause Analysis:** Classifies underlying causes using attention-weighted temporal features.
- **Interpretability & Business Impact:** Generates SCADA interpretability charts and ROI / economic impact dashboards in `results/`.

## Getting Started

1. Clone the repository:
   ```bash
   git clone https://github.com/VictorMelendez4/MicroStop_Detection_RNN.git
   cd MicroStop_Detection_RNN
   ```
2. Run the training and evaluation pipeline or open `notebooks/main_project.ipynb`:
   ```bash
   python src/train_evaluate.py
   ```