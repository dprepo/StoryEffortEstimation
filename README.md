# Story Point Estimation with G-Eval Framework

## Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Add your DeepSeek API key in `geval_framework.py`
3. Run: `python main_pipeline.py`

## Pipeline Components
- **Data Loader**: Handles story point dataset loading/preprocessing
- **Baseline Estimator**: TF-IDF + Linear Regression model
- **G-Eval Framework**: LLM-based evaluation using DeepSeek model
- **Main Pipeline**: Orchestrates training, prediction, and evaluation

## Metrics
- **Baseline**: MAE, MSE, RMSE, MAPE
- **G-Eval**: 1-5 scoring based on estimation accuracy and reasonableness

<img width="497" height="292" alt="output" src="https://github.com/user-attachments/assets/003d9b75-e2d6-4a98-a182-d070a5b5df7e" />
