# 🏏 Cricket Match Win Predictor

End-to-End Deep Learning project that predicts batting team win probability ball-by-ball using LSTM.

## Project Structure
```
cricket-win-predictor/
├── data/
│   ├── raw/              ← Download CSVs from cricsheet.org here
│   └── processed/        ← Auto-generated after running notebooks
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_evaluation.ipynb
│   ├── 05_prediction.ipynb
│   └── 06_visualization.ipynb
├── data_pipeline.py
├── feature_engineering.py
├── model.py
├── train.py
├── evaluate.py
├── streamlit_app.py
├── models/               ← Auto-generated after training
└── README.md
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

pip install pandas numpy scikit-learn tensorflow streamlit matplotlib seaborn jupyter ipykernel
python -m ipykernel install --user --name=cricket-env --display-name "Cricket Project"
```

## Run Order

1. Download data from https://cricsheet.org/ → paste CSVs in `data/raw/`
2. Run the full preprocessing and training pipeline:
   - `python run_all.py`
3. Launch dashboard:
   - `streamlit run streamlit_app.py`

If you prefer manual control, run the commands in sequence:

```powershell
python data_pipeline.py
python feature_engineering.py
python train.py
streamlit run streamlit_app.py
```
