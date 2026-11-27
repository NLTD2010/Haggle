# Hackclub Haggle
## How to run

### Install dependencies

```bash
pip install -r requirements.txt
```

### Generate predictions

Place `test.csv` and `models.pkl` in the project directory.

```bash
python predict.py
```

The predictions will be saved to `submission.csv`.

All models are pretrained. No training is required.