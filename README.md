# Water Filtration: Predictive Water Quality Model (Proof of Concept)

A small ML pipeline for the kind of problem a water filtration project usually involves: predicting whether filtered water meets a safety threshold from sensor readings.

The job post doesn't say what data or target this project actually needs, so this is built around the most common shape of the problem, tabular sensor readings and a safety classification, rather than one specific dataset. Swap in real logs and the target that matters for the actual project, and the pipeline carries over directly.

## What's in here

- `water_quality_poc.py`: the full thing, self-contained
  - Generates synthetic sensor readings (pH, turbidity, TDS, chlorine, flow rate), with a safety label derived from realistic drinking-water thresholds plus noise, so the boundary isn't trivially clean
  - Trains a random forest classifier and reports accuracy, ROC AUC, and a full classification report
  - Plots feature importance and a confusion matrix
- `feature_importance.png`: which sensor readings the model leans on most
- `confusion_matrix.png`: where the model's predictions land against the true labels

## Run it

```bash
pip install numpy pandas scikit-learn matplotlib
python water_quality_poc.py
```

## What it shows

On the synthetic data, the model reaches 0.78 accuracy and 0.89 ROC AUC on held-out samples. Turbidity and pH come out as the strongest predictors, which lines up with how the labels were constructed, and flow rate barely matters, which is also expected since it wasn't part of the underlying rule. That's a useful sanity check: it means the model is picking up the real signal rather than something spurious.

This is scaled down on purpose: synthetic data, a shallow model, a few thousand samples, meant to demonstrate the pipeline and evaluation approach rather than solve a specific dataset. Once there's real sensor data and a defined target (a safety threshold, a maintenance signal, filter lifespan), the same structure scales up: more features, a properly tuned model, and time-series handling if the readings are sequential rather than independent samples.
