# ML Project on Toy Dataset

A small machine learning project that predicts whether a student is likely to get placed using **CGPA** and **IQ** as input features.

The project is implemented in a Jupyter Notebook and uses **logistic regression** for binary classification:

- `1` — placed
- `0` — not placed

## Dataset

The toy dataset is stored in [`placement.csv`](placement.csv). It contains 100 records with the following columns:

| Column | Description |
|---|---|
| `cgpa` | Student's CGPA |
| `iq` | Student's IQ score |
| `placement` | Placement outcome (`1` or `0`) |

The notebook removes the CSV's extra index column before training.

## Project Workflow

1. Load and inspect the dataset
2. Perform basic data exploration and visualization
3. Select CGPA and IQ as features
4. Split the data into training and testing sets
5. Scale the feature values
6. Train a logistic regression model
7. Evaluate the model with accuracy score
8. Serialize the trained model with `pickle`

## Files

- [`toy_project.ipynb`](toy_project.ipynb) — notebook with the complete workflow
- [`placement.csv`](placement.csv) — toy dataset
- [`model.pkl`](model.pkl) — saved trained model

## Running the Notebook

Open [`toy_project.ipynb`](toy_project.ipynb) in Jupyter Notebook, JupyterLab, or Google Colab.

Make sure the following Python packages are installed:

```bash
pip install pandas numpy matplotlib scikit-learn
```

In the notebook, update the dataset path if necessary:

```python
df = pd.read_csv("placement.csv")
```

## Example Prediction

```python
import pickle

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

prediction = model.predict([[7.0, 120.0]])  # [CGPA, IQ]
print("Placed" if prediction[0] == 1 else "Not placed")
