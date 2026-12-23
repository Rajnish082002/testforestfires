
# Algerian Forest Fires – FWI Prediction

An end-to-end data science and machine learning project that uses the **Algerian Forest Fires Dataset** to predict the **Fire Weather Index (FWI)** from weather conditions, fire-weather measurements, fire-class information, and region.

The project covers data cleaning, exploratory data analysis (EDA), feature engineering, regression model training and evaluation, model serialization, and a Flask web application for making predictions.

---

## Project Overview

The goal is to estimate the numerical **FWI** value using the other selected input features. This is a **regression problem**, not a fire/no-fire classification model.

The notebooks perform the following workflow:

1. Load and clean the original Algerian forest fires dataset.
2. Identify the two regions represented in the dataset and create a numeric `Region` feature.
3. Explore feature distributions, fire classes, correlations, and monthly fire patterns.
4. Prepare the model features and target variable.
5. Remove highly correlated input features and standardize the remaining features.
6. Train and compare multiple regression algorithms.
7. Save the selected Ridge Regression model and its `StandardScaler`.
8. Load the saved artifacts in a Flask application and display an FWI prediction from user inputs.

---

## Dataset

This project uses the **Algerian Forest Fires Dataset**, which contains observations from two Algerian regions:

- Bejaia Region
- Sidi-Bel Abbes Region

Two CSV files are included:

| File | Description |
|---|---|
| `Algerian_forest_fires_dataset_UPDATE.csv` | Original dataset used by the EDA notebook. The notebook reads it with `header=1`. |
| `Algerian_forest_fires_cleaned_dataset.csv` | Cleaned dataset exported by the EDA notebook. It contains **243 rows and 15 columns**. |

### Main dataset features

| Feature | Description |
|---|---|
| `day` | Day of the observation |
| `month` | Month of the observation |
| `year` | Year of the observation |
| `Temperature` | Temperature measurement |
| `RH` | Relative humidity |
| `Ws` | Wind speed |
| `Rain` | Rainfall measurement |
| `FFMC` | Fine Fuel Moisture Code |
| `DMC` | Duff Moisture Code |
| `DC` | Drought Code |
| `ISI` | Initial Spread Index |
| `BUI` | Build Up Index |
| `FWI` | Fire Weather Index; the prediction target |
| `Classes` | Fire class (`fire` or `not fire`) |
| `Region` | Numeric region identifier (`0` or `1`) |

The notebook assigns `Region = 0` to the Bejaia observations and `Region = 1` to the Sidi-Bel Abbes observations.

---

## Project Structure

Organize the repository as shown below before running the web application. The `models/` and `templates/` folders are required by the paths used in `application.py`.

```text
Algerian-Forest-Fire-FWI-Prediction/
│
├── Algerian_forest_fires_dataset_UPDATE.csv
├── Algerian_forest_fires_cleaned_dataset.csv
│
├── 1-EDAandFE.ipynb
├── 2-modeltraining.ipynb
│
├── application.py
├── README.md
│
├── models/
│   ├── ridge.pkl
│   └── scaler.pkl
│
└── templates/
    ├── index.html
    └── home.html
```

**Important:** The uploaded `application.py` loads `models/ridge.pkl` and `models/scaler.pkl`, while the model-training notebook saves `ridge.pkl` and `scaler.pkl` in its current working directory. After training, create the `models/` folder and place both generated files inside it. Flask also expects the HTML files inside a folder named `templates/`.

---

## Exploratory Data Analysis and Feature Engineering

The EDA and feature-engineering workflow is implemented in `1-EDAandFE.ipynb`.

### Data cleaning

- Reads the original CSV using `pd.read_csv(..., header=1)`.
- Adds the `Region` feature to distinguish the two regional sections.
- Removes rows containing missing values.
- Removes the repeated column-header row present between the two regional sections.
- Removes leading and trailing whitespace from column names.
- Converts the relevant date and weather columns to numeric data types.
- Saves the cleaned dataset as `Algerian_forest_fires_cleaned_dataset.csv`.

### EDA performed

- Inspected dataset structure, data types, summary statistics, and missing values.
- Plotted feature distributions using histograms.
- Examined the `fire` and `not fire` class distribution.
- Generated correlation analysis and a correlation heatmap.
- Examined the distribution of the `FWI` target using a box plot.
- Included monthly fire-count visualizations in the notebook.

### Feature engineering

- Removed `day`, `month`, and `year` from the model inputs.
- Converted `Classes` into a numeric feature:
  - `0` = `not fire`
  - `1` = `fire`
- Created the numeric `Region` feature:
  - `0` = Bejaia
  - `1` = Sidi-Bel Abbes

---

## Model Training

Model training and evaluation are implemented in `2-modeltraining.ipynb`.

### Training workflow

1. Load the cleaned CSV file.
2. Drop `day`, `month`, and `year`.
3. Encode `Classes` as `0` for `not fire` and `1` for `fire`.
4. Set `FWI` as the target variable (`y`) and the remaining columns as input features (`X`).
5. Split the data into training and test sets using `test_size=0.25` and `random_state=42`.
6. Calculate feature correlations using the training data.
7. Remove features with an absolute correlation greater than `0.85`. In the recorded notebook run, `DC` and `BUI` were removed.
8. Standardize the remaining features with `StandardScaler`.
9. Train and compare regression models using MAE and R-squared.
10. Save the Ridge Regression model and the fitted scaler as pickle files.

### Models evaluated

The notebook evaluates the following regression methods:

- Linear Regression
- Lasso Regression
- Lasso Cross-Validation (`LassoCV`)
- Ridge Regression
- Ridge Cross-Validation (`RidgeCV`)
- Elastic Net
- Elastic Net Cross-Validation (`ElasticNetCV`)

### Recorded model results

The following metrics are from the outputs saved in the notebook for its 25% test split:

| Model | Mean Absolute Error (MAE) | R-squared (R²) |
|---|---:|---:|
| Linear Regression | 0.5468 | 0.9848 |
| Lasso | 1.1332 | 0.9492 |
| Ridge | 0.5642 | 0.9843 |
| RidgeCV | 0.5642 | 0.9843 |
| ElasticNet | 1.8822 | 0.8753 |
| ElasticNetCV | 0.6576 | 0.9814 |

The Flask application uses the **Ridge Regression** model saved by the notebook. Its recorded test metrics are approximately **0.5642 MAE** and **0.9843 R²**.

> **Metric note:** The `LassoCV` notebook cell fits `lassocv` but then calls `linreg.predict(...)` when calculating its displayed metrics. Therefore, the metrics printed in that cell are not a valid evaluation of the fitted LassoCV model and are intentionally not listed in the results table.

---

## Input Features Used by the Web Application

After removing the highly correlated `DC` and `BUI` features, the model uses the following **nine inputs**, in this exact order:

1. `Temperature`
2. `RH`
3. `Ws`
4. `Rain`
5. `FFMC`
6. `DMC`
7. `ISI`
8. `Classes`
9. `Region`

The `application.py` file reads these values from the submitted HTML form, transforms them with the saved scaler, and passes the scaled values to the saved Ridge model.

For the categorical-style numeric inputs, use the encoding from the notebooks:

| Input | Value | Meaning |
|---|---:|---|
| `Classes` | `0` | not fire |
| `Classes` | `1` | fire |
| `Region` | `0` | Bejaia |
| `Region` | `1` | Sidi-Bel Abbes |

Make sure the input order and encodings match the training notebook. The web app currently expects numeric values for all nine inputs.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd Algerian-Forest-Fire-FWI-Prediction
```

Replace `<your-github-repository-url>` with the URL of your GitHub repository.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn flask jupyter
```

### 4. Run the notebooks

Start Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebooks in this order:

1. `1-EDAandFE.ipynb` — cleans the original dataset and creates `Algerian_forest_fires_cleaned_dataset.csv`.
2. `2-modeltraining.ipynb` — trains the regression models and saves `ridge.pkl` and `scaler.pkl`.

Run the model-training notebook after the cleaned CSV has been generated.

### 5. Prepare the model and template folders

Create the required folders in the project root:

```bash
mkdir -p models templates
```

Move or copy the generated model files into `models/`:

```text
ridge.pkl  -> models/ridge.pkl
scaler.pkl -> models/scaler.pkl
```

Move or copy the supplied HTML files into `templates/`:

```text
index.html -> templates/index.html
home.html  -> templates/home.html
```

The final paths must be:

```text
models/ridge.pkl
models/scaler.pkl
templates/index.html
templates/home.html
```

### 6. Start the Flask application

From the project root, run:

```bash
python application.py
```

Open the application in your browser:

- Home page: `http://127.0.0.1:5000/`
- Prediction form: `http://127.0.0.1:5000/predictdata`

Submit the nine numeric input values to view the predicted FWI value.

---

## How the Web Application Works

The web application is built with **Flask**.

- `application.py` loads the saved Ridge Regression model and `StandardScaler`.
- The `/` route renders `templates/index.html`.
- The `/predictdata` route displays the prediction form and handles form submission.
- On submission, Flask reads the nine inputs, applies the saved scaler, and calls the Ridge model's `predict()` method.
- The prediction is passed to `home.html` and displayed as the FWI result.

The current `index.html` only displays a welcome heading. The actual input form is in `home.html` and is served at `/predictdata`.

---

## Technologies Used

- **Python** — core programming language
- **Pandas and NumPy** — data loading, cleaning, and numerical operations
- **Matplotlib and Seaborn** — exploratory data analysis and visualization
- **Scikit-learn** — preprocessing, regression models, train/test split, and evaluation metrics
- **Flask** — web application and prediction endpoint
- **Jupyter Notebook** — data analysis and model development
- **HTML** — prediction form and result page
- **Pickle** — saving and loading the trained model and scaler

---

## Notes and Limitations

- The cleaned dataset contains 243 observations, so the model is trained on a relatively small dataset.
- The reported metrics come from one train/test split (`random_state=42`); they should not be treated as a guarantee of performance on new locations or future conditions.
- The model predicts a numerical FWI value. It does not independently classify whether a forest fire will occur.
- The model and scaler files must be generated by running the training notebook and placed in the `models/` directory before starting Flask.
- The current form accepts numeric values for `Classes` and `Region`; use the encodings documented above.
- The current home route displays a welcome page. Visit `/predictdata` to access the form.

---

## License

No license file was included with the supplied project files. Add a `LICENSE` file to the repository if you intend to define permissions for reuse and distribution.

---

## Acknowledgements

- Algerian Forest Fires Dataset
- The Python data science and machine learning ecosystem, including Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, and Flask
