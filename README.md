# Helicopter flight path prediction with LSTM and CNN-GRU models

Predicting where an emergency medical helicopter (HEMS) will be **60 seconds ahead** from its ADS-B flight data, so that drones (UAVs) sharing the low-level airspace can be kept clear of it.

Group project in the course **Machine Learning Applications (MLA)** at TU Darmstadt, winter semester 2024/25 (MLA data challenge, group 29).

**Team:** Ameya Tulpule · Bibek Parajuli · Ehsan Koushan · Nirav Reshamwala

## Results at a glance

| Best model | Altitude RMSE | Altitude median error | Position RMSE | Position median error |
|---|---|---|---|---|
| **CNN-GRU** (pre-scaled coordinates) | **76.4 m** | **20.5 m** | **1,215 m** | **363 m** |
| LSTM (pre-scaled coordinates) | 84.4 m | 26.9 m | 7,785 m | 5,961 m |

- For the CNN-GRU, 95 % of altitude errors are below 122 m (400 ft) and 95 % of position errors below 3 km.
- Data cleaning cut the altitude RMSE from 879 m to 78 m and the position RMSE from about 1,360 km to 3 km, compared with the same model trained on raw data.
- Scaling latitude and longitude up before normalising them cut the CNN-GRU's position RMSE by 59 % and its median position error by 53 %.

![Altitude and position error of the LSTM, GRU and CNN-GRU models](docs/images/model-comparison.png)
*Error distributions of the three model types on the held-out test subset: the CNN-GRU (green) has the narrowest altitude error and by far the smallest position error.*

## The problem

The number of drones in low-level airspace is growing, and HEMS helicopters fly in exactly that airspace, often to unplanned landing sites. If a helicopter's position a minute ahead can be predicted, a temporary geofence can be placed around it so that nearby drones keep their distance.

**Task:** given the flight data of a helicopter up to now, predict its **latitude, longitude and altitude 60 seconds after the last data point**.

**Data:** ADS-B records of HEMS helicopters in Germany from 2017 to 2021, provided for the course: about **28.5 million rows and 25 columns** (position, altitude, geometric altitude, vertical rate, ground speed, track, identifiers), plus metadata on HEMS stations, helipads and helicopter types. The data is not included in this repository.

## Approach

The project follows the CRISP-DM process: data understanding, preparation, feature engineering, modelling, evaluation.

### 1. Data cleaning
Raw ADS-B data contains sensor drop-outs, impossible values and reused flight IDs. The cleaning pipeline:

1. **Dropped 16 columns** that carry no useful information for the task: memory use fell from 17.4 GB to 3.7 GB.
2. **Made flight IDs unique:** the same ID was reused on different days, so the date was added to the ID (51,991 → 115,825 flights).
3. **Removed flights shorter than 5 minutes**, which are likely aborted flights.
4. **Unreal-value filter** based on HEMS performance: altitude 0–20,000 ft, vertical rate ±1,500 ft/min, ground speed 0–155 kt, position inside Germany (47–56° N, 5–16° E).
5. **Removed flights with more than 10 % missing values** in any key feature.
6. **Successive Missing Points Deletion (SMPD):** removed flights with gaps longer than 20 consecutive seconds, a threshold chosen as a trade-off between data quality and quantity.
7. **Moving-average imputation** of the remaining short gaps, with a window size chosen per feature.
8. **Hampel filter** for the remaining outliers in altitude, ground speed and vertical rate.

**29,270 clean flights** remained for training.

### 2. Feature engineering
- **Distance to the nearest HEMS station or helipad**, from the metadata: helicopters take off from stations and land at helipads or hospitals.
- **Cumulative flight distance**, recalculated because the original column was 27 % empty.

### 3. Models
Both models read **60-second sequences** of normalised features (MinMax scaling) and predict the position 60 s after the last point.

- **LSTM:** three stacked LSTM layers (75, 50 and 50 units) with 10 % dropout and two dense layers; MSE loss, SGD optimiser with Nesterov momentum (learning rate 0.005, halved when the validation loss plateaus).
- **CNN-GRU hybrid:** a 1-D convolution (64 filters, kernel size 5) with max pooling extracts local patterns across the features, and a GRU layer (64 units) models how they change over time, followed by a dense output layer. Trained with early stopping and the best checkpoint kept.

Both were tuned on a subset of the flights (80 % training / 20 % test) over several iterations of feature sets and hyperparameters. The best model, the CNN-GRU with altitude, latitude and longitude as features, was then trained on the whole data set.

**The key improvement:** latitude and longitude change by tiny amounts over a flight, and MinMax scaling compresses them even further, so the models saw few distinct values. Scaling the coordinates up by a factor before normalising gave the models a wider range to learn from:

![Position error of the CNN-GRU before and after pre-scaling the coordinates](docs/images/position-error-prescaling.png)

<img src="docs/images/error-cdf.png" alt="Cumulative distribution of altitude and position errors" align="right" width="300">

### 4. Evaluation
Models were compared by RMSE and median error of altitude and position, by error distributions and by cumulative distribution (CDF) plots. The cumulative plots on the right show how often the error stays below a given value: 95 % of predictions are within 122 m in altitude and 3 km in position.

### Outlook
- **Use in airspace management:** place a dynamic geofence around each predicted helicopter position, for example with a radius of 3 km for at least 60 s, scaled with the helicopter's speed, and pass it to drone geofencing systems.
- **Further work:** add weather data (wind, temperature, pressure) and helicopter data such as engine power or rotor speed; split each flight into take-off, cruise and landing phases; try Kalman filters against sensor noise; and move from a static model to a real-time adaptive prediction system.

<br clear="right">

## Repository contents

| File | Contents |
|---|---|
| [`notebooks/01_data_exploration_and_cleaning.ipynb`](notebooks/01_data_exploration_and_cleaning.ipynb) | Data exploration, hypotheses, cleaning of the training and test data |
| [`notebooks/02_feature_engineering_and_models.ipynb`](notebooks/02_feature_engineering_and_models.ipynb) | Feature engineering, LSTM and CNN-GRU iterations, final model, results and outlook |
| [`results/test_predictions_CNN-GRU.csv`](results/test_predictions_CNN-GRU.csv) | Final model's predictions for the 5,324 flights of the challenge test set: position and altitude 60 s after the last data point |
| [`docs/presentation.pdf`](docs/presentation.pdf) | Final presentation (64 slides) |

The notebooks are shown with their outputs and plots, so they can be read on GitHub without running them.

## Running the notebooks

The notebooks were run on the course's JupyterHub, where the data was stored under `/home/jovyan/data/`. To run them elsewhere you need the course data set and have to change the file paths at the top of each notebook.

```bash
pip install -r requirements.txt
jupyter lab
```

**Tools:** Python, pandas, Dask, NumPy, SciPy, scikit-learn, TensorFlow/Keras, Matplotlib, seaborn, geopy, hampel.
