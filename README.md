# Sales forecasting

Forecasts the next 30 days of sales for a UK online gift shop, from about a year of real orders. Started as Task 1 of the Future Interns machine learning track in 2026.

![Forecast](reports/forecast.png)

## Results

Each model was placed at five past dates and asked for the following 30 days. This is the average across all five.

| Model | Average daily error | Share of sales |
|---|---|---|
| **Weekday average, last 4 weeks** | £11,230 | 33.2% |
| Ridge regression | £11,589 | 34.2% |
| XGBoost | £11,603 | 34.6% |
| Same day last week | £11,930 | 35.6% |

The simple weekday average came out slightly ahead of XGBoost, so that is what the forecast uses. The gap is small, and XGBoost did win one of the five periods. With one year of history, no model can learn a yearly pattern such as the run-up to Christmas.

## What I fixed from the first version

- **Data leak:** the 7-day and 30-day averages included the day being predicted, so the model could partly see the answer. That inflated R² from 0.29 to 0.49 on the original setup. A test now guards against it.
- **Cancelled orders:** a £168,000 order cancelled the same day was counted as a sale. Orders cancelled in full are now matched and removed.
- **Fair testing:** it was scored one day ahead but used to forecast 30. It is now tested on the full 30 days.
- **Runs anywhere:** file paths pointed at my own laptop.

## Run it

```bash
pip install -r requirements.txt
python forecast.py
```

The daily totals are included. To rebuild them, download [Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) and run `python prepare_data.py Online_Retail.xlsx`. Run the tests with `pip install pytest && pytest`.

## Data

Online Retail, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Postage, fees and manual corrections are left out, and so is the last day, which is incomplete.
