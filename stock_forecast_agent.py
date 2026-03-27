import datetime
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

import yfinance as yf


def fetch_stock_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Fetch historical stock price data with yfinance."""
    ticker_obj = yf.Ticker(ticker)
    df = ticker_obj.history(period=period, interval=interval)
    if df.empty:
        raise ValueError(f"No data fetched for ticker {ticker}.")
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df = df.dropna()
    return df


def create_lag_features(df: pd.DataFrame, n_lags: int = 5) -> pd.DataFrame:
    """Add lag features for machine learning forecasting."""
    dataset = df.copy()
    for i in range(1, n_lags + 1):
        dataset[f'Close_lag_{i}'] = dataset['Close'].shift(i)
    dataset['Close_future'] = dataset['Close'].shift(-1)
    dataset = dataset.dropna()
    return dataset


def train_forecast_model(df: pd.DataFrame, n_lags: int = 5, test_size: float = 0.2, random_state: int = 42):
    """Train a simple model (RandomForest) on lag features."""
    dataset = create_lag_features(df, n_lags)
    feature_cols = [f'Close_lag_{i}' for i in range(1, n_lags + 1)] + ['Volume']
    X = dataset[feature_cols]
    y = dataset['Close_future']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    model = Pipeline(
        steps=[
            ('scaler', StandardScaler()),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
        'r2': float(model.score(X_test, y_test)),
    }

    return model, metrics, X_test, y_test, y_pred


def predict_next_days(model, df: pd.DataFrame, n_days: int = 7, n_lags: int = 5):
    """Predict next n_days closing prices using iterative forecasting."""
    last = df.tail(n_lags).copy()
    predictions = []

    for i in range(n_days):
        features = []
        for lag in range(1, n_lags + 1):
            features.append(last['Close'].iloc[-lag])
        features.append(last['Volume'].iloc[-1])

        X_next = np.array(features).reshape(1, -1)
        next_close = model.predict(X_next)[0]
        next_date = last.index[-1] + datetime.timedelta(days=1)

        predictions.append({'Date': next_date, 'Forecast_Close': float(next_close)})

        new_row = {
            'Open': next_close,
            'High': next_close,
            'Low': next_close,
            'Close': next_close,
            'Volume': last['Volume'].iloc[-1]  # reuse last volume (approximation)
        }
        last.loc[next_date] = new_row

    return pd.DataFrame(predictions).set_index('Date')


def get_forecast(ticker: str, period: str = '2y', n_days: int = 7):
    df = fetch_stock_data(ticker, period=period)
    model, metrics, X_test, y_test, y_pred = train_forecast_model(df)
    forecast = predict_next_days(model, df, n_days=n_days)
    return {
        'history': df,
        'metrics': metrics,
        'forecast': forecast,
        'y_test': y_test,
        'y_pred': y_pred,
    }


if __name__ == '__main__':
    print('Run via Streamlit: streamlit run streamlit_app.py')
