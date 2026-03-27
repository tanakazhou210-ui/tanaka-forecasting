import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from stock_forecast_agent import fetch_stock_data, train_forecast_model, predict_next_days

st.set_page_config(page_title='AI Stock Forecast Agent', layout='wide')

st.title('AI Stock Forecasting Agent')
st.markdown('Enter a stock ticker symbol and run forecasting with a RandomForest model.')

ticker = st.sidebar.text_input('Ticker (e.g. AAPL, MSFT, GOOG)', value='AAPL')
period = st.sidebar.selectbox('History period', ['1y', '2y', '3y', '5y'], index=1)
n_days = st.sidebar.slider('Days to forecast', min_value=1, max_value=30, value=7)

if st.sidebar.button('Run Forecast'):
    if not ticker:
        st.sidebar.error('Please type a ticker.')
    else:
        with st.spinner('Fetching data and training model...'):
            try:
                df = fetch_stock_data(ticker, period=period)
                model, metrics, X_test, y_test, y_pred = train_forecast_model(df)
                forecast_df = predict_next_days(model, df, n_days=n_days)

                st.subheader(f'Historical data for {ticker.upper()}')
                st.dataframe(df.tail(10))

                st.subheader('Forecast metrics')
                st.write(metrics)

                st.subheader('Prediction vs Actual (test set)')
                comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
                st.line_chart(comparison)

                st.subheader(f'{n_days}-day Forecast')
                st.dataframe(forecast_df)

                st.subheader('Close Price Chart')
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(df.index, df['Close'], label='Close')
                ax.plot(forecast_df.index, forecast_df['Forecast_Close'], '--', label='Forecast')
                ax.legend()
                ax.set_xlabel('Date')
                ax.set_ylabel('Price')
                st.pyplot(fig)

                st.success('Forecast complete.')

            except Exception as e:
                st.error(f'Failed: {e}')

st.markdown('---')
st.markdown('## Usage')
st.markdown('1. Install dependencies: `pip install -r requirements.txt`\n2. Run app: `streamlit run streamlit_app.py`\n3. Enter ticker, select period, and run.')
