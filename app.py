import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import time
try:
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

import warnings
import json

warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(page_title="Stock Analysis Tool",
                   page_icon="📈",
                   layout="wide")

# Initialize session state for portfolio
if 'portfolio' not in st.session_state:
    st.session_state.portfolio = []
if 'portfolio_data' not in st.session_state:
    st.session_state.portfolio_data = {}


def validate_stock_symbol(symbol):
    """Validate if a stock symbol exists and has data"""
    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info
        # Check if we got valid data
        if not info or info.get('regularMarketPrice') is None:
            return False, "Invalid stock symbol or no data available"
        return True, None
    except Exception as e:
        return False, f"Error validating symbol: {str(e)}"


def fetch_stock_data(symbol, period="1y"):
    """Fetch comprehensive stock data from Yahoo Finance"""
    try:
        ticker = yf.Ticker(symbol)

        # Get stock info
        info = ticker.info

        # Get historical data
        hist = ticker.history(period=period)

        # Get additional data
        dividends = ticker.dividends
        splits = ticker.splits

        return {
            'info': info,
            'history': hist,
            'dividends': dividends,
            'splits': splits,
            'ticker': ticker
        }
    except Exception as e:
        st.error(f"Error fetching data for {symbol}: {str(e)}")
        return None


def format_number(value):
    """Format numbers for display"""
    if pd.isna(value) or value is None:
        return "N/A"

    if isinstance(value, (int, float)):
        if abs(value) >= 1e12:
            return f"${value/1e12:.2f}T"
        elif abs(value) >= 1e9:
            return f"${value/1e9:.2f}B"
        elif abs(value) >= 1e6:
            return f"${value/1e6:.2f}M"
        elif abs(value) >= 1e3:
            return f"${value/1e3:.2f}K"
        else:
            return f"${value:.2f}"
    return str(value)


def format_percentage(value):
    """Format percentage values"""
    if pd.isna(value) or value is None:
        return "N/A"
    return f"{value:.2f}%"


def create_financial_summary_table(info):
    """Create a comprehensive financial summary table"""

    # Basic Information
    basic_info = {
        "Company Name": info.get('longName', 'N/A'),
        "Symbol": info.get('symbol', 'N/A'),
        "Sector": info.get('sector', 'N/A'),
        "Industry": info.get('industry', 'N/A'),
        "Country": info.get('country', 'N/A'),
    }

    # Price Information
    price_info = {
        "Current Price":
        format_number(info.get('regularMarketPrice', 0)),
        "Previous Close":
        format_number(info.get('previousClose', 0)),
        "Open":
        format_number(info.get('open', 0)),
        "Day Range":
        f"{format_number(info.get('dayLow', 0))} - {format_number(info.get('dayHigh', 0))}",
        "52 Week Range":
        f"{format_number(info.get('fiftyTwoWeekLow', 0))} - {format_number(info.get('fiftyTwoWeekHigh', 0))}",
    }

    # Market Data
    market_data = {
        "Market Cap":
        format_number(info.get('marketCap', 0)),
        "Volume":
        f"{info.get('volume', 0):,}" if info.get('volume') else "N/A",
        "Average Volume":
        f"{info.get('averageVolume', 0):,}"
        if info.get('averageVolume') else "N/A",
        "Shares Outstanding":
        f"{info.get('sharesOutstanding', 0):,}"
        if info.get('sharesOutstanding') else "N/A",
        "Float":
        f"{info.get('floatShares', 0):,}"
        if info.get('floatShares') else "N/A",
    }

    # Financial Ratios
    financial_ratios = {
        "P/E Ratio":
        f"{info.get('trailingPE', 0):.2f}"
        if info.get('trailingPE') else "N/A",
        "Forward P/E":
        f"{info.get('forwardPE', 0):.2f}" if info.get('forwardPE') else "N/A",
        "PEG Ratio":
        f"{info.get('pegRatio', 0):.2f}" if info.get('pegRatio') else "N/A",
        "Price to Book":
        f"{info.get('priceToBook', 0):.2f}"
        if info.get('priceToBook') else "N/A",
        "Price to Sales":
        f"{info.get('priceToSalesTrailing12Months', 0):.2f}"
        if info.get('priceToSalesTrailing12Months') else "N/A",
    }

    # Dividend Information
    dividend_info = {
        "Dividend Rate":
        format_number(info.get('dividendRate', 0))
        if info.get('dividendRate') else "N/A",
        "Dividend Yield":
        format_percentage(info.get('dividendYield', 0) *
                          100) if info.get('dividendYield') else "N/A",
        "Ex-Dividend Date":
        info.get('exDividendDate', 'N/A'),
        "Payout Ratio":
        format_percentage(info.get('payoutRatio', 0) *
                          100) if info.get('payoutRatio') else "N/A",
    }

    # Profitability
    profitability = {
        "Profit Margin":
        format_percentage(info.get('profitMargins', 0) *
                          100) if info.get('profitMargins') else "N/A",
        "Operating Margin":
        format_percentage(info.get('operatingMargins', 0) *
                          100) if info.get('operatingMargins') else "N/A",
        "Return on Assets":
        format_percentage(info.get('returnOnAssets', 0) *
                          100) if info.get('returnOnAssets') else "N/A",
        "Return on Equity":
        format_percentage(info.get('returnOnEquity', 0) *
                          100) if info.get('returnOnEquity') else "N/A",
    }

    return {
        "Basic Information": basic_info,
        "Price Information": price_info,
        "Market Data": market_data,
        "Financial Ratios": financial_ratios,
        "Dividend Information": dividend_info,
        "Profitability": profitability
    }


def create_price_chart(hist_data, symbol):
    """Create an interactive price chart with volume"""

    # Create subplots
    fig = make_subplots(rows=2,
                        cols=1,
                        shared_xaxes=True,
                        vertical_spacing=0.03,
                        subplot_titles=(f'{symbol} Stock Price', 'Volume'),
                        row_width=[0.2, 0.7])

    # Add candlestick chart
    fig.add_trace(go.Candlestick(x=hist_data.index,
                                 open=hist_data['Open'],
                                 high=hist_data['High'],
                                 low=hist_data['Low'],
                                 close=hist_data['Close'],
                                 name="Price"),
                  row=1,
                  col=1)

    # Add volume chart
    fig.add_trace(go.Bar(x=hist_data.index,
                         y=hist_data['Volume'],
                         name="Volume",
                         marker_color='rgba(158,202,225,0.8)'),
                  row=2,
                  col=1)

    # Update layout
    fig.update_layout(title=f"{symbol} Stock Analysis",
                      yaxis_title="Price ($)",
                      yaxis2_title="Volume",
                      xaxis_rangeslider_visible=False,
                      height=600,
                      showlegend=False)

    # Update x-axis
    fig.update_xaxes(title_text="Date", row=2, col=1)

    return fig


def create_performance_chart(hist_data, symbol):
    """Create a performance comparison chart"""

    # Calculate performance metrics
    hist_data = hist_data.copy()
    hist_data['Daily_Return'] = hist_data['Close'].pct_change()
    hist_data['Cumulative_Return'] = (1 +
                                      hist_data['Daily_Return']).cumprod() - 1
    hist_data['Moving_Avg_20'] = hist_data['Close'].rolling(window=20).mean()
    hist_data['Moving_Avg_50'] = hist_data['Close'].rolling(window=50).mean()

    fig = go.Figure()

    # Add price line
    fig.add_trace(
        go.Scatter(x=hist_data.index,
                   y=hist_data['Close'],
                   mode='lines',
                   name='Close Price',
                   line=dict(color='blue', width=2)))

    # Add moving averages
    fig.add_trace(
        go.Scatter(x=hist_data.index,
                   y=hist_data['Moving_Avg_20'],
                   mode='lines',
                   name='20-Day MA',
                   line=dict(color='orange', width=1, dash='dash')))

    fig.add_trace(
        go.Scatter(x=hist_data.index,
                   y=hist_data['Moving_Avg_50'],
                   mode='lines',
                   name='50-Day MA',
                   line=dict(color='red', width=1, dash='dash')))

    fig.update_layout(title=f"{symbol} Price with Moving Averages",
                      xaxis_title="Date",
                      yaxis_title="Price ($)",
                      height=400,
                      hovermode='x unified')

    return fig


def prepare_ml_features(hist_data):
    """Prepare features for machine learning prediction"""
    df = hist_data.copy()

    # Technical indicators
    df['SMA_5'] = df['Close'].rolling(window=5).mean()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['EMA_12'] = df['Close'].ewm(span=12).mean()
    df['EMA_26'] = df['Close'].ewm(span=26).mean()

    # Price-based features
    df['Price_Change'] = df['Close'].pct_change()
    df['Price_Change_2d'] = df['Close'].pct_change(periods=2)
    df['Price_Change_5d'] = df['Close'].pct_change(periods=5)

    # Volume features
    df['Volume_SMA'] = df['Volume'].rolling(window=10).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']

    # High-Low features
    df['High_Low_Ratio'] = df['High'] / df['Low']
    df['Close_Open_Ratio'] = df['Close'] / df['Open']

    # RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # MACD
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()

    # Lag features (past prices)
    for lag in [1, 2, 3, 5, 10]:
        df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)

    # Target variable (next day close price)
    df['Target'] = df['Close'].shift(-1)

    return df


def train_prediction_models(data):
    """Train multiple ML models for stock price prediction"""

    if not ML_AVAILABLE:
        return None, "Machine learning libraries not available"

    # Select features
    feature_columns = [
        'Open', 'High', 'Low', 'Volume', 'SMA_5', 'SMA_10', 'SMA_20', 'EMA_12',
        'EMA_26', 'Price_Change', 'Price_Change_2d', 'Price_Change_5d',
        'Volume_Ratio', 'High_Low_Ratio', 'Close_Open_Ratio', 'RSI', 'MACD',
        'MACD_Signal', 'Close_Lag_1', 'Close_Lag_2', 'Close_Lag_3',
        'Close_Lag_5', 'Close_Lag_10'
    ]

    # Remove rows with NaN values
    df_clean = data.dropna()

    if len(df_clean) < 50:
        return None, "Insufficient data for machine learning prediction"

    X = df_clean[feature_columns]
    y = df_clean['Target']

    # Split data (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X,
                                                        y,
                                                        test_size=0.2,
                                                        random_state=42,
                                                        shuffle=False)

    # Scale features
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train models
    models = {}

    # Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    lr_pred = lr_model.predict(X_test_scaled)
    lr_score = r2_score(y_test, lr_pred)
    models['Linear Regression'] = {
        'model': lr_model,
        'scaler': scaler,
        'predictions': lr_pred,
        'actual': y_test,
        'r2_score': lr_score,
        'rmse': np.sqrt(mean_squared_error(y_test, lr_pred)),
        'mae': mean_absolute_error(y_test, lr_pred)
    }

    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=100,
                                     random_state=42,
                                     max_depth=10)
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_score = r2_score(y_test, rf_pred)
    models['Random Forest'] = {
        'model': rf_model,
        'scaler': scaler,
        'predictions': rf_pred,
        'actual': y_test,
        'r2_score': rf_score,
        'rmse': np.sqrt(mean_squared_error(y_test, rf_pred)),
        'mae': mean_absolute_error(y_test, rf_pred)
    }

    return models, feature_columns


def predict_future_prices(models, data, feature_columns, days_ahead=5):
    """Predict future stock prices using trained models"""

    predictions = {}

    for model_name, model_info in models.items():
        model = model_info['model']
        scaler = model_info['scaler']

        # Use the last available data point for prediction
        last_row = data.dropna().iloc[-1]

        future_predictions = []
        current_data = last_row.copy()

        for day in range(days_ahead):
            # Prepare features for prediction
            features = current_data[feature_columns].values.reshape(1, -1)
            features_scaled = scaler.transform(features)

            # Make prediction
            pred_price = model.predict(features_scaled)[0]
            future_predictions.append(pred_price)

            # Update current_data for next prediction (simplified approach)
            # In a more sophisticated model, we would update all features
            current_data['Close'] = pred_price

        predictions[model_name] = future_predictions

    return predictions


def create_prediction_chart(hist_data, models, predictions, symbol):
    """Create a chart showing historical prices and predictions"""

    fig = go.Figure()

    # Historical prices
    fig.add_trace(
        go.Scatter(x=hist_data.index,
                   y=hist_data['Close'],
                   mode='lines',
                   name='Historical Price',
                   line=dict(color='blue', width=2)))

    # Predictions from models
    if models and predictions:
        # Create future dates
        last_date = hist_data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1),
                                     periods=5,
                                     freq='D')

        colors = ['red', 'green', 'orange', 'purple']

        for i, (model_name, pred_prices) in enumerate(predictions.items()):
            fig.add_trace(
                go.Scatter(x=future_dates,
                           y=pred_prices,
                           mode='lines+markers',
                           name=f'{model_name} Prediction',
                           line=dict(color=colors[i % len(colors)],
                                     width=2,
                                     dash='dash'),
                           marker=dict(size=6)))

    fig.update_layout(title=f"{symbol} Stock Price Prediction",
                      xaxis_title="Date",
                      yaxis_title="Price ($)",
                      height=500,
                      hovermode='x unified',
                      legend=dict(x=0, y=1))

    return fig


def add_to_portfolio(symbol, shares, purchase_price, purchase_date):
    """Add a stock to the portfolio"""
    portfolio_item = {
        'symbol': symbol,
        'shares': shares,
        'purchase_price': purchase_price,
        'purchase_date': purchase_date,
        'id': len(st.session_state.portfolio)
    }
    st.session_state.portfolio.append(portfolio_item)


def remove_from_portfolio(item_id):
    """Remove a stock from the portfolio"""
    st.session_state.portfolio = [
        item for item in st.session_state.portfolio if item['id'] != item_id
    ]


def get_portfolio_data():
    """Fetch current data for all portfolio stocks"""
    if not st.session_state.portfolio:
        return pd.DataFrame()

    portfolio_data = []

    for item in st.session_state.portfolio:
        try:
            ticker = yf.Ticker(item['symbol'])
            info = ticker.info
            current_price = info.get('regularMarketPrice', 0)

            if current_price > 0:
                current_value = current_price * item['shares']
                purchase_value = item['purchase_price'] * item['shares']
                gain_loss = current_value - purchase_value
                gain_loss_percent = (gain_loss / purchase_value *
                                     100) if purchase_value > 0 else 0

                portfolio_data.append({
                    'Symbol':
                    item['symbol'],
                    'Company':
                    info.get('longName', item['symbol']),
                    'Shares':
                    item['shares'],
                    'Purchase Price':
                    f"${item['purchase_price']:.2f}",
                    'Current Price':
                    f"${current_price:.2f}",
                    'Purchase Value':
                    f"${purchase_value:.2f}",
                    'Current Value':
                    f"${current_value:.2f}",
                    'Gain/Loss':
                    f"${gain_loss:.2f}",
                    'Gain/Loss %':
                    f"{gain_loss_percent:.2f}%",
                    'Purchase Date':
                    item['purchase_date'],
                    'ID':
                    item['id']
                })
        except Exception as e:
            st.error(f"Error fetching data for {item['symbol']}: {str(e)}")

    return pd.DataFrame(portfolio_data)


def create_portfolio_chart():
    """Create a pie chart showing portfolio allocation"""
    if not st.session_state.portfolio:
        return None

    portfolio_df = get_portfolio_data()

    if portfolio_df.empty:
        return None

    # Extract values for pie chart
    values = []
    labels = []

    for _, row in portfolio_df.iterrows():
        # Remove $ and convert to float
        current_value = float(row['Current Value'].replace('$', '').replace(
            ',', ''))
        values.append(current_value)
        labels.append(f"{row['Symbol']} ({row['Shares']} shares)")

    fig = go.Figure(data=[
        go.Pie(labels=labels,
               values=values,
               hole=0.3,
               textinfo='label+percent',
               textposition='outside')
    ])

    fig.update_layout(title="Portfolio Allocation",
                      height=400,
                      showlegend=True)

    return fig


def create_portfolio_performance_chart():
    """Create a chart showing portfolio performance over time"""
    if not st.session_state.portfolio:
        return None

    fig = go.Figure()
    traces_added = 0

    for item in st.session_state.portfolio:
        try:
            ticker = yf.Ticker(item['symbol'])
            
            # Get 60 days of historical data to ensure we have enough for visualization
            end_date = datetime.now()
            start_date_for_data = end_date - timedelta(days=60)
            
            hist = ticker.history(start=start_date_for_data, end=end_date)

            if not hist.empty and len(hist) > 0:
                # Calculate portfolio value over time for this stock
                portfolio_values = hist['Close'] * item['shares']
                
                # Get the purchase date
                purchase_date = datetime.strptime(item['purchase_date'], '%Y-%m-%d')
                
                # Create purchase date marker on the chart
                purchase_date_tz = pd.Timestamp(purchase_date)
                if hist.index.tz is not None:
                    try:
                        purchase_date_tz = purchase_date_tz.tz_localize(hist.index.tz)
                    except:
                        # If localization fails, convert the hist index to naive
                        hist.index = hist.index.tz_localize(None)
                        portfolio_values.index = hist.index
                
                # Add the main performance line (full history)
                fig.add_trace(
                    go.Scatter(
                        x=hist.index,
                        y=portfolio_values,
                        mode='lines',
                        name=f"{item['symbol']} ({item['shares']} shares)",
                        line=dict(width=2),
                        opacity=0.7))
                
                # Add a marker for the purchase date if it's within the data range
                if purchase_date_tz >= hist.index[0] and purchase_date_tz <= hist.index[-1]:
                    # Find the closest date to purchase date
                    closest_idx = hist.index.get_indexer([purchase_date_tz], method='nearest')[0]
                    purchase_price_at_date = portfolio_values.iloc[closest_idx]
                    
                    fig.add_trace(
                        go.Scatter(
                            x=[hist.index[closest_idx]],
                            y=[purchase_price_at_date],
                            mode='markers',
                            name=f"{item['symbol']} Purchase",
                            marker=dict(size=10, symbol='diamond', color='red'),
                            showlegend=False))
                
                traces_added += 1
                
        except Exception as e:
            continue

    # If no traces were added, show a simple message
    if traces_added == 0:
        fig.add_annotation(
            text="Unable to load portfolio data.<br>Please check your internet connection.",
            x=0.5, y=0.5,
            xref="paper", yref="paper",
            showarrow=False,
            font=dict(size=14)
        )

    fig.update_layout(
        title="Portfolio Performance Over Time",
        xaxis_title="Date",
        yaxis_title="Value ($)",
        height=400,
        hovermode='x unified',
        showlegend=True,
        xaxis=dict(showgrid=True),
        yaxis=dict(showgrid=True)
    )

    return fig


def main():
    st.title("📈 Stock Analysis Tool")
    st.markdown(
        "Analyze individual stocks and track your investment portfolio with AI-powered predictions"
    )

    # Show portfolio count if user has stocks
    if st.session_state.portfolio:
        portfolio_count = len(st.session_state.portfolio)
        st.info(f"💼 You currently have {portfolio_count} stock{'s' if portfolio_count != 1 else ''} in your portfolio")

    # Create tabs for different sections
    tab1, tab2 = st.tabs(["📊 Stock Analysis", "📋 Portfolio Tracking"])

    with tab1:
        # Stock Analysis Section
        st.header("Stock Selection")

        col1, col2 = st.columns([1, 1])

        with col1:
            stock_symbol = st.text_input(
                "Enter Stock Symbol",
                placeholder="e.g., AAPL, GOOGL, TSLA",
                help="Enter a valid stock ticker symbol").upper()

        with col2:
            period_options = {
                "1 Month": "1mo",
                "3 Months": "3mo",
                "6 Months": "6mo",
                "1 Year": "1y",
                "2 Years": "2y",
                "5 Years": "5y"
            }

            selected_period = st.selectbox(
                "Select Time Period",
                options=list(period_options.keys()),
                index=3  # Default to 1 year
            )

        # Place button below inputs for better layout
        st.write("")  # Small spacing
        analyze_button = st.button("Analyze Stock", type="primary")

        # Main content area
        # Check if we should fetch new data or use cached data
        should_fetch_data = (analyze_button and stock_symbol) or (
            stock_symbol and 
            st.session_state.get('last_analyzed_symbol') != stock_symbol
        )
        
        if should_fetch_data:
            # Validate stock symbol
            with st.spinner("Validating stock symbol..."):
                is_valid, error_msg = validate_stock_symbol(stock_symbol)

            if not is_valid:
                st.error(f"❌ {error_msg}")
                st.stop()

            # Fetch stock data
            with st.spinner(f"Fetching data for {stock_symbol}..."):
                stock_data = fetch_stock_data(stock_symbol,
                                              period_options[selected_period])

            if stock_data is None:
                st.error("Failed to fetch stock data. Please try again.")
                st.stop()

            info = stock_data['info']
            hist = stock_data['history']

            if hist.empty:
                st.error("No historical data available for this symbol.")
                st.stop()
            
            # Store data in session state
            st.session_state['stock_data'] = stock_data
            st.session_state['last_analyzed_symbol'] = stock_symbol
            st.session_state['last_period'] = selected_period
        
        # Use cached data if available
        elif stock_symbol and st.session_state.get('last_analyzed_symbol') == stock_symbol:
            stock_data = st.session_state.get('stock_data')
            if stock_data:
                info = stock_data['info']
                hist = stock_data['history']
            else:
                stock_data = None
        else:
            stock_data = None
        
        # Display analysis if we have stock data
        if stock_data and stock_symbol and 'info' in locals() and 'hist' in locals():
            # Display company header
            company_name = info.get('longName', stock_symbol)
            current_price = info.get('regularMarketPrice', 0)
            previous_close = info.get('previousClose', 0)
            change = current_price - previous_close if current_price and previous_close else 0
            change_percent = (change / previous_close *
                              100) if previous_close else 0

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric(label=f"{company_name} ({stock_symbol})",
                          value=f"${current_price:.2f}",
                          delta=f"{change:+.2f} ({change_percent:+.2f}%)")

            with col2:
                market_cap = info.get('marketCap', 0)
                st.metric("Market Cap", format_number(market_cap))

            with col3:
                volume = info.get('volume', 0)
                st.metric("Volume", f"{volume:,}" if volume else "N/A")

            with col4:
                pe_ratio = info.get('trailingPE', 0)
                st.metric("P/E Ratio",
                          f"{pe_ratio:.2f}" if pe_ratio else "N/A")

            # Charts section
            st.header("📊 Interactive Charts")

            chart_tab1, chart_tab2, chart_tab3 = st.tabs([
                "Candlestick Chart", "Price & Moving Averages",
                "AI Price Prediction"
            ])

            with chart_tab1:
                if len(hist) > 0:
                    price_chart = create_price_chart(hist, stock_symbol)
                    st.plotly_chart(price_chart, use_container_width=True)
                else:
                    st.warning(
                        "Insufficient data to display candlestick chart")

            with chart_tab2:
                if len(hist) > 50:  # Need enough data for moving averages
                    performance_chart = create_performance_chart(
                        hist, stock_symbol)
                    st.plotly_chart(performance_chart,
                                    use_container_width=True)
                else:
                    st.warning(
                        "Insufficient data to display moving averages (need at least 50 days)"
                    )

            with chart_tab3:
                st.subheader("🤖 Machine Learning Price Prediction")

            if not ML_AVAILABLE:
                st.error(
                    "Machine learning libraries are not properly installed. Please contact support."
                )
            elif len(hist) >= 100:  # Need sufficient data for ML
                with st.spinner(
                        "Training AI models and generating predictions..."):
                    # Prepare data for ML
                    ml_data = prepare_ml_features(hist)

                    # Train models
                    models, feature_columns = train_prediction_models(ml_data)

                    if models:
                        # Generate predictions
                        predictions = predict_future_prices(
                            models, ml_data, feature_columns)

                        # Display prediction chart
                        prediction_chart = create_prediction_chart(
                            hist, models, predictions, stock_symbol)
                        st.plotly_chart(prediction_chart,
                                        use_container_width=True)

                        # Display model performance
                        st.subheader("📊 Model Performance")

                        model_perf_cols = st.columns(len(models))

                        for i, (model_name,
                                model_info) in enumerate(models.items()):
                            with model_perf_cols[i]:
                                st.metric(
                                    label=f"{model_name} R² Score",
                                    value=f"{model_info['r2_score']:.3f}")
                                st.write(
                                    f"**RMSE:** ${model_info['rmse']:.2f}")
                                st.write(f"**MAE:** ${model_info['mae']:.2f}")

                        # Display future predictions table
                        st.subheader("📈 5-Day Price Predictions")

                        future_dates = pd.date_range(start=hist.index[-1] +
                                                     timedelta(days=1),
                                                     periods=5,
                                                     freq='D')
                        pred_df = pd.DataFrame(index=future_dates)

                        for model_name, pred_prices in predictions.items():
                            pred_df[model_name] = [
                                f"${price:.2f}" for price in pred_prices
                            ]

                        pred_df.index = pred_df.index.strftime('%Y-%m-%d')
                        st.dataframe(pred_df, use_container_width=True)

                        # Add prediction disclaimer
                        st.warning("""
                        ⚠️ **Investment Disclaimer:**
                        These predictions are generated by machine learning models for educational purposes only. 
                        Stock market predictions are inherently uncertain and should not be used as the sole basis for investment decisions. 
                        Always consult with financial advisors and conduct your own research before making investment decisions.
                        """)
                    else:
                        st.error(
                            "Unable to train ML models with the available data"
                        )
            else:
                st.warning(
                    "Need at least 100 days of historical data for accurate ML predictions. Please select a longer time period."
                )

            # Financial Summary Tables
            st.header("📋 Financial Summary")

            summary_data = create_financial_summary_table(info)

            # Create tabs for different categories
            tabs = st.tabs(list(summary_data.keys()))

            for tab, (category, data) in zip(tabs, summary_data.items()):
                with tab:
                    # Convert dict to DataFrame for better display
                    df = pd.DataFrame(list(data.items()))
                    df.columns = ['Metric', 'Value']
                    st.table(df)

            # Additional Analysis
            st.header("📈 Additional Analysis")

            col1, col2 = st.columns(2)

            with col1:
                if len(hist) > 1:
                    # Calculate some basic statistics
                    returns = hist['Close'].pct_change().dropna()

                    st.subheader("Performance Metrics")

                    # Performance over selected period
                    total_return = (
                        (hist['Close'].iloc[-1] / hist['Close'].iloc[0]) -
                        1) * 100
                    volatility = returns.std() * np.sqrt(
                        252) * 100  # Annualized volatility

                perf_metrics = {
                    "Total Return": f"{total_return:.2f}%",
                    "Annualized Volatility": f"{volatility:.2f}%",
                    "Average Daily Return": f"{returns.mean() * 100:.3f}%",
                    "Best Day": f"{returns.max() * 100:.2f}%",
                    "Worst Day": f"{returns.min() * 100:.2f}%"
                }

                for metric, value in perf_metrics.items():
                    st.write(f"**{metric}:** {value}")

            with col2:
                st.subheader("Price Statistics")

            price_stats = {
                "Current Price":
                f"${current_price:.2f}",
                "52-Week High":
                format_number(info.get('fiftyTwoWeekHigh', 0)),
                "52-Week Low":
                format_number(info.get('fiftyTwoWeekLow', 0)),
                "Average Volume (10d)":
                f"{info.get('averageVolume10days', 0):,}"
                if info.get('averageVolume10days') else "N/A",
                "Beta":
                f"{info.get('beta', 0):.2f}" if info.get('beta') else "N/A"
            }

            for stat, value in price_stats.items():
                st.write(f"**{stat}:** {value}")

            # Company Description
            if info.get('longBusinessSummary'):
                st.header("🏢 Company Overview")
                with st.expander("Business Summary", expanded=False):
                    st.write(info['longBusinessSummary'])

            # Add to Portfolio section
            st.header("💼 Add to Portfolio")
            with st.expander("Add this stock to your portfolio",
                             expanded=False):
                portfolio_col1, portfolio_col2, portfolio_col3 = st.columns(3)

                with portfolio_col1:
                    shares = st.number_input("Number of Shares",
                                             min_value=0.01,
                                             value=1.0,
                                             step=0.01)

                with portfolio_col2:
                    purchase_price = st.number_input(
                        "Purchase Price ($)",
                        min_value=0.01,
                        value=float(current_price),
                        step=0.01)

                with portfolio_col3:
                    purchase_date = st.date_input("Purchase Date",
                                                  value=datetime.now().date())

                if st.button("Add to Portfolio", type="secondary", key=f"add_portfolio_{stock_symbol}"):
                    add_to_portfolio(stock_symbol, shares, purchase_price,
                                     str(purchase_date))
                    # Store success message in session state instead of using st.rerun()
                    st.session_state[f'portfolio_success_{stock_symbol}'] = f"✅ Added {shares} shares of {stock_symbol} to your portfolio!"
                
                # Display success message if it exists
                if f'portfolio_success_{stock_symbol}' in st.session_state:
                    st.success(st.session_state[f'portfolio_success_{stock_symbol}'])
                    # Clear the message after displaying it once
                    del st.session_state[f'portfolio_success_{stock_symbol}']

        if not stock_symbol and analyze_button:
            st.warning("Please enter a stock symbol to analyze.")

        # Instructions when no stock is selected
        if not stock_symbol:
            st.info("""
            👆 **How to use this tool:**
            
            1. Enter a valid stock ticker symbol (e.g., AAPL, GOOGL, TSLA)
            2. Select your preferred time period for analysis
            3. Click "Analyze Stock" to get comprehensive financial data
            4. Add stocks to your portfolio for tracking
            
            **Features:**
            - 📊 Interactive candlestick and price charts
            - 📋 Detailed financial summary tables
            - 📈 Key performance metrics and ratios
            - 🤖 AI-powered price predictions
            - 💼 Portfolio tracking functionality
            """)

    with tab2:
        # Portfolio Tracking Section
        st.header("💼 Portfolio Tracking")

        if not st.session_state.portfolio:
            st.info("""
            📋 **Your portfolio is empty**
            
            To get started:
            1. Go to the "Stock Analysis" tab
            2. Analyze a stock you're interested in
            3. Use the "Add to Portfolio" section to track your investments
            """)
        else:
            # Portfolio Summary
            portfolio_df = get_portfolio_data()

            if not portfolio_df.empty:
                # Portfolio overview metrics
                total_current_value = sum([
                    float(val.replace('$', '').replace(',', ''))
                    for val in portfolio_df['Current Value']
                ])
                total_purchase_value = sum([
                    float(val.replace('$', '').replace(',', ''))
                    for val in portfolio_df['Purchase Value']
                ])
                total_gain_loss = total_current_value - total_purchase_value
                total_gain_loss_percent = (
                    total_gain_loss / total_purchase_value *
                    100) if total_purchase_value > 0 else 0

                # Display portfolio metrics
                metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(
                    4)

                with metric_col1:
                    st.metric("Total Portfolio Value",
                              f"${total_current_value:,.2f}")

                with metric_col2:
                    st.metric("Total Investment",
                              f"${total_purchase_value:,.2f}")

                with metric_col3:
                    st.metric("Total Gain/Loss", f"${total_gain_loss:,.2f}",
                              f"{total_gain_loss_percent:.2f}%")

                with metric_col4:
                    st.metric("Number of Holdings", len(portfolio_df))

                # Portfolio Charts
                st.subheader("📊 Portfolio Visualization")

                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    # Portfolio allocation pie chart
                    allocation_chart = create_portfolio_chart()
                    if allocation_chart:
                        st.plotly_chart(allocation_chart,
                                        use_container_width=True)

                with chart_col2:
                    # Portfolio performance over time
                    performance_chart = create_portfolio_performance_chart()
                    if performance_chart:
                        st.plotly_chart(performance_chart,
                                        use_container_width=True)

                # Portfolio Details Table
                st.subheader("📋 Portfolio Holdings")

                # Remove button functionality
                for idx, row in portfolio_df.iterrows():
                    col1, col2 = st.columns([4, 1])

                    with col1:
                        # Display stock info
                        st.write(f"**{row['Symbol']}** - {row['Company']}")
                        st.write(
                            f"Shares: {row['Shares']} | Current: {row['Current Price']} | Gain/Loss: {row['Gain/Loss']} ({row['Gain/Loss %']})"
                        )

                    with col2:
                        if st.button(f"Remove", key=f"remove_{row['ID']}"):
                            remove_from_portfolio(row['ID'])
                            st.rerun()

                    st.divider()

                # Detailed portfolio table
                with st.expander("Detailed Portfolio Table", expanded=False):
                    display_df = portfolio_df.drop(
                        'ID', axis=1)  # Remove ID column for display
                    st.dataframe(display_df, use_container_width=True)

        # Manual Add Stock to Portfolio
        st.subheader("➕ Add Stock Manually")
        with st.expander("Add a stock to your portfolio manually",
                         expanded=False):
            manual_col1, manual_col2, manual_col3, manual_col4 = st.columns(4)

            with manual_col1:
                manual_symbol = st.text_input(
                    "Stock Symbol", placeholder="e.g., AAPL").upper()

            with manual_col2:
                manual_shares = st.number_input("Shares",
                                                min_value=0.01,
                                                value=1.0,
                                                step=0.01,
                                                key="manual_shares")

            with manual_col3:
                manual_price = st.number_input("Purchase Price ($)",
                                               min_value=0.01,
                                               value=100.0,
                                               step=0.01,
                                               key="manual_price")

            with manual_col4:
                manual_date = st.date_input("Purchase Date",
                                            value=datetime.now().date(),
                                            key="manual_date")

            if st.button("Add to Portfolio", key="manual_add"):
                if manual_symbol:
                    # Validate symbol
                    is_valid, error_msg = validate_stock_symbol(manual_symbol)
                    if is_valid:
                        add_to_portfolio(manual_symbol, manual_shares,
                                         manual_price, str(manual_date))
                        st.success(
                            f"Added {manual_shares} shares of {manual_symbol} to your portfolio!"
                        )
                        st.rerun()
                    else:
                        st.error(f"Invalid stock symbol: {error_msg}")
                else:
                    st.warning("Please enter a stock symbol.")


if __name__ == "__main__":
    main()
