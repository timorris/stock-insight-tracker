# Stock Analysis Tool

## Overview

This is a Streamlit-based stock analysis web application that provides comprehensive stock market analysis using Yahoo Finance data. The application allows users to analyze stock performance through interactive visualizations, detailed financial metrics, and AI-powered price predictions using machine learning models.

## User Preferences

Preferred communication style: Simple, everyday language.

## Recent Changes

**2025-08-22:** Successfully completed comprehensive portfolio tracking implementation
- Implemented full portfolio management system with add/remove stock capabilities
- Created portfolio visualization with allocation pie charts and performance tracking
- Added portfolio metrics showing total value, gains/losses, and holdings count
- Fixed critical session state persistence issues that were causing page resets
- Resolved input widget interaction problems (number inputs, date picker, buttons)
- Added portfolio counter display showing number of tracked stocks
- Fixed portfolio performance chart timezone datetime comparison errors
- Redesigned chart logic to display 60-day historical performance with purchase markers
- User confirmed all portfolio functionality works perfectly including performance charts

**2025-08-22:** Successfully implemented AI-powered stock price prediction feature
- Added machine learning models (Linear Regression and Random Forest)
- Created comprehensive technical indicators (SMA, EMA, RSI, MACD, volume ratios)
- Integrated 5-day future price predictions with model performance metrics
- Added interactive prediction charts showing historical and forecasted prices
- User confirmed feature works well and looks awesome
- Improved UI layout: moved "Analyze Stock" button below input fields for better alignment across screen sizes

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit - A Python-based web framework for rapid data application development
- **UI Components**: Streamlit's built-in widgets and components for user interaction
- **Layout**: Wide layout configuration for better data visualization display
- **Page Configuration**: Custom page title and icon for branding

### Backend Architecture
- **Language**: Python
- **Data Processing**: Pandas for data manipulation and analysis
- **Financial Data**: Yahoo Finance API (yfinance) for real-time and historical stock data
- **Architecture Pattern**: Single-file application with modular functions

## Key Components

### Data Layer
- **Yahoo Finance Integration**: Primary data source for stock information
  - Real-time stock prices
  - Historical data
  - Dividend information
  - Stock splits data
  - Company information and metrics

### Visualization Layer
- **Plotly**: Advanced interactive charting library
  - Express module for quick plotting
  - Graph Objects for custom charts
  - Subplots for multi-panel displays
- **Chart Types**: Support for various financial visualizations

### Validation Layer
- **Stock Symbol Validation**: Built-in validation to ensure valid stock symbols
- **Error Handling**: Comprehensive error handling for API failures and invalid data

### Core Functions
1. `validate_stock_symbol()`: Validates stock symbols before data fetching
2. `fetch_stock_data()`: Comprehensive data retrieval from Yahoo Finance
3. Data processing functions for financial calculations
4. **Machine Learning Functions** (Added 2025-08-22):
   - `prepare_ml_features()`: Creates technical indicators and features for ML models
   - `train_prediction_models()`: Trains Linear Regression and Random Forest models
   - `predict_future_prices()`: Generates 5-day future price predictions
   - `create_prediction_chart()`: Visualizes historical and predicted prices
5. **Portfolio Management Functions** (Added 2025-08-22):
   - `add_to_portfolio()`: Add stocks to user's tracking portfolio
   - `remove_from_portfolio()`: Remove stocks from portfolio
   - `get_portfolio_data()`: Fetch real-time data for all portfolio holdings
   - `create_portfolio_chart()`: Generate portfolio allocation pie chart
   - `create_portfolio_performance_chart()`: Track portfolio performance over time

## Data Flow

1. **User Input**: Stock symbol entered through Streamlit interface
2. **Validation**: Symbol validated against Yahoo Finance API
3. **Data Fetching**: Historical and real-time data retrieved
4. **Processing**: Data cleaned and prepared for visualization
5. **Visualization**: Interactive charts generated using Plotly
6. **Display**: Results presented through Streamlit interface

## External Dependencies

### Core Libraries
- **streamlit**: Web application framework
- **yfinance**: Yahoo Finance data access
- **pandas**: Data manipulation and analysis
- **plotly**: Interactive visualization
- **numpy**: Numerical computations
- **scikit-learn**: Machine learning models and preprocessing
- **tensorflow/keras**: Deep learning framework (installed for future enhancements)

### API Dependencies
- **Yahoo Finance**: Primary financial data provider
  - No API key required
  - Rate limiting considerations
  - Real-time and historical data access

## Deployment Strategy

### Local Development
- Direct Python execution using Streamlit CLI
- Hot reloading for development efficiency

### Production Considerations
- **Streamlit Cloud**: Native deployment platform
- **Docker**: Containerization support for consistent deployment
- **Environment Variables**: Configuration management for different environments

### Performance Optimization
- Caching strategies for frequently accessed data
- Efficient data processing with Pandas
- Optimized chart rendering with Plotly

## Technical Decisions

### Why Streamlit?
- **Problem**: Need for rapid development of data-driven web applications
- **Solution**: Streamlit provides quick UI development with minimal code
- **Alternatives**: Flask/Django (more complex), Dash (similar but different ecosystem)
- **Pros**: Fast development, built-in widgets, easy deployment
- **Cons**: Limited customization, single-threaded architecture

### Why Yahoo Finance (yfinance)?
- **Problem**: Need reliable, free financial data source
- **Solution**: yfinance provides comprehensive stock data without API costs
- **Alternatives**: Alpha Vantage, Quandl (require API keys), Bloomberg (expensive)
- **Pros**: Free, comprehensive data, easy integration
- **Cons**: Rate limiting, potential reliability issues

### Why Plotly?
- **Problem**: Need interactive, professional financial charts
- **Solution**: Plotly offers advanced charting with financial chart types
- **Alternatives**: Matplotlib (static), Bokeh (different API)
- **Pros**: Interactive charts, financial chart types, web-ready
- **Cons**: Larger bundle size, learning curve
