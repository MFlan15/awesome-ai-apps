# LSTM KNN-7 Crypto Trading Strategy

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

An advanced cryptocurrency trading strategy that combines **LSTM (Long Short-Term Memory)** neural networks with **KNN-7 (K-Nearest Neighbors)** for high-volatility crypto trading on 5-minute timeframes.

## 🎯 Strategy Overview

This strategy is specifically designed for **high-volatility cryptocurrency markets** and uses a hybrid approach:

- **LSTM Neural Network**: Predicts future price movements based on historical patterns
- **KNN-7 Algorithm**: Identifies similar market conditions from historical data (k=7 neighbors)
- **5-Minute Timeframe**: Optimized for short-term trading opportunities
- **Volatility Filtering**: Only trades during high-volatility periods using ATR (Average True Range)
- **No VWAP**: Pure price action and pattern-based strategy

## 🚀 Features

- ✅ Real-time 5-minute crypto data fetching from multiple exchanges
- ✅ LSTM model for time-series price prediction
- ✅ KNN-7 pattern recognition for similar market conditions
- ✅ ATR-based high volatility detection and filtering
- ✅ Risk management with dynamic stop-loss and take-profit
- ✅ Comprehensive backtesting engine
- ✅ Performance visualization and metrics
- ✅ Support for multiple cryptocurrencies (BTC, ETH, SOL, etc.)

## 📊 How It Works

### 1. Data Collection
- Fetches 5-minute OHLCV (Open, High, Low, Close, Volume) data
- Supports multiple crypto exchanges (Binance, Coinbase, etc.)
- Real-time and historical data processing

### 2. Volatility Analysis
- Calculates ATR (Average True Range) for volatility measurement
- Filters for high-volatility periods (ATR > threshold)
- Ensures optimal trading conditions

### 3. LSTM Prediction
- Trains on historical price patterns
- Predicts next price movement direction
- Uses sequence of 60 previous 5-minute candles

### 4. KNN-7 Pattern Matching
- Finds 7 most similar historical patterns
- Analyzes outcomes of similar market conditions
- Provides confidence score for predictions

### 5. Signal Generation
- Combines LSTM prediction + KNN-7 consensus
- Generates BUY/SELL/HOLD signals
- Only trades during high volatility periods

### 6. Risk Management
- Dynamic stop-loss based on ATR
- Take-profit targets using risk-reward ratio
- Position sizing based on volatility

## 🛠️ Installation

### Prerequisites
- Python 3.10 or higher
- pip or uv package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Arindam200/awesome-ai-apps.git
   cd awesome-ai-apps/advance_ai_agents/lstm_knn_crypto_strategy
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure settings** (optional)
   Edit `config.py` to customize:
   - Trading pairs
   - Volatility thresholds
   - Risk parameters
   - Model hyperparameters

## 💻 Usage

### Basic Usage

```bash
# Run the strategy with default settings (BTC/USDT)
python main.py

# Specify a different trading pair
python main.py --symbol ETHUSDT

# Run backtesting mode
python main.py --mode backtest --symbol BTCUSDT --days 30

# Live trading mode (paper trading)
python main.py --mode live --symbol SOLUSDT
```

### Command Line Options

```bash
python main.py [OPTIONS]

Options:
  --symbol TEXT          Trading pair (default: BTCUSDT)
  --mode TEXT           Mode: backtest, live, train (default: backtest)
  --days INTEGER        Days of historical data (default: 30)
  --interval TEXT       Timeframe: 5m (default: 5m)
  --volatility FLOAT    Volatility threshold (default: 0.02)
  --help                Show this message and exit
```

### Python API

```python
from strategy import LSTMKNNStrategy
from data_fetcher import CryptoDataFetcher

# Initialize strategy
strategy = LSTMKNNStrategy(
    symbol='BTCUSDT',
    interval='5m',
    volatility_threshold=0.02
)

# Fetch data
fetcher = CryptoDataFetcher()
data = fetcher.fetch_data('BTCUSDT', days=30)

# Train models
strategy.train(data)

# Generate signals
signal = strategy.generate_signal(data)
print(f"Signal: {signal}")

# Run backtest
results = strategy.backtest(data)
print(f"Total Return: {results['total_return']:.2%}")
print(f"Win Rate: {results['win_rate']:.2%}")
```

## 📈 Performance Metrics

The strategy tracks and reports:

- **Total Return**: Overall profit/loss percentage
- **Win Rate**: Percentage of profitable trades
- **Sharpe Ratio**: Risk-adjusted returns
- **Max Drawdown**: Largest peak-to-trough decline
- **Average Trade Duration**: Mean holding period
- **Profit Factor**: Gross profit / Gross loss
- **Number of Trades**: Total executed trades

## 🧪 Backtesting Example

```bash
python main.py --mode backtest --symbol BTCUSDT --days 90
```

**Sample Output:**
```
=== LSTM KNN-7 Strategy Backtest Results ===
Symbol: BTCUSDT
Period: 90 days (5-minute candles)
High Volatility Periods: 45.2%

Performance Metrics:
- Total Return: +23.45%
- Win Rate: 58.3%
- Sharpe Ratio: 1.82
- Max Drawdown: -8.7%
- Total Trades: 127
- Avg Trade Duration: 2.3 hours
- Profit Factor: 1.67

LSTM Accuracy: 61.2%
KNN-7 Accuracy: 59.8%
Combined Accuracy: 64.5%
```

## 📁 Project Structure

```
lstm_knn_crypto_strategy/
├── main.py                    # CLI entry point
├── strategy.py                # Main LSTM + KNN-7 strategy
├── data_fetcher.py            # Crypto data fetching
├── volatility_analyzer.py     # Volatility detection
├── backtester.py              # Backtesting engine
├── visualizer.py              # Performance visualization
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── models/                    # Saved LSTM models (auto-generated)
```

## ⚙️ Configuration

Key parameters in `strategy.py`:

```python
# LSTM Parameters
SEQUENCE_LENGTH = 60        # Number of 5-min candles for LSTM input
LSTM_UNITS = 128           # LSTM layer units
EPOCHS = 50                # Training epochs

# KNN Parameters
K_NEIGHBORS = 7            # Number of neighbors (KNN-7)
FEATURE_WINDOW = 20        # Feature extraction window

# Volatility Parameters
ATR_PERIOD = 14            # ATR calculation period
VOLATILITY_THRESHOLD = 0.02 # Minimum ATR for trading

# Risk Management
STOP_LOSS_ATR = 2.0        # Stop-loss in ATR multiples
TAKE_PROFIT_ATR = 3.0      # Take-profit in ATR multiples
POSITION_SIZE = 0.1        # 10% of capital per trade
```

## 🔬 Technical Details

### LSTM Architecture
- Input: 60 x 5 features (OHLCV)
- LSTM Layer 1: 128 units, return sequences
- LSTM Layer 2: 64 units
- Dense Layer: 32 units, ReLU activation
- Output: 1 unit, Sigmoid activation (price direction)

### KNN-7 Features
- Price momentum (multiple timeframes)
- RSI (Relative Strength Index)
- MACD (Moving Average Convergence Divergence)
- Bollinger Bands position
- Volume profile

### Volatility Filter
- ATR > threshold for trade entry
- Dynamic threshold adjustment
- Volatility regime detection

## 🎨 Visualization

The strategy generates comprehensive visualizations:

```bash
python visualizer.py --results backtest_results.json
```

**Generated Charts:**
- Equity curve
- Drawdown chart
- Trade distribution
- Win/loss analysis
- Volatility periods overlay
- LSTM vs KNN predictions

## ⚠️ Risk Disclaimer

**This is an educational project and should NOT be used for live trading without thorough testing and understanding.**

- Cryptocurrency trading involves substantial risk
- Past performance does not guarantee future results
- Always use proper risk management
- Start with paper trading before live trading
- Never invest more than you can afford to lose

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](../../LICENSE) file for details.

## 🙏 Acknowledgments

- Built with TensorFlow/Keras for LSTM implementation
- scikit-learn for KNN-7 algorithm
- CCXT for cryptocurrency exchange integration
- pandas-ta for technical indicators

## 📞 Support

For questions or issues, please open an issue on GitHub or contact the maintainers.

---

**Happy Trading! 🚀📈**
