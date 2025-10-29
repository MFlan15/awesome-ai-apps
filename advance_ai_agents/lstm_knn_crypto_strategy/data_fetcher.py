"""
Data Fetcher for Cryptocurrency 5-Minute Data
Fetches OHLCV data from multiple exchanges using CCXT
"""

import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, List
import time


class CryptoDataFetcher:
    """
    Fetches 5-minute cryptocurrency data from exchanges
    """
    
    def __init__(self, exchange_name: str = 'binance'):
        """
        Initialize the data fetcher
        
        Args:
            exchange_name: Name of the exchange (default: binance)
        """
        self.exchange_name = exchange_name
        self.exchange = self._initialize_exchange(exchange_name)
        
    def _initialize_exchange(self, exchange_name: str):
        """Initialize CCXT exchange"""
        try:
            exchange_class = getattr(ccxt, exchange_name)
            exchange = exchange_class({
                'enableRateLimit': True,
                'options': {'defaultType': 'spot'}
            })
            return exchange
        except Exception as e:
            print(f"Error initializing exchange {exchange_name}: {e}")
            # Fallback to binance
            return ccxt.binance({'enableRateLimit': True})
    
    def fetch_data(
        self, 
        symbol: str = 'BTC/USDT',
        days: int = 30,
        interval: str = '5m'
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data
        
        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            days: Number of days of historical data
            interval: Timeframe (default: '5m')
            
        Returns:
            DataFrame with OHLCV data
        """
        print(f"Fetching {days} days of {interval} data for {symbol}...")
        
        # Calculate timestamp
        since = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
        
        all_candles = []
        
        try:
            # Fetch data in chunks (exchanges have limits)
            while True:
                candles = self.exchange.fetch_ohlcv(
                    symbol=symbol,
                    timeframe=interval,
                    since=since,
                    limit=1000
                )
                
                if not candles:
                    break
                    
                all_candles.extend(candles)
                
                # Update since to last candle timestamp
                since = candles[-1][0] + 1
                
                # Check if we've reached current time
                if candles[-1][0] >= int(datetime.now().timestamp() * 1000):
                    break
                    
                # Rate limiting
                time.sleep(self.exchange.rateLimit / 1000)
                
        except Exception as e:
            print(f"Error fetching data: {e}")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame(
            all_candles,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        
        # Convert timestamp to datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)
        
        # Convert to float
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = df[col].astype(float)
        
        print(f"Fetched {len(df)} candles from {df.index[0]} to {df.index[-1]}")
        
        return df
    
    def fetch_realtime_data(
        self,
        symbol: str = 'BTC/USDT',
        interval: str = '5m',
        limit: int = 100
    ) -> pd.DataFrame:
        """
        Fetch recent real-time data
        
        Args:
            symbol: Trading pair
            interval: Timeframe
            limit: Number of recent candles
            
        Returns:
            DataFrame with recent OHLCV data
        """
        try:
            candles = self.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=interval,
                limit=limit
            )
            
            df = pd.DataFrame(
                candles,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)
            
            return df
            
        except Exception as e:
            print(f"Error fetching real-time data: {e}")
            return pd.DataFrame()
    
    def get_available_symbols(self) -> List[str]:
        """
        Get list of available trading pairs
        
        Returns:
            List of trading pair symbols
        """
        try:
            markets = self.exchange.load_markets()
            # Filter for USDT pairs
            usdt_pairs = [
                symbol for symbol in markets.keys() 
                if '/USDT' in symbol and markets[symbol]['active']
            ]
            return sorted(usdt_pairs)
        except Exception as e:
            print(f"Error fetching symbols: {e}")
            return []
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators to the dataframe
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with added technical indicators
        """
        df = df.copy()
        
        # Returns
        df['returns'] = df['close'].pct_change()
        
        # Moving Averages
        df['sma_20'] = df['close'].rolling(window=20).mean()
        df['sma_50'] = df['close'].rolling(window=50).mean()
        df['ema_12'] = df['close'].ewm(span=12, adjust=False).mean()
        df['ema_26'] = df['close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        df['macd'] = df['ema_12'] - df['ema_26']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # RSI
        df['rsi'] = self._calculate_rsi(df['close'], period=14)
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # ATR (Average True Range)
        df['atr'] = self._calculate_atr(df, period=14)
        
        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Price momentum
        df['momentum_5'] = df['close'].pct_change(periods=5)
        df['momentum_10'] = df['close'].pct_change(periods=10)
        df['momentum_20'] = df['close'].pct_change(periods=20)
        
        # Stochastic Oscillator
        low_14 = df['low'].rolling(window=14).min()
        high_14 = df['high'].rolling(window=14).max()
        df['stoch_k'] = 100 * (df['close'] - low_14) / (high_14 - low_14)
        df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range"""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        return atr
    
    def prepare_data_for_ml(
        self,
        df: pd.DataFrame,
        sequence_length: int = 60
    ) -> tuple:
        """
        Prepare data for machine learning models
        
        Args:
            df: DataFrame with OHLCV and indicators
            sequence_length: Length of sequences for LSTM
            
        Returns:
            Tuple of (X, y) for training
        """
        # Add indicators if not present
        if 'rsi' not in df.columns:
            df = self.add_technical_indicators(df)
        
        # Select features
        feature_columns = [
            'open', 'high', 'low', 'close', 'volume',
            'returns', 'rsi', 'macd', 'macd_hist',
            'bb_position', 'atr', 'volume_ratio',
            'momentum_5', 'momentum_10', 'stoch_k'
        ]
        
        # Drop NaN values
        df = df.dropna()
        
        # Normalize features
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df[feature_columns])
        
        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(scaled_data)):
            X.append(scaled_data[i-sequence_length:i])
            # Target: 1 if price goes up, 0 if down
            y.append(1 if df['close'].iloc[i] > df['close'].iloc[i-1] else 0)
        
        return np.array(X), np.array(y), scaler


if __name__ == "__main__":
    # Example usage
    fetcher = CryptoDataFetcher(exchange_name='binance')
    
    # Fetch data
    df = fetcher.fetch_data(symbol='BTC/USDT', days=7, interval='5m')
    
    if not df.empty:
        print(f"\nData shape: {df.shape}")
        print(f"\nFirst few rows:")
        print(df.head())
        
        # Add technical indicators
        df_with_indicators = fetcher.add_technical_indicators(df)
        print(f"\nData with indicators shape: {df_with_indicators.shape}")
        print(f"\nColumns: {df_with_indicators.columns.tolist()}")
        
        # Prepare for ML
        X, y, scaler = fetcher.prepare_data_for_ml(df_with_indicators)
        print(f"\nML data prepared:")
        print(f"X shape: {X.shape}")
        print(f"y shape: {y.shape}")
        print(f"Positive samples: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
