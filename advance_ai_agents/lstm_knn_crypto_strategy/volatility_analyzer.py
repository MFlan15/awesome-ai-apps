"""
Volatility Analyzer for High Volatility Detection
Uses ATR and other metrics to identify high volatility periods
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple


class VolatilityAnalyzer:
    """
    Analyzes market volatility and filters for high volatility periods
    """
    
    def __init__(
        self,
        atr_period: int = 14,
        volatility_threshold: float = 0.02,
        lookback_period: int = 100
    ):
        """
        Initialize volatility analyzer
        
        Args:
            atr_period: Period for ATR calculation
            volatility_threshold: Minimum volatility for trading (as percentage)
            lookback_period: Period for volatility regime detection
        """
        self.atr_period = atr_period
        self.volatility_threshold = volatility_threshold
        self.lookback_period = lookback_period
    
    def calculate_atr(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate Average True Range
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Series with ATR values
        """
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        atr = true_range.rolling(window=self.atr_period).mean()
        
        return atr
    
    def calculate_normalized_atr(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate ATR normalized by price (ATR%)
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Series with normalized ATR values
        """
        atr = self.calculate_atr(df)
        normalized_atr = (atr / df['close']) * 100
        return normalized_atr
    
    def calculate_historical_volatility(
        self,
        df: pd.DataFrame,
        window: int = 20
    ) -> pd.Series:
        """
        Calculate historical volatility (standard deviation of returns)
        
        Args:
            df: DataFrame with close prices
            window: Rolling window for calculation
            
        Returns:
            Series with historical volatility
        """
        returns = df['close'].pct_change()
        volatility = returns.rolling(window=window).std() * np.sqrt(288)  # Annualized for 5-min data
        return volatility
    
    def calculate_parkinson_volatility(
        self,
        df: pd.DataFrame,
        window: int = 20
    ) -> pd.Series:
        """
        Calculate Parkinson's volatility (uses high-low range)
        More efficient than close-to-close volatility
        
        Args:
            df: DataFrame with OHLC data
            window: Rolling window
            
        Returns:
            Series with Parkinson volatility
        """
        hl_ratio = np.log(df['high'] / df['low'])
        parkinson_vol = np.sqrt(
            (1 / (4 * np.log(2))) * 
            hl_ratio.pow(2).rolling(window=window).mean()
        ) * np.sqrt(288)  # Annualized
        
        return parkinson_vol
    
    def detect_volatility_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect volatility regime (low, medium, high)
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            DataFrame with volatility regime indicators
        """
        df = df.copy()
        
        # Calculate various volatility metrics
        df['atr'] = self.calculate_atr(df)
        df['atr_pct'] = self.calculate_normalized_atr(df)
        df['hist_vol'] = self.calculate_historical_volatility(df)
        df['parkinson_vol'] = self.calculate_parkinson_volatility(df)
        
        # Calculate volatility percentiles
        df['atr_percentile'] = df['atr_pct'].rolling(
            window=self.lookback_period
        ).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
        
        # Volatility regime classification
        df['volatility_regime'] = pd.cut(
            df['atr_percentile'],
            bins=[0, 0.33, 0.67, 1.0],
            labels=['low', 'medium', 'high']
        )
        
        # High volatility flag
        df['is_high_volatility'] = (
            (df['atr_pct'] > self.volatility_threshold) &
            (df['volatility_regime'] == 'high')
        )
        
        return df
    
    def calculate_volatility_score(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate composite volatility score (0-100)
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Series with volatility scores
        """
        df = df.copy()
        
        # Calculate components
        atr_pct = self.calculate_normalized_atr(df)
        hist_vol = self.calculate_historical_volatility(df)
        
        # Normalize to 0-100 scale
        atr_score = (atr_pct / atr_pct.rolling(100).max()) * 100
        vol_score = (hist_vol / hist_vol.rolling(100).max()) * 100
        
        # Composite score (weighted average)
        composite_score = (atr_score * 0.6 + vol_score * 0.4)
        
        return composite_score.fillna(0)
    
    def get_volatility_stats(self, df: pd.DataFrame) -> Dict:
        """
        Get comprehensive volatility statistics
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Dictionary with volatility statistics
        """
        df_vol = self.detect_volatility_regime(df)
        
        stats = {
            'current_atr': df_vol['atr'].iloc[-1],
            'current_atr_pct': df_vol['atr_pct'].iloc[-1],
            'avg_atr_pct': df_vol['atr_pct'].mean(),
            'max_atr_pct': df_vol['atr_pct'].max(),
            'min_atr_pct': df_vol['atr_pct'].min(),
            'current_hist_vol': df_vol['hist_vol'].iloc[-1],
            'avg_hist_vol': df_vol['hist_vol'].mean(),
            'current_regime': df_vol['volatility_regime'].iloc[-1],
            'high_vol_periods': df_vol['is_high_volatility'].sum(),
            'high_vol_percentage': (df_vol['is_high_volatility'].sum() / len(df_vol)) * 100,
            'volatility_score': self.calculate_volatility_score(df_vol).iloc[-1]
        }
        
        return stats
    
    def filter_high_volatility_periods(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Filter data to only high volatility periods
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Tuple of (high_vol_data, all_data_with_flags)
        """
        df_vol = self.detect_volatility_regime(df)
        high_vol_df = df_vol[df_vol['is_high_volatility']].copy()
        
        return high_vol_df, df_vol
    
    def calculate_dynamic_stop_loss(
        self,
        df: pd.DataFrame,
        multiplier: float = 2.0
    ) -> pd.Series:
        """
        Calculate dynamic stop-loss based on ATR
        
        Args:
            df: DataFrame with OHLC data
            multiplier: ATR multiplier for stop-loss
            
        Returns:
            Series with stop-loss distances
        """
        atr = self.calculate_atr(df)
        stop_loss = atr * multiplier
        return stop_loss
    
    def calculate_dynamic_take_profit(
        self,
        df: pd.DataFrame,
        multiplier: float = 3.0
    ) -> pd.Series:
        """
        Calculate dynamic take-profit based on ATR
        
        Args:
            df: DataFrame with OHLC data
            multiplier: ATR multiplier for take-profit
            
        Returns:
            Series with take-profit distances
        """
        atr = self.calculate_atr(df)
        take_profit = atr * multiplier
        return take_profit
    
    def get_position_size_multiplier(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate position size multiplier based on volatility
        Higher volatility = smaller position size
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Series with position size multipliers (0.5 to 1.5)
        """
        atr_pct = self.calculate_normalized_atr(df)
        
        # Inverse relationship: high volatility = smaller position
        # Normalize to 0.5-1.5 range
        avg_atr = atr_pct.rolling(100).mean()
        multiplier = 1.5 - (atr_pct / avg_atr)
        multiplier = multiplier.clip(0.5, 1.5)
        
        return multiplier
    
    def detect_volatility_breakout(
        self,
        df: pd.DataFrame,
        threshold_percentile: float = 0.8
    ) -> pd.Series:
        """
        Detect volatility breakouts (sudden increase in volatility)
        
        Args:
            df: DataFrame with OHLC data
            threshold_percentile: Percentile threshold for breakout
            
        Returns:
            Series with breakout flags
        """
        atr_pct = self.calculate_normalized_atr(df)
        
        # Calculate rolling percentile
        rolling_percentile = atr_pct.rolling(
            window=self.lookback_period
        ).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
        
        # Breakout when current volatility exceeds threshold
        breakout = rolling_percentile > threshold_percentile
        
        return breakout
    
    def analyze_volatility_trend(self, df: pd.DataFrame) -> Dict:
        """
        Analyze volatility trend (increasing, decreasing, stable)
        
        Args:
            df: DataFrame with OHLC data
            
        Returns:
            Dictionary with trend analysis
        """
        atr_pct = self.calculate_normalized_atr(df)
        
        # Calculate short and long term averages
        short_avg = atr_pct.rolling(20).mean().iloc[-1]
        long_avg = atr_pct.rolling(50).mean().iloc[-1]
        current = atr_pct.iloc[-1]
        
        # Determine trend
        if short_avg > long_avg * 1.1:
            trend = 'increasing'
        elif short_avg < long_avg * 0.9:
            trend = 'decreasing'
        else:
            trend = 'stable'
        
        # Calculate rate of change
        roc = ((short_avg - long_avg) / long_avg) * 100
        
        return {
            'trend': trend,
            'current_volatility': current,
            'short_term_avg': short_avg,
            'long_term_avg': long_avg,
            'rate_of_change': roc,
            'is_expanding': short_avg > long_avg,
            'is_contracting': short_avg < long_avg
        }


if __name__ == "__main__":
    # Example usage
    from data_fetcher import CryptoDataFetcher
    
    # Fetch data
    fetcher = CryptoDataFetcher()
    df = fetcher.fetch_data(symbol='BTC/USDT', days=7, interval='5m')
    
    if not df.empty:
        # Initialize analyzer
        analyzer = VolatilityAnalyzer(
            atr_period=14,
            volatility_threshold=0.02,
            lookback_period=100
        )
        
        # Get volatility statistics
        stats = analyzer.get_volatility_stats(df)
        print("\n=== Volatility Statistics ===")
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
        
        # Detect volatility regime
        df_with_regime = analyzer.detect_volatility_regime(df)
        print(f"\n=== Volatility Regime Distribution ===")
        print(df_with_regime['volatility_regime'].value_counts())
        
        # Filter high volatility periods
        high_vol_df, _ = analyzer.filter_high_volatility_periods(df)
        print(f"\nHigh volatility periods: {len(high_vol_df)} / {len(df)} ({len(high_vol_df)/len(df)*100:.1f}%)")
        
        # Analyze trend
        trend_analysis = analyzer.analyze_volatility_trend(df)
        print(f"\n=== Volatility Trend Analysis ===")
        for key, value in trend_analysis.items():
            if isinstance(value, (int, float)):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
