# create_features.py - Add technical indicators to stock data

import pandas as pd
import numpy as np

def calculate_rsi(prices, period=14):
    """
    Calculate Relative Strength Index (RSI)
    RSI tells us if stock is overbought (>70) or oversold (<30)
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def create_features(csv_file):
    """
    Takes raw stock data and adds technical indicators
    
    csv_file: Path to your CSV file (e.g., 'data/AAPL_data.csv')
    """
    
    print("Loading data...")
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    
    print(f"Loaded {len(df)} rows of data")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    
    # --- SIMPLE MOVING AVERAGES (SMA) ---
    # Average price over different time periods
    print("Creating Simple Moving Averages...")
    df['SMA_5'] = df['Close'].rolling(window=5).mean()
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # --- EXPONENTIAL MOVING AVERAGES (EMA) ---
    # Like SMA but gives more weight to recent prices
    print("Creating Exponential Moving Averages...")
    df['EMA_12'] = df['Close'].ewm(span=12, adjust=False).mean()
    df['EMA_26'] = df['Close'].ewm(span=26, adjust=False).mean()
    
    # --- MACD (Moving Average Convergence Divergence) ---
    # Shows momentum and trend
    print("Creating MACD...")
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    
    # --- RSI (Relative Strength Index) ---
    # Measures if stock is overbought or oversold
    print("Creating RSI...")
    df['RSI'] = calculate_rsi(df['Close'], period=14)
    
    # --- PRICE CHANGES ---
    # How much price changed from previous day
    print("Creating price change features...")
    df['Price_Change'] = df['Close'].pct_change() * 100  # Percentage change
    df['Price_Change_2d'] = df['Close'].pct_change(periods=2) * 100
    
    # --- VOLUME CHANGES ---
    # How much trading volume changed
    print("Creating volume features...")
    df['Volume_Change'] = df['Volume'].pct_change() * 100
    
    # --- HIGH-LOW DIFFERENCE ---
    # Daily price range
    print("Creating range features...")
    df['High_Low_Diff'] = df['High'] - df['Low']
    df['High_Low_Pct'] = ((df['High'] - df['Low']) / df['Low']) * 100
    
    # --- BOLLINGER BANDS ---
    # Shows if price is high or low compared to recent prices
    print("Creating Bollinger Bands...")
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (bb_std * 2)
    df['BB_Lower'] = df['BB_Middle'] - (bb_std * 2)
    
    # --- MOMENTUM ---
    # Rate of price change
    print("Creating momentum...")
    df['Momentum'] = df['Close'] - df['Close'].shift(10)
    
    # --- TARGET VARIABLE ---
    # This is what we want to predict
    # 1 = Price will go UP tomorrow
    # 0 = Price will go DOWN tomorrow
    print("Creating target variable...")
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Remove rows with NaN values (first 50 rows will have NaN due to rolling calculations)
    print("Cleaning data...")
    df_clean = df.dropna()
    
    print(f"\nFinal dataset: {len(df_clean)} rows")
    print(f"Features created: {len(df_clean.columns)} columns")
    
    # Save to new CSV
    output_file = csv_file.replace('.csv', '_with_features.csv')
    df_clean.to_csv(output_file)
    print(f"\nSaved processed data to: {output_file}")
    
    # Show some statistics
    print("\n--- STATISTICS ---")
    print(f"Days price went UP: {df_clean['Target'].sum()}")
    print(f"Days price went DOWN: {len(df_clean) - df_clean['Target'].sum()}")
    print(f"Percentage UP days: {(df_clean['Target'].sum() / len(df_clean)) * 100:.2f}%")
    
    # Show first few rows
    print("\n--- SAMPLE DATA (first 5 rows) ---")
    print(df_clean[['Close', 'SMA_10', 'RSI', 'MACD', 'Target']].head())
    
    return df_clean

# Run the function
if __name__ == "__main__":
    # Process the data
    df = create_features('data/AAPL_data.csv')
    
    print("\n✅ SUCCESS! Your data is ready for machine learning!")
    print("\nNext step: We'll build the Genetic Algorithm to select best features")