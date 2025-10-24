import yfinance as yf
import pandas as pd

def get_stock_data(symbol, years=5):
    """
    Gets stock data from Yahoo Finance
    
    symbol: Stock name like 'AAPL' or 'GOOGL'
    years: How many years of data (default 5)
    """
    
    print(f"Getting data for {symbol}...")
    
    # Download data
    stock = yf.Ticker(symbol)
    data = stock.history(period=f"{years}y")
    
    # Show what we got
    print(f"Downloaded {len(data)} days of data")
    print("First few rows:")
    print(data.head())
    
    # Save to CSV file
    filename = f"data/{symbol}_data.csv"
    data.to_csv(filename)
    print(f"Saved to {filename}")
    
    return data

# Test it!
if __name__ == "__main__":
    # Get Apple stock data
    get_stock_data("AAPL", years=5)
  
  