# app.py - Flask Web Application (robust fetcher, validation, suggestions, auto-fix)
from flask import Flask, render_template, request, jsonify
import pandas as pd
import pickle
import yfinance as yf
from datetime import datetime, timedelta
import numpy as np
import os
import re
import traceback

app = Flask(__name__)

# ---------------------------
# Helpers
# ---------------------------
def _to_scalar_float(val, default=0.0):
    try:
        if isinstance(val, (pd.Series, np.ndarray)):
            if hasattr(val, 'iloc'):
                v = val.iloc[0]
            else:
                v = val[0]
        else:
            v = val
        return float(v)
    except Exception:
        return float(default)


def load_model(path='models/random_forest_model.pkl'):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        return model_data
    except Exception:
        return None


# ---------------------------
# Ticker normalize/validate + suggestion/auto-fix
# ---------------------------
def normalize_candidate(symbol: str) -> str:
    """Return a cleaned-up candidate ticker (remove common prefixes/suffixes/spaces)."""
    s = (symbol or "").strip().upper()
    # remove prefixes like "NSE:", "BSE:", "EXCHANGE:" or "EX:"
    s = re.sub(r'^[A-Z]{1,6}:\s*', '', s)
    # remove common trailing exchange suffixes
    s = re.sub(r'\.NS$|\.BO$|\.BSE$|\.NSE$|\.LG$|\.L$|\.JK$|\.TO$|\.SA$|\.KS$|\.SG$', '', s)
    # remove whitespace and commas
    s = s.replace(' ', '').replace(',', '')
    return s

def validate_ticker(symbol: str):
    """
    Validate ticker string. Returns (is_valid, cleaned_symbol, message).
    - is_valid True means cleaned_symbol is acceptable to use directly.
    - is_valid False means cleaned_symbol is a suggested alternative; message explains why.
    """
    if not symbol or not symbol.strip():
        return False, None, "Please enter a stock ticker symbol."

    raw = symbol.strip()
    up = raw.upper()

    unsupported_prefixes = ("NSE:", "BSE:", "NASDAQ:", "NYSE:", "LSE:", "TSX:", "SGX:", "HKEX:", "FSE:")
    unsupported_suffixes = (".NS", ".BO", ".BSE", ".NSE", ".LG", ".L", ".TO", ".SA")

    # If it contains colon prefix e.g. "NSE:MTN"
    for pref in unsupported_prefixes:
        if up.startswith(pref):
            suggested = normalize_candidate(up)
            msg = (f"The ticker format '{raw}' is not supported by Yahoo Finance. "
                   f"Try using '{suggested}' instead (without the '{pref}' prefix).")
            return False, suggested, msg

    # If ends with a suffix like ".NS"
    for suf in unsupported_suffixes:
        if up.endswith(suf):
            suggested = normalize_candidate(up)
            msg = (f"The ticker format '{raw}' uses a suffix Yahoo may not accept. "
                   f"Try using '{suggested}' instead (without '{suf}').")
            return False, suggested, msg

    # sanitize and produce cleaned candidate
    cleaned = normalize_candidate(up)

    # Basic sanity checks
    if not any(c.isalnum() for c in cleaned):
        return False, None, f"Invalid ticker format: '{raw}'."

    # If cleaned differs from original, propose it (user-friendly suggestion)
    if cleaned != up:
        return False, cleaned, (f"Ticker normalized to '{cleaned}'. Use '{cleaned}' instead of '{raw}'.")

    # Looks valid
    return True, cleaned, "OK"


# ---------------------------
# Column-normalization & coercion helpers (improved)
# ---------------------------
def _flatten_multiindex_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = ['_'.join([str(i) for i in col if i is not None and str(i) != '']) for col in df.columns.values]
    return df

def _choose_best_column(columns, candidates_order):
    cols_lower = [c.lower() for c in columns]
    for pattern in candidates_order:
        for orig, low in zip(columns, cols_lower):
            if pattern in low:
                return orig
    return None

def _normalize_and_map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize and map columns to standard names: Open, High, Low, Close, Volume.
    Detects suffixed names like 'Close_AAPL', 'Adj Close_AAPL', 'AAPL Close', etc.
    """
    if df is None or df.empty:
        return df

    df = _flatten_multiindex_columns(df)
    original_cols = list(df.columns)

    close_patterns = ['adj close', 'adj_close', 'adjclose', 'close']
    open_patterns = ['open']
    high_patterns = ['high']
    low_patterns = ['low']
    volume_patterns = ['volume', 'vol']

    mapping = {}
    chosen_close = _choose_best_column(original_cols, close_patterns)
    chosen_open = _choose_best_column(original_cols, open_patterns)
    chosen_high = _choose_best_column(original_cols, high_patterns)
    chosen_low = _choose_best_column(original_cols, low_patterns)
    chosen_volume = _choose_best_column(original_cols, volume_patterns)

    if chosen_open: mapping[chosen_open] = 'Open'
    if chosen_high: mapping[chosen_high] = 'High'
    if chosen_low: mapping[chosen_low] = 'Low'
    if chosen_volume: mapping[chosen_volume] = 'Volume'
    if chosen_close: mapping[chosen_close] = 'Close'

    if not mapping:
        basic = {}
        for c in original_cols:
            low = c.lower()
            if 'open' in low and 'open_' not in low:
                basic[c] = 'Open'
            elif 'high' in low:
                basic[c] = 'High'
            elif 'low' in low:
                basic[c] = 'Low'
            elif 'adj close' in low or 'adj_close' in low or ('close' in low and 'close_' not in low):
                basic[c] = 'Close'
            elif 'volume' in low or low == 'vol':
                basic[c] = 'Volume'
        mapping = basic

    if mapping:
        df = df.rename(columns=mapping)
    return df


def _ensure_columns_are_1d_numeric(df: pd.DataFrame, cols=('Open','High','Low','Close','Volume')) -> pd.DataFrame:
    """
    Ensure that each required column is a 1-D numeric Series.
    - If a column is a DataFrame, try to pick the best sub-column or the first.
    - Use pd.to_numeric(..., errors='coerce') to force numeric dtype.
    """
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        val = df[col]
        if isinstance(val, pd.DataFrame):
            subcols = list(val.columns)
            chosen = None
            for candidate in ['Close', 'Adj Close', 'Adj_Close', 'close', 'adj close']:
                if candidate in subcols:
                    chosen = candidate
                    break
            if chosen is None:
                chosen = subcols[0]
            series = val[chosen]
            df[col] = pd.to_numeric(series.squeeze().values, errors='coerce')
        else:
            try:
                squeezed = pd.Series(val).squeeze()
                df[col] = pd.to_numeric(squeezed.values, errors='coerce')
            except Exception:
                try:
                    arr = np.asarray(val)
                    if arr.ndim == 0:
                        df[col] = pd.to_numeric(pd.Series([arr.item()]), errors='coerce')
                    else:
                        df[col] = pd.to_numeric(arr.ravel(), errors='coerce')
                except Exception:
                    pass
    return df


# ---------------------------
# Robust data fetcher (yfinance) with improved mapping + candidate fallback
# ---------------------------
def fetch_stock_data_with_fallback(symbol: str, days: int = 300) -> pd.DataFrame:
    """
    Improved fetcher:
    - Tries multiple yfinance methods (download auto_adjust True/False, Ticker.history)
    - If all return empty, it tries a list of candidate symbol variants (cleaned, stripped, common suffixes)
    - Returns the first non-empty DataFrame found (after normalization/coercion)
    - If none found, raises RuntimeError containing an attempts summary for debugging
    """
    original_symbol = (symbol or "").strip()
    symbol = original_symbol.upper().strip()
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    attempts_info = []  # collect tuples (candidate_symbol, method, rows or error)

    def _normalize_and_prepare(df):
        if isinstance(df, pd.DataFrame):
            df = _normalize_and_map_columns(df)
            df = _ensure_columns_are_1d_numeric(df)
        return df

    def _try_fetch(candidate, method_desc, fetch_fn):
        try:
            df = fetch_fn(candidate)
            df = _normalize_and_prepare(df)
            rows = len(df) if isinstance(df, pd.DataFrame) else 0
            attempts_info.append((candidate, method_desc, rows))
            if isinstance(df, pd.DataFrame) and rows > 0 and 'Close' in df.columns:
                return df
            return None
        except Exception as e:
            attempts_info.append((candidate, method_desc, f"error: {str(e)}"))
            return None

    # Primary candidate list (order matters)
    primary_candidates = [symbol]
    try:
        cleaned = normalize_candidate(symbol)
        if cleaned and cleaned not in primary_candidates:
            primary_candidates.append(cleaned)
    except Exception:
        pass

    # Add a few common variants to try
    suffixes_to_try = ['', '.LG', '.L', '.JO', '.NS', '.TO', '.SA', '.KS', '.SG']
    expanded_candidates = []
    for cand in list(primary_candidates):
        for suf in suffixes_to_try:
            candidate = cand + suf if suf and not cand.endswith(suf) else cand
            if candidate not in expanded_candidates:
                expanded_candidates.append(candidate)

    # Deduplicate preserving order
    candidates = []
    for c in expanded_candidates:
        if c not in candidates:
            candidates.append(c)

    # Try each candidate with three fetch methods
    for cand in candidates:
        # 1) yf.download auto_adjust=True
        df = _try_fetch(cand, 'download_auto_adjust',
                        lambda s: yf.download(s, start=start_date, end=end_date, progress=False, auto_adjust=True))
        if df is not None:
            return df

        # 2) yf.download auto_adjust=False
        df = _try_fetch(cand, 'download_no_adjust',
                        lambda s: yf.download(s, start=start_date, end=end_date, progress=False, auto_adjust=False))
        if df is not None:
            return df

        # 3) Ticker.history
        df = _try_fetch(cand, 'ticker_history', lambda s: yf.Ticker(s).history(period=f"{days}d", auto_adjust=False))
        if df is not None:
            return df

    # If we reach here, no candidate returned usable rows. Build helpful error message.
    lines = [f"Failed to fetch full OHLCV data for original symbol: {original_symbol}", "Attempts summary (candidate, method, rows/error):"]
    for info in attempts_info:
        lines.append(f" - {info[0]} | {info[1]} -> {info[2]}")
    lines.append(f"Candidates tried (in order): {candidates}")
    raise RuntimeError("\n".join(lines))


# ---------------------------
# Feature engineering
# ---------------------------
def calculate_rsi(prices, period=14):
    p = pd.to_numeric(pd.Series(prices).squeeze(), errors='coerce')
    delta = p.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def create_features_for_prediction(df):
    df = df.copy()

    # Flatten multiindex (if any)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ['_'.join([str(p) for p in col if p is not None and str(p) != '']) for col in df.columns.values]

    # If there's a 'Date' column and index not datetime, set it
    if not isinstance(df.index, pd.DatetimeIndex) and 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.set_index('Date')
        except Exception:
            pass

    # Normalize and coerce again to be safe
    df = _normalize_and_map_columns(df)
    df = _ensure_columns_are_1d_numeric(df, cols=['Open','High','Low','Close','Volume'])

    required_cols = {'Close', 'High', 'Low', 'Volume'}
    missing = required_cols - set(df.columns)
    if missing:
        cols_info = {c: str(type(df[c]).__name__) for c in df.columns}
        raise ValueError(f"Missing required columns after coercion: {missing}. Received columns: {list(df.columns)}; cols types: {cols_info}")

    # Ensure columns are 1-D numeric Series
    for c in required_cols:
        if getattr(df[c], 'ndim', 1) != 1:
            raise ValueError(f"Column {c} is not 1-D after coercion. type: {type(df[c])}, repr: {repr(df[c])}")

    # Compute features using 1-D Series
    close = pd.to_numeric(df['Close'].squeeze(), errors='coerce')
    high = pd.to_numeric(df['High'].squeeze(), errors='coerce')
    low = pd.to_numeric(df['Low'].squeeze(), errors='coerce')
    vol = pd.to_numeric(df['Volume'].squeeze(), errors='coerce')

    df['SMA_5'] = close.rolling(window=5).mean()
    df['SMA_10'] = close.rolling(window=10).mean()
    df['SMA_20'] = close.rolling(window=20).mean()
    df['SMA_50'] = close.rolling(window=50).mean()

    df['EMA_12'] = close.ewm(span=12, adjust=False).mean()
    df['EMA_26'] = close.ewm(span=26, adjust=False).mean()
    df['MACD'] = df['EMA_12'] - df['EMA_26']

    df['RSI'] = calculate_rsi(close, period=14)

    df['Price_Change'] = close.pct_change() * 100
    df['Price_Change_2d'] = close.pct_change(periods=2) * 100
    df['Volume_Change'] = vol.pct_change() * 100

    df['High_Low_Diff'] = high - low
    df['High_Low_Pct'] = np.where(low != 0, ((high - low) / low) * 100, 0.0)

    bb_middle = close.rolling(window=20).mean()
    bb_std = close.rolling(window=20).std()
    df['BB_Middle'] = bb_middle
    df['BB_Upper'] = bb_middle + (bb_std * 2)
    df['BB_Lower'] = bb_middle - (bb_std * 2)

    df['Momentum'] = close - close.shift(10)

    df = df.dropna()
    return df


# ---------------------------
# Routes
# ---------------------------
@app.route('/')
def home():
    model_data = load_model()
    if model_data is None:
        return render_template('index.html', accuracy=0.0, features=[])
    raw_acc = model_data.get('test_accuracy', 0)
    accuracy = round(_to_scalar_float(raw_acc) * 100, 2)
    features = model_data.get('selected_features', [])
    if isinstance(features, (pd.Series, np.ndarray)):
        features = list(features.tolist())
    elif features is None:
        features = []
    return render_template('index.html', accuracy=accuracy, features=features)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        raw_symbol = request.form.get('stock_symbol') or request.form.get('ticker') or ''
        auto_fix = str(request.form.get('auto_fix', 'false')).lower() in ('1', 'true', 'yes')

        is_valid, suggested_symbol, msg = validate_ticker(raw_symbol)
        used_suggestion = False

        if not is_valid:
            if auto_fix and suggested_symbol:
                # try automatically with suggested symbol
                stock_symbol = suggested_symbol
                used_suggestion = True
            else:
                resp = {'error': msg}
                if suggested_symbol:
                    resp['suggested_symbol'] = suggested_symbol
                return jsonify(resp), 400
        else:
            stock_symbol = suggested_symbol  # cleaned valid symbol

        # Load model
        model_data = load_model()
        if model_data is None:
            return jsonify({'error': 'Model not found. Train and save the model first.'}), 500

        model = model_data.get('model')
        selected_features = model_data.get('selected_features', [])
        if isinstance(selected_features, (pd.Series, np.ndarray)):
            selected_features = list(selected_features.tolist())

        if model is None:
            return jsonify({'error': 'Model object missing in model_data'}), 500
        if not selected_features:
            return jsonify({'error': 'No selected features available in model_data'}), 500

        # Fetch stock data (may raise RuntimeError with helpful diagnostics)
        try:
            stock_data = fetch_stock_data_with_fallback(stock_symbol, days=300)
        except Exception:
            # When yfinance can't provide historical rows for any variant, return user-friendly message
            resp = {'error': 'Model does not have data of this Stock please try another'}
            # include suggestion if available
            if suggested_symbol:
                resp['suggested_symbol'] = suggested_symbol
            return jsonify(resp), 400

        if stock_data is None or stock_data.empty:
            # same friendly message when dataframe is empty
            resp = {'error': 'Model does not have data of this Stock please try another'}
            if suggested_symbol:
                resp['suggested_symbol'] = suggested_symbol
            return jsonify(resp), 400

        # Create features
        try:
            stock_data = create_features_for_prediction(stock_data)
        except Exception as ex:
            cols_received = list(stock_data.columns) if isinstance(stock_data, pd.DataFrame) else None
            return jsonify({'error': f'Error creating features: {str(ex)}', 'cols_received': cols_received}), 400

        if stock_data.empty:
            return jsonify({'error': 'Not enough data to compute technical indicators.'}), 400

        # Validate selected features presence
        missing = [f for f in selected_features if f not in stock_data.columns]
        if missing:
            return jsonify({'error': f'Selected features missing from computed data: {missing}', 'available_columns': list(stock_data.columns)}), 400

        # Prepare prediction data
        latest_data = stock_data[selected_features].iloc[-1]
        X_pred = latest_data.values.reshape(1, -1)

        try:
            prediction = int(model.predict(X_pred)[0])
        except Exception as e:
            return jsonify({'error': f'Error during model.predict: {str(e)}', 'traceback': traceback.format_exc()}), 500

        # Compute confidence
        confidence = "N/A"
        if hasattr(model, 'predict_proba'):
            try:
                probs = model.predict_proba(X_pred)[0]
                confidence = f"{max(probs) * 100:.1f}%"
            except Exception:
                confidence = "N/A"

        # Price info
        current_price = float(stock_data['Close'].iloc[-1])
        previous_close = float(stock_data['Close'].iloc[-2]) if len(stock_data) >= 2 else current_price
        price_change = ((current_price - previous_close) / previous_close) * 100 if previous_close != 0 else 0.0

        result = {
            'symbol': stock_symbol,
            'prediction': 'UP ⬆️' if prediction == 1 else 'DOWN ⬇️',
            'confidence': confidence,
            'current_price': f"${current_price:.2f}",
            'price_change': f"{price_change:+.2f}%",
            'date': stock_data.index[-1].strftime('%Y-%m-%d') if hasattr(stock_data.index, 'strftime') else str(stock_data.index[-1]),
            'features_used': selected_features
        }

        # If we auto-fixed the symbol, add a note
        if used_suggestion:
            result['note'] = f"Used suggested symbol '{suggested_symbol}' for fetch (original input: '{raw_symbol}')."

        return jsonify(result), 200

    except Exception as e:
        tb = traceback.format_exc()
        return jsonify({'error': str(e), 'traceback': tb}), 500


@app.route('/model-info')
def model_info():
    model_data = load_model()
    if model_data is None:
        return "Model not found"
    accuracy_value = _to_scalar_float(model_data.get('test_accuracy', 0)) * 100
    accuracy_str = f"{accuracy_value:.2f}%"
    features = model_data.get('selected_features', [])
    if isinstance(features, (pd.Series, np.ndarray)):
        features = list(features.tolist())
    feature_importance = model_data.get('feature_importance', pd.DataFrame())
    try:
        if isinstance(feature_importance, pd.DataFrame):
            fi_records = feature_importance.to_dict('records')
        else:
            fi_records = feature_importance
    except Exception:
        fi_records = []
    info = {'accuracy': accuracy_str, 'features': features, 'feature_importance': fi_records}
    try:
        return render_template('model_info.html', info=info)
    except Exception:
        return jsonify(info)


# ---------------------------
# CLI startup
# ---------------------------
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("STARTING FLASK APPLICATION")
    print("=" * 60)
    print("\nLoading model...")

    model_data = load_model()
    if model_data:
        print("Model loaded successfully!")
        try:
            test_acc = _to_scalar_float(model_data.get('test_accuracy', 0)) * 100
            print(f"Test accuracy: {test_acc:.2f}%")
        except Exception:
            pass
        features = model_data.get('selected_features', [])
        if isinstance(features, (pd.Series, np.ndarray)):
            features = list(features.tolist())
        print(f"Features used: {len(features)}")
    else:
        print("Warning: Model not found. Train model first and save to 'models/random_forest_model.pkl'")

    print("\n" + "=" * 60)
    print("SERVER STARTING...")
    print("=" * 60)
    print("\nOpen your browser and go to:")
    print("   http://127.0.0.1:5000")
    print("\nPress CTRL+C to stop the server")
    print("=" * 60 + "\n")

    app.run(debug=True, port=5000)
