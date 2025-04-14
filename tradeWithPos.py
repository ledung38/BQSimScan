import sys
import requests
import time
import hmac
import hashlib
import math
import ccxt

import BUtils

EXCHANGE_ID = 'binance'
API_KEY = 'ZLfcKnw5jPoSDRcR5GtsXJFG8Ei6Kk4F26q1z95lQkGVT6Op4lYwkmLN4BU9u7Od'
SECRET_KEY = 'jcimHrjrTBeNdD5h4HmGKhlpuMyCfSAXVTyAW0w7LYI9c0k14p2mxoyizwFz05OM'

BASE_URL = 'https://api.binance.com'
TOTAL_TRADE = 15  # Tổng số lượng trade tối đa

STOP_LOSS = 0.05
LEVERAGE = None
exchange = getattr(ccxt, EXCHANGE_ID)({
    'apiKey': API_KEY,
    'secret': SECRET_KEY,
    'enableRateLimit': True,
    'options': {
        'defaultType': 'future',  # Set to futures trading
    }
})




def sign_request(query_string):
    return hmac.new(SECRET_KEY.encode(), query_string.encode(), hashlib.sha256).hexdigest()

# Đọc file pos từ alpha lấy ra symbol và % 
def readFilePos (global_data):
    file_path = sys.argv[1]
    # Read the file and return a list of lines
    with open(file_path, "r") as f:
        lines = f.readlines()
    # Bỏ dấu phẩy cuối nếu có
    line = lines[-1].strip().rstrip(',')
    # Tách các phần bởi dấu phẩy
    parts = line.split(',')
    # Bỏ phần đầu là ngày (nếu cần)
    data_parts = parts[1:]
    result = []
    for item in data_parts:
        if '=' in item:
            symbol, value = item.split('=')
            _value = float(value) / 1000000
            if float(value) > 0:
                rounded = math.floor(_value * 100) / 100
            else:
                rounded = math.ceil(_value * 100) / 100

            result.append({'symbol': symbol, 'value': rounded})
    global_data["pos"] = result

# Lất giá hiện tại của symbol
def get_market_price(symbol):
    ticker = exchange.fetch_ticker(symbol)
    return ticker['last']

# Lấy limit và precision binacne cho từng symbol
def get_symbol_filters(symbol):
    formatted_symbol = symbol.replace('USDT', '/USDT')
    market = exchange.load_markets()[formatted_symbol]
    lot_size = market['limits']['amount']
    precision = market['precision']['amount']
    return lot_size, int(precision)

# Lọc orders theo limit và precision binacne
def round_quantity(symbol, quantity):
    _, precision = get_symbol_filters(symbol)
    return round(quantity, precision)

def format_symbol(symbol):
    if symbol.endswith("USDT"):
        return symbol.replace("USDT", "/USDT")
    return symbol

# lấy số dư hiện tại của ví
def get_balance_tokens(global_data):
    current_balance = []
    balance = exchange.fetch_balance()
    for position in balance['info']['positions']:
        symbol = position['symbol']
        positionAmt = float(position['positionAmt'])
        if positionAmt != 0:
            current_balance.append({
                'symbol': symbol,
                'quantity': positionAmt
            })
    global_data['current_balance'] = current_balance

# Tính quantity theo market_price, total_trade, pos
def cal_trade_quantities(global_data, total_trade = TOTAL_TRADE ):
    results = []
    for item in global_data["pos"]:
        symbol = item['symbol']
        value = item['value']
        market_price = get_market_price(symbol)
        # Tính toán số lượng giao dịch cho mỗi mã
        money  = value * total_trade
        quantity = money / market_price
        results.append({
            'symbol': symbol,
            'money': abs(round(money, 4)),
            'price': round(market_price, 4),
            'quantity': quantity

        })
    global_data["symbols_new_qty"]= results


def cal_change_orders(global_data):
    orders_change = []
    for item in global_data['symbols_new_qty']:
        symbol = item['symbol']
    
        current_balance = next(
            (b for b in global_data['current_balance'] if b['symbol'] == symbol),
            None  
        )

        change = item['quantity'] - current_balance['quantity'] if current_balance else item['quantity']

        if change != 0: 
            orders_change.append({
                'symbol': symbol,
                'quantity': change,
                'current_balance': current_balance['quantity'] if current_balance else 0,
                'new_quantity': item['quantity'],
                'money':item['money'],
                'price': item['price']
            })
    global_data['orders_change'] = orders_change

def create_order(global_data, type = 'LIMIT',  margin_mode='isolated', leverage=LEVERAGE):
    for item in global_data['orders_change']:
        try:
            raw_quantity = item['quantity']
            symbol_raw = item['symbol']
            symbol = format_symbol(symbol_raw)
            quantity = abs(round_quantity(item['symbol'], raw_quantity))
            side = 'BUY' if raw_quantity > 0 else 'SELL'
            stopLossSide = 'SELL' if side == 'BUY' else 'BUY'
            price = item['price']
            
            if leverage and margin_mode == 'isolated':
                exchange.set_leverage(leverage, symbol)

            if side == 'BUY':
                stop_price = round(price * (1 - STOP_LOSS), 6)
                exchange.create_order(
                    symbol=symbol,
                    type=type,
                    side=side,
                    amount=quantity,
                    price=price,
                )
                exchange.create_order(
                    symbol=symbol,
                    type='STOP_MARKET',
                    side=stopLossSide,
                    amount=quantity,
                    params = {
                        'stopPrice': stop_price,
                        'timeInForce': 'GTC',
                        'marginMode': margin_mode,
                    }
                )
            else:
                stop_price = round(price * (1 + STOP_LOSS), 6)
                exchange.create_order(
                    symbol=symbol,
                    type=type,
                    side=side,
                    amount=quantity,
                    price=price,
                )
                exchange.create_order(
                    symbol=symbol,
                    type='STOP_MARKET',
                    side=stopLossSide,
                    amount=quantity,
                    price=stop_price,
                     params = {
                        'stopPrice': stop_price,
                        'timeInForce': 'GTC',
                        'marginMode': margin_mode,
                    }
                )
            print(f"[ORDER SUCCESS] {side} {quantity} {symbol} @ {price} (stop: {stop_price}) [Margin: {margin_mode}]")
        except Exception as e:
            print(f"[ORDER ERROR] {symbol_raw} | {type} {side}: {e}")

if __name__ == '__main__':
    # Lấy thông tin position từ alpha để trade
    global_data = BUtils.BDict() # all global data, variable, constants, ... 
    # Get pos
    readFilePos(global_data)

    # new quantity trade
    cal_trade_quantities(global_data, TOTAL_TRADE)

    # get current banlance
    get_balance_tokens(global_data)

    cal_change_orders(global_data)
    # print("Tài khoản hiện tại:", balance_tokens)

    create_order(global_data)


