import requests
import time
import hmac
import hashlib

API_KEY = ''
SECRET_KEY = ''

BASE_URL = 'https://api.binance.com'

MARGIN = 5


def get_account_info():
    endpoint = '/sapi/v1/margin/account'
    timestamp = int(time.time() * 1000)
    query_string = f'timestamp={timestamp}'
    
    signature = hmac.new(SECRET_KEY.encode(), query_string.encode(), hashlib.sha256).hexdigest()
    headers = {
        'X-MBX-APIKEY': API_KEY
    }

    url = f"{BASE_URL}{endpoint}?{query_string}&signature={signature}"
    response = requests.get(url, headers=headers)
    return response.json()


def sign_request(query_string):
    return hmac.new(SECRET_KEY.encode(), query_string.encode(), hashlib.sha256).hexdigest()


def readFilePos ():
    # Read the file and return a list of lines
    with open("trades.txt", "r") as f:
        lines = f.readlines()
    return lines

def trade (order):
    try:
        raw_quantity = order['quantity']
        quantity = abs(raw_quantity)  # trị tuyệt đối
        symbol = order['symbol']
        timestamp = int(time.time() * 1000)

        # Xác định BUY hoặc SELL
        side = 'BUY' if raw_quantity > 0 else 'SELL'

        params = {
            'symbol': symbol,
            'side': side,
            'type':  order.get('type', 'MARKET'),
            'quantity': quantity,
            'timestamp': timestamp
        }

        query_string = '&'.join([f"{k}={v}" for k, v in params.items()])
        signature = sign_request(query_string)
        params['signature'] = signature
        
        headers = {
            'X-MBX-APIKEY': API_KEY
        }

        response = requests.post(f"{BASE_URL}/api/v3/order", headers=headers, params=params)
        print(f"create order {symbol} success", response.status_code, response.text)
    except Exception as e:
        print(f"❌ Lỗi khi tạo order {order.get('symbol', '')}:", e)


def get_balance_tokens(account_info):
    return [
        {
            'asset': balance['asset'],
            'free': float(balance['free']),
            'locked': float(balance['locked'])
        }
        for balance in account_info.get('userAssets', [])
        if float(balance['free']) > 0 or float(balance['locked']) > 0
    ]

account_info = get_account_info()
balance_tokens = get_balance_tokens(account_info)