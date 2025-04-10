import sys
import requests
import time
import hmac
import hashlib
import math
import ccxt

EXCHANGE_ID = 'binance'
API_KEY = 'ZLfcKnw5jPoSDRcR5GtsXJFG8Ei6Kk4F26q1z95lQkGVT6Op4lYwkmLN4BU9u7Od'
SECRET_KEY = 'jcimHrjrTBeNdD5h4HmGKhlpuMyCfSAXVTyAW0w7LYI9c0k14p2mxoyizwFz05OM'

BASE_URL = 'https://api.binance.com'

MARGIN = 5
exchange = getattr(ccxt, EXCHANGE_ID)({
    'apiKey': API_KEY,
    'secret': SECRET_KEY,
    'enableRateLimit': True,
    'options': {
        'defaultType': 'spot',  # Set to futures trading
    }
})




def sign_request(query_string):
    return hmac.new(SECRET_KEY.encode(), query_string.encode(), hashlib.sha256).hexdigest()


def readFilePos (file_path):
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
    return result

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


def get_balance_tokens():
    _exchange = exchange.fetch_balance()
    return [
        {
            'asset': symbol,
            'free': float(amount)
        }
        for symbol, amount in _exchange['free'].items()
        if float(amount) > 0
    ]
# def cal_new_token(total_trade = 50, pos):


if __name__ == '__main__':
    # Lấy thông tin position từ alpha để trade
    # file_path = sys.argv[1]
    # pos = readFilePos(file_path)
    # for item in pos:
    #     order = {
    #         'symbol': item['symbol'],
    #         'quantity': item['value'],
    #     }
    #     trade(order)

    balance_tokens = get_balance_tokens()
    print("Tài khoản hiện tại:", balance_tokens)

