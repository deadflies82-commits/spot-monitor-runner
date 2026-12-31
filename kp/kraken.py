import os, time, json, hmac, hashlib, base64, threading, urllib.request, urllib.parse

API = 'https://api.kraken.com'
READ_ONLY = {'Balance', 'BalanceEx', 'OpenOrders', 'ClosedOrders', 'QueryOrders', 'TradeBalance'}
WRITE = {'AddOrder', 'CancelOrder'}


class KrakenError(Exception):
    pass


def http_json(url, tries=4, timeout=30):
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 kp'}), timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (400, 404): return None
            time.sleep(2 * (i + 1))
        except Exception as e:
            last = e; time.sleep(2 * (i + 1))
    return None


class Kraken:
    def __init__(self, live=False):
        self.live = live
        self._lock = threading.Lock(); self._nonce = 0; self._pub_last = 0.0

    def public(self, method, **params):
        q = urllib.parse.urlencode(params)
        url = f'{API}/0/public/{method}' + (f'?{q}' if q else '')
        for i in range(5):
            w = self._pub_last + 0.6 - time.time()
            if w > 0: time.sleep(w)
            self._pub_last = time.time()
            j = http_json(url)
            if j and not j.get('error'): return j['result']
            err = j.get('error') if j else ['network']
            if any('Unknown asset' in e for e in err): raise KrakenError(str(err))
            time.sleep(3 * (i + 1))
        raise KrakenError(f'{method}: {err}')

    def private(self, method, **params):
        if method not in READ_ONLY:
            if method not in WRITE: raise KrakenError(f'blocked method {method}')
            validate = method == 'AddOrder' and params.get('validate') == 'true'
            if not self.live and not validate:
                raise KrakenError(f'{method} refused: not in LIVE mode')
        key = os.environ['KRAKEN_API_KEY']; sec = os.environ['KRAKEN_API_SECRET']
        path = f'/0/private/{method}'
        with self._lock:
            n = max(int(time.time() * 1e6), self._nonce + 1); self._nonce = n
            data = dict(params); data['nonce'] = str(n)
            body = urllib.parse.urlencode(data)
            msg = path.encode() + hashlib.sha256((str(n) + body).encode()).digest()
            sig = base64.b64encode(hmac.new(base64.b64decode(sec), msg, hashlib.sha512).digest()).decode()
            req = urllib.request.Request(API + path, data=body.encode(), headers={
                'API-Key': key, 'API-Sign': sig, 'Content-Type': 'application/x-www-form-urlencoded', 'User-Agent': 'kp'})
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.load(r)
        if j.get('error'): raise KrakenError(f'{method}: {j["error"]}')
        return j['result']

    def ohlc(self, pair, interval):
        res = self.public('OHLC', pair=pair, interval=interval)
        k = [x for x in res if x != 'last'][0]
        return res[k]
