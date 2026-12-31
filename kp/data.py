import os, time, pickle, json, logging, urllib.parse, gc, zlib, lzma, ctypes
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from .kraken import http_json, KrakenError
from . import signals as S

log = logging.getLogger('kp')
DAY = S.DAY
QUOTE_PREF = ['USD', 'USDT', 'USDC', 'EUR', 'XBT', 'BTC', 'ETH']
ALIAS = {'XBT': 'BTC', 'XDG': 'DOGE'}


def trim():
    """Return freed heap memory to the OS."""
    gc.collect()
    try: ctypes.CDLL('libc.so.6').malloc_trim(0)
    except Exception: pass


def universe(ap):
    """One pair per base asset across ALL online Kraken spot pairs. Prefer USD, USDT, USDC, EUR..."""
    by = {}
    for p, v in ap.items():
        if v.get('status', 'online') != 'online' or 'wsname' not in v: continue
        by.setdefault(v['base'], []).append((p, v))
    out = {}
    for base, lst in by.items():
        def rank(x):
            q = x[1]['wsname'].split('/')[1]
            return (QUOTE_PREF.index(q) if q in QUOTE_PREF else 99, x[0])
        p, v = sorted(lst, key=rank)[0]
        b, q = v['wsname'].split('/')
        out[p] = dict(pair=p, base=base, quote=v['quote'], bsym=ALIAS.get(b, b).upper(), qsym=q, info=v)
    return out


def rows_to_arr(rows, step, now=None):
    """Kraken OHLC rows -> closed bars (t,o,h,l,c,dollar_vol,nan)."""
    now = now or time.time()
    if not rows: return None
    a = np.array([[float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])] for x in rows])
    a = a[a[:, 0] + step <= now]
    if len(a) == 0: return None
    out = np.c_[a[:, :5], a[:, 5] * a[:, 4], np.full(len(a), np.nan)]
    return out


def fetch_many(k, pairs, interval, workers=4, now=None, sink=None):
    """Fetch OHLC and convert to arrays inside the worker so raw JSON is never held for the whole universe.
    sink(pair, arr_or_None) is called per successful pair. Returns the list of pairs that failed."""
    now = now or time.time(); step = interval * 60
    def one(p):
        url = f'https://api.kraken.com/0/public/OHLC?pair={urllib.parse.quote(p)}&interval={interval}'
        for i in range(4):
            j = http_json(url, tries=2)
            if j and not j.get('error'):
                r = j['result']; key = [x for x in r if x != 'last'][0]
                return p, True, rows_to_arr(r[key], step, now)
            time.sleep(2 * (i + 1))
        return p, False, None
    miss = []
    pairs = list(pairs)
    with ThreadPoolExecutor(workers) as ex:
        for i in range(0, len(pairs), 32):
            for p, ok, a in ex.map(one, pairs[i:i + 32]):
                if ok: sink(p, a)
                else: miss.append(p)
    return miss


class Candles:
    """Disk-backed candle store for one interval. Holds only an index in RAM; values stay float64."""
    def __init__(self, root, interval):
        self.dir = os.path.join(root, str(interval)); os.makedirs(self.dir, exist_ok=True)
        self.idx = {}
        self.ip = os.path.join(self.dir, 'index.json')
        try:
            with open(self.ip) as f: self.idx = json.load(f)
        except Exception: self.idx = {}

    def _f(self, p): return os.path.join(self.dir, urllib.parse.quote(p, safe='') + '.bin')

    def fresh(self, p, want):
        e = self.idx.get(p); return bool(e) and e[0] >= want

    def put(self, p, want, a):
        if a is None:
            self.idx[p] = [want, 0]; return
        tmp = self._f(p) + '.tmp'
        with open(tmp, 'wb') as f: f.write(np.ascontiguousarray(a[:, :6], dtype=np.float64).tobytes())
        os.replace(tmp, self._f(p))
        self.idx[p] = [want, len(a)]

    def get(self, p, default=None):
        e = self.idx.get(p)
        if not e: return default
        if e[1] == 0: return None
        try:
            b = np.fromfile(self._f(p), dtype=np.float64).reshape(-1, 6)
        except Exception:
            self.idx.pop(p, None); return default
        out = np.empty((len(b), 7)); out[:, :6] = b; out[:, 6] = np.nan
        return out

    def save(self):
        tmp = self.ip + '.tmp'
        with open(tmp, 'w') as f: json.dump(self.idx, f)
        os.replace(tmp, self.ip)


class CandleView:
    """Read-only mapping of pairs whose candles are fresh for this bar."""
    def __init__(self, store, want, pairs):
        self.s = store; self.want = want; self.pairs = set(pairs)
    def get(self, p, default=None):
        if p not in self.pairs or not self.s.fresh(p, self.want): return default
        return self.s.get(p, default)


def cmc_list():
    out = []
    for start in (1, 2501):
        j = http_json(f'https://api.coinmarketcap.com/data-api/v3/cryptocurrency/listing?start={start}&limit=2500&sortBy=market_cap&sortType=desc&convert=USD&cryptoType=all&tagType=all&audited=false&aux=tags,date_added', timeout=60)
        if j and j.get('data'):
            for x in j['data'].get('cryptoCurrencyList', []):
                q = (x.get('quotes') or [{}])[0]
                out.append(dict(id=x['id'], symbol=x['symbol'], name=x.get('name'), tags=x.get('tags'),
                                dateAdded=x.get('dateAdded'), quotes=[dict(price=q.get('price'))]))
        del j
    return out


def cmc_hist(cid, days=40):
    e = int(time.time())
    j = http_json(f'https://api.coinmarketcap.com/data-api/v3.1/cryptocurrency/historical?id={cid}&convertId=2781&timeStart={e-days*DAY}&timeEnd={e}&interval=1d')
    if not j or not j.get('data') or not j['data'].get('quotes'): return {}
    d = {}
    for q in j['data']['quotes']:
        v = q['quote']; t = int(pd.Timestamp(q['timeOpen']).timestamp())
        d[t - t % DAY] = (v.get('close'), v.get('volume'), v.get('marketCap'))
    return d


def binance_daily(sym, limit=40):
    j = http_json(f'https://data-api.binance.vision/api/v3/klines?symbol={urllib.parse.quote(sym)}&interval=1d&limit={limit}')
    if not j: return {}
    return {int(r[0] // 1000): (float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])) for r in j}


def coinbase_daily(pid):
    j = http_json(f'https://api.exchange.coinbase.com/products/{pid}/candles?granularity=86400')
    if not j or not isinstance(j, list): return {}
    return {int(r[0]): (float(r[3]), float(r[2]), float(r[1]), float(r[4]), float(r[5]) * float(r[4])) for r in j}


def load_daily(src):
    """Load daily history from a pickle or the portable .npz.xz seed."""
    if src.endswith('.npz.xz'):
        import tempfile, shutil
        with tempfile.TemporaryFile() as t:
            with lzma.open(src, 'rb') as f: shutil.copyfileobj(f, t, 1 << 20)
            t.seek(0)
            z = np.load(t)
            meta = json.loads(z['meta'].tobytes().decode())
            cols = {a: z[a] for a in ('o', 'vol', 'exv', 'kv', 'mc')}
            z.close()
        out = {}; i = 0
        for m in meta:
            k = m.pop('key'); n = m.pop('n')
            for a, v in cols.items(): m[a] = v[i:i + n]
            i += n; out[k] = m
        return out
    with open(src, 'rb') as f: return pickle.load(f)


class Daily:
    """Per-coin daily history in the research universe's format, refreshed once per UTC day."""
    def __init__(self, path, seed):
        self.path = path
        src = path if os.path.exists(path) else (seed if seed and os.path.exists(seed) else None)
        self.c = load_daily(src) if src else {}
        self.by_pair = {v['pair']: k for k, v in self.c.items()}
        self.feats = {}
        self.btc = {}

    def save(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'wb') as f: pickle.dump(self.c, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)

    def refresh(self, uni, kdaily, now=None):
        now = now or time.time()
        last = int(now // DAY) * DAY - DAY
        L = cmc_list()
        byid = {x['id']: x for x in L}
        bysym = {}
        for x in L: bysym.setdefault(x['symbol'].upper(), []).append(x)
        log.info('daily refresh: CMC list %d coins', len(L))
        bmap, cmap = {}, {}
        if any(p not in self.by_pair for p in uni):
            binfo = http_json('https://data-api.binance.vision/api/v3/exchangeInfo?permissions=SPOT&showPermissionSets=false&symbolStatus=TRADING', timeout=60) or {}
            bmap = {s['baseAsset'].upper(): s['symbol'] for s in binfo.get('symbols', []) if s['quoteAsset'] == 'USDT' and s['status'] == 'TRADING'}
            del binfo
            cinfo = http_json('https://api.exchange.coinbase.com/products') or []
            cmap = {p['base_currency'].upper(): p['id'] for p in cinfo if isinstance(p, dict) and p.get('quote_currency') == 'USD' and p.get('status') == 'online'}
            del cinfo

        jobs = []
        for p, u in uni.items():
            a = kdaily.get(p)
            if a is None or len(a) == 0: continue
            key = self.by_pair.get(p)
            if key is None:
                px = a[-1, 4]; cid = None; meta = {}
                if u['qsym'] in ('USD', 'USDT', 'USDC'):
                    for x in bysym.get(u['bsym'], []):
                        q = x['quotes'][0].get('price')
                        if q and 0.8 < px / q < 1.25: cid = x['id']; meta = x; break
                nz = np.where(a[:, 5] > 0)[0]
                if len(nz) == 0: continue
                a0 = a[nz[0]:]
                key = u['bsym'] if u['bsym'] not in self.c else u['bsym'] + '@' + p
                self.c[key] = dict(sym=u['bsym'], pair=p, cid=cid, name=meta.get('name', u['bsym']), tags=meta.get('tags') or [],
                                   added=meta.get('dateAdded'), t0=int(a0[0, 0]), o=np.zeros((0, 4)), vol=np.zeros(0), exv=np.zeros(0),
                                   kv=np.zeros(0), mc=np.zeros(0), src=0,
                                   binance=bmap.get(u['bsym']) if cid else None, coinbase=cmap.get(u['bsym']) if cid else None)
                self.by_pair[p] = key
            c = self.c[key]
            m = byid.get(c['cid'])
            if m and m.get('tags'): c['tags'] = m['tags']
            have = c['t0'] + (len(c['o']) - 1) * DAY
            if have < last: jobs.append((key, p, have))
        del L, byid, bysym
        trim()

        def work(job):
            key, p, have = job
            c = self.c[key]
            a = kdaily.get(p)
            nd = int((last - have) // DAY) + 5
            nd = max(10, min(nd, 390))
            ch = cmc_hist(c['cid'], nd) if c['cid'] else {}
            bd = binance_daily(c['binance'], min(1000, nd + 5)) if c['binance'] else {}
            cd = coinbase_daily(c['coinbase']) if c['coinbase'] else {}
            return key, a, have, ch, bd, cd

        with ThreadPoolExecutor(6) as ex:
            for i in range(0, len(jobs), 24):
                for key, a, have, ch, bd, cd in ex.map(work, jobs[i:i + 24]):
                    self._append(self.c[key], a, have, last, ch, bd, cd)
        self.save()
        self.compute(last)
        trim()
        log.info('daily refresh done: updated %d coins, %d with features', len(jobs), len(self.feats))

    def _append(self, c, a, have, last, ch, bd, cd):
        kd = {int(r[0]): (r[1], r[2], r[3], r[4], r[5]) for r in a}
        # guard against symbol collisions for newly mapped venues
        ref = a[-1, 4]
        def ok(d):
            if not d: return {}
            v = d[max(d)][3]
            return d if v and 0.8 < v / ref < 1.25 else {}
        if len(c['o']) == 0:
            bd = ok(bd); cd = ok(cd)
            if not bd: c['binance'] = None
            if not cd: c['coinbase'] = None
        scale = 1.0
        if ch and len(c['o']):
            common = [t for t in ch if c['t0'] <= t <= have and ch[t][0]]
            if common:
                r = np.median([c['o'][(t - c['t0']) // DAY, 3] / ch[t][0] for t in common])
                scale = r
        elif ch:
            t = max(ch)
            if ch[t][0]: scale = ref / ch[t][0]
        # ratio cmc vol / exv
        ratio = 1.0
        if len(c['o']):
            vv, ee = c['vol'][-30:], c['exv'][-30:]
            mm = (vv > 0) & (ee > 0)
            if mm.any(): ratio = float(np.median(vv[mm] / ee[mm]))
        sup = np.nan
        if len(c['o']):
            s = c['mc'] / c['o'][:, 3]; s = s[np.isfinite(s)]
            if len(s): sup = s[-1]
        start = have + DAY if len(c['o']) else c['t0']
        O, V, E, K, M = [], [], [], [], []
        prev = c['o'][-1, 3] if len(c['o']) else None
        for t in range(int(start), int(last) + DAY, DAY):
            kr = kd.get(t); bn = bd.get(t); cb = cd.get(t)
            srcs = {0: kr, 1: bn, 2: cb}
            prim = srcs.get(c['src']) or kr or bn or cb
            if prim is not None and prim[3] > 0:
                o, h, l, cl = prim[:4]
                h = max(o, h, cl); l = min(o, l, cl)
                bh = max(o, cl); bl = min(o, cl)
                h = min(h, bh * 1.6); l = max(l, bl / 1.6)
                prev = cl
            elif prev is not None:
                o = h = l = cl = prev
            else:
                continue
            kv = kr[4] if kr else 0.0
            exv = kv + (bn[4] if bn else 0.0) + (cb[4] if cb else 0.0)
            cm = ch.get(t)
            vol = cm[1] if cm and cm[1] and cm[1] > 0 else exv * ratio
            if cm and cm[2] and cm[2] > 0:
                mc = cm[2]
                if cm[0]: sup = mc / (cm[0] * scale)
            else:
                mc = sup * cl if np.isfinite(sup) else np.nan
            O.append((o, h, l, cl)); V.append(vol); E.append(exv); K.append(kv); M.append(mc)
        ven = bd if c['binance'] and bd else (cd if c['coinbase'] and cd else None)
        if ven:
            ks = [t for t in sorted(ven) if t <= last][-7:]
            if ks: c['vdv'] = float(np.mean([ven[t][4] for t in ks]))
        if O:
            c['o'] = np.vstack([c['o'], np.array(O, float)])
            c['vol'] = np.r_[c['vol'], V]; c['exv'] = np.r_[c['exv'], E]
            c['kv'] = np.r_[c['kv'], K]; c['mc'] = np.r_[c['mc'], M]

    def compute(self, last):
        b = self.c['BTC']
        bt = {b['t0'] + i * DAY: float(b['o'][i, 3]) for i in range(len(b['o']))}
        bo = b['o']
        self.btc = dict(btc30=bo[-1, 3] / bo[-31, 3] - 1, btc7=bo[-1, 3] / bo[-8, 3] - 1,
                        btc_ab7lo=bo[-1, 3] / bo[-7:, 2].min() - 1, px=bo[-1, 3])
        self.feats = {}
        for key, c in self.c.items():
            n = len(c['o'])
            if n < 2: continue
            t = c['t0'] + np.arange(n) * DAY
            bc = np.array([bt.get(x, np.nan) for x in t.tolist()])
            ad = pd.Timestamp(c['added']).timestamp() if c['added'] else None
            F = S.daily_features(t, c['o'], c['vol'], c['exv'], c['kv'], c['mc'], ad, bc)
            r = {k: float(v) for k, v in F.iloc[-1].to_dict().items()}
            tags = set(c['tags'])
            r['alpha'] = int(bool(tags & S.ALPHA)); r['meme'] = int(bool(tags & S.MEME))
            r['sc'] = S.score(r['mc'], r['age'], r['turn'], r['vola'], r['alpha'], r['meme'])
            r['eligible'] = bool(S.panel_keep(F.iloc[[-1]]).iloc[0])
            r['btc7'] = self.btc['btc7']; r['btc_ab7lo'] = self.btc['btc_ab7lo']
            r['key'] = key; r['day'] = int(t[-1])
            # venue volume as in the backtest's preferred source
            r['src_dv'] = c.get('vdv')
            self.feats[c['pair']] = r
        self.day = last
