"""Signal logic copied from /workspace/kraken-edge/overnight (lib.py, intra.py, bt.py, panel.py)."""
import numpy as np, pandas as pd
# Plain Python on purpose: numba/LLVM costs ~120 MB of RAM and buys little on these short loops.
def njit(*a, **k):
    return lambda f: f

DAY = 86400
H1 = 3600
H4 = 4 * 3600
K1H = 5
KHTF = 3
W = K1H * 4
COOL = 12
WARMUP = 240
MIN_DV = 5e4
MIN_RISK, MAX_RISK = 0.004, 0.5
TARGET_R = 5.0
MAX_HOLD_H = 24 * 60

MEME = {'memes', 'animal-memes', 'pump-fun-ecosystem', 'four-meme-ecosystem', 'doggone-doggerel'}
ALPHA = {'binance-alpha'}
BAD = {'stablecoin','tokenized-stock','tokenized-assets','bstocks','xstocks-ecosystem','tokenized-etfs','robinhood-stock','rtokens','wrapped-tokens','liquid-staking-derivatives','tokenized-gold','asset-backed-stablecoin','usd-stablecoin','fiat-stablecoin','tokenized-commodities','ondo-stocks-ecosystem','liquid-restaking-tokens','restaking-tokens'}


@njit(cache=True)
def structure(h, l, c, k):
    """returns state(+1/-1/0), last swing high, last swing low, bos flag (+1 up break, -1 down break), strict state"""
    n = len(c); st = np.zeros(n); sh = np.full(n, np.nan); sl = np.full(n, np.nan); bos = np.zeros(n); strict = np.zeros(n)
    H = np.nan; L = np.nan; H2 = np.nan; L2 = np.nan; s = 0; hb = True; lb = True
    for i in range(n):
        j = i - k
        if j >= k:
            okh = True; okl = True
            for m in range(j - k, j + k + 1):
                if m == j: continue
                if h[m] >= h[j] and (m < j or h[m] > h[j]): okh = False
                if l[m] <= l[j] and (m < j or l[m] < l[j]): okl = False
            if okh: H2 = H; H = h[j]; hb = False
            if okl: L2 = L; L = l[j]; lb = False
        if not hb and c[i] > H: s = 1; hb = True; bos[i] = 1
        if not lb and c[i] < L: s = -1; lb = True; bos[i] = -1
        st[i] = s; sh[i] = H; sl[i] = L
        if H > H2 and L > L2: strict[i] = 1
        elif H < H2 and L < L2: strict[i] = -1
    return st, sh, sl, bos, strict


@njit(cache=True)
def sweeps(h, l, c, k, win):
    n = len(c); f = np.zeros(n); lo = np.full(n, np.nan); lvl = np.full(n, np.nan)
    lv = np.zeros(200); cnt = 0
    act = False; al = 0.0; am = 0.0; at = 0
    for i in range(n):
        if act:
            if l[i] < am: am = l[i]
            if c[i] > al:
                f[i] = 1; lo[i] = am; lvl[i] = al; act = False
            elif i - at >= win: act = False
        m = 0; hit = np.nan
        for q in range(cnt):
            if l[i] < lv[q]:
                if not (hit == hit) or lv[q] < hit: hit = lv[q]
            else:
                lv[m] = lv[q]; m += 1
        cnt = m
        if hit == hit:
            if c[i] > hit:
                f[i] = 1; lo[i] = l[i]; lvl[i] = hit
            else:
                act = True; al = hit; am = l[i]; at = i
        j = i - k
        if j >= k:
            okl = True
            for mm in range(j - k, j + k + 1):
                if mm == j: continue
                if l[mm] <= l[j] and (mm < j or l[mm] < l[j]): okl = False
            if okl:
                if cnt >= 200:
                    for q in range(199): lv[q] = lv[q + 1]
                    cnt = 199
                lv[cnt] = l[j]; cnt += 1
    return f, lo, lvl


def resample(o, t, step, vol=None):
    g = (t // step).astype(np.int64)
    idx = np.r_[0, np.where(np.diff(g) != 0)[0] + 1]
    end = np.r_[idx[1:], len(t)]
    O = o[idx, 0]; C = o[end - 1, 3]
    H = np.maximum.reduceat(o[:, 1], idx); L = np.minimum.reduceat(o[:, 2], idx)
    V = np.add.reduceat(vol, idx) if vol is not None else None
    return g[idx] * step, np.c_[O, H, L, C], V


def map_htf(t_lo, lo_step, t_hi, hi_step, arr):
    j = np.searchsorted(t_hi + hi_step, t_lo + lo_step, side='right') - 1
    out = np.full(len(t_lo), np.nan); m = j >= 0; out[m] = arr[j[m]]; return out


def roll(x, w, f='mean'):
    s = pd.Series(x).rolling(w, min_periods=max(1, w // 2))
    return getattr(s, f)().values


def fill(a, step):
    t = a[:, 0].astype(np.int64); t = t - t % step
    keep = np.r_[True, np.diff(t) > 0]; a = a[keep]; t = t[keep]
    g = np.arange(t[0], t[-1] + 1, step)
    idx = (t - t[0]) // step
    out = np.zeros((len(g), 7)); out[:, 0] = g
    m = np.zeros(len(g), bool); m[idx] = True; out[idx, 1:] = a[:, 1:]
    c = pd.Series(np.where(m, out[:, 4], np.nan)).ffill().values
    for j in (1, 2, 3, 4): out[~m, j] = c[~m]
    if np.isnan(a[0, 6]): out[:, 6] = np.nan
    o, h, l, c = out[:, 1], out[:, 2], out[:, 3], out[:, 4]
    bh = np.maximum(o, c); bl = np.minimum(o, c)
    out[:, 2] = np.minimum(h, bh * 1.3); out[:, 3] = np.maximum(l, bl / 1.3)
    return out


def agg(a, step):
    t, o, v = resample(a[:, 1:5], a[:, 0].astype(np.int64), step, a[:, 5])
    b = resample(a[:, 1:5], a[:, 0].astype(np.int64), step, a[:, 6])[2]
    return np.c_[t, o, v, b]


def demand_zones(b, bos, sh):
    n = len(b)
    lvl = np.full(n, np.nan); dem = np.full(n, np.nan); demlo = np.full(n, np.nan)
    cur = np.nan; d1 = np.nan; d2 = np.nan
    for j in range(1, n):
        if bos[j] == 1:
            cur = sh[j]
            q = j - 1
            while q > max(0, j - 10) and b[q, 4] >= b[q, 1]: q -= 1
            d1 = b[q, 2]; d2 = b[max(0, j - 10):j + 1, 3].min()
        if bos[j] == -1: cur = np.nan; d1 = np.nan; d2 = np.nan
        lvl[j] = cur; dem[j] = d1; demlo[j] = d2
    return lvl, dem, demlo


def htf(a, step, b=None, k=KHTF):
    if b is None: b = agg(a, step)
    t = b[:, 0].astype(np.int64)
    st, sh, sl, bos, strict = structure(b[:, 2], b[:, 3], b[:, 4], k)
    lvl, dem, demlo = demand_zones(b, bos, sh)
    tl = a[:, 0].astype(np.int64)
    M = lambda x: map_htf(tl, H1, t, step, x)
    return dict(st=M(st), sh=M(sh), sl=M(sl), lvl=M(lvl), dem=M(dem), demlo=M(demlo))


def scan(a, b4=None, bd=None, dv_override=None, start_t=0, include_last=True):
    """Find demand4h entries on closed 1h bars a (t,o,h,l,c,dv,buy).
    Returns (entries, ctx). Entries are pre-filter candidates that pass the risk bounds."""
    t = a[:, 0].astype(np.int64); o, h, l, c, v = a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    n = len(a)
    H4s = htf(a, H4, b4); HD = htf(a, DAY, bd)
    st, sh, sl, bos, _ = structure(h, l, c, K1H)
    dv = roll(v, 24 * 7, 'sum') / 7
    if dv_override is not None:
        dv = np.full(n, dv_override)
    out = []; cool = -10 ** 9
    stop_i = n if include_last else n - 1
    for i in range(WARMUP, stop_i):
        if t[i] < start_t: continue
        if dv[i] < MIN_DV: continue
        if bos[i] != 1: continue
        low = l[max(0, i - W):i + 1].min()
        dm = H4s['dem'][i]
        if dm == dm and low <= dm and c[i] > H4s['demlo'][i]:
            if i - cool < COOL: continue
            s = min(low, H4s['demlo'][i]) * 0.999; e = c[i]
            if not (s < e): continue
            cool = i
            risk = (e - s) / e
            if risk < MIN_RISK or risk > MAX_RISK: continue
            out.append(dict(i=i, t=int(t[i]), e=float(e), s=float(s), risk=float(risk),
                            h4=float(H4s['st'][i]), d1=float(HD['st'][i]),
                            target=float(e + TARGET_R * (e - s)), dem=float(dm), demlo=float(H4s['demlo'][i])))
    ctx = dict(H4=H4s, HD=HD, st=st, sh=sh, sl=sl, bos=bos, dv=dv)
    return out, ctx


def score(mc, age, turn, vola, alpha, meme):
    f = lambda x: 0 if x is None or not np.isfinite(x) else x
    def lt(x, y): return x is not None and np.isfinite(x) and x < y
    def gt(x, y): return x is not None and np.isfinite(x) and x > y
    return int(lt(mc, 5e7)) + int(lt(mc, 2e7)) + int(lt(age, 365)) + int(lt(age, 180)) + int(gt(turn, 0.3)) + int(gt(vola, 0.07)) + int(alpha == 1) + int(meme == 1)


def daily_features(t, o, vol, exv, kv, mc, added_ts, btc_close):
    """Daily features as in panel.py. btc_close aligned to t."""
    n = len(o); op, h, l, cl = o.T
    v = np.nan_to_num(vol)
    F = pd.DataFrame({'t': t})
    sw2, _, _ = sweeps(h, l, cl, 15, 5)
    F['sweepbig20'] = roll(sw2, 20, 'max')
    lo90 = roll(l, 90, 'min')
    F['fromlo90'] = cl / lo90 - 1
    lr = np.r_[0, np.diff(np.log(cl))]
    F['vola'] = roll(lr, 30, 'std')
    v30 = roll(v, 30, 'median')
    F['vol30'] = v30
    F['exv30'] = roll(exv, 30, 'median')
    F['kv30'] = roll(np.nan_to_num(kv), 30, 'median')
    F['mc'] = mc
    F['turn'] = v30 / mc
    ad = added_ts if added_ts is not None else t[0]
    F['age'] = (t - min(ad, t[0])) / DAY
    b = btc_close
    F['btc30'] = b / np.r_[np.full(30, np.nan), b[:-30]] - 1 if n > 30 else np.full(n, np.nan)
    F['r7'] = cl / np.r_[np.full(7, np.nan), cl[:-7]] - 1 if n > 7 else np.full(n, np.nan)
    F['px'] = cl
    return F


def panel_keep(F):
    keep = (F.age >= 30) & (F.vol30 >= 5e5) & ((F.mc >= 5e6) | F.mc.isna())
    keep &= (F.exv30 >= 2e4) | ((F.vol30 >= 2e6) & (F.mc >= 1e7))
    return keep


GATES = {
    'btc30': lambda f: f['btc30'] > 0,
    'off': lambda f: True,
    'sweepbig20': lambda f: f['sweepbig20'] == 1,
    'btc30_or_sweepbig20': lambda f: f['btc30'] > 0 or f['sweepbig20'] == 1,
    'btc7': lambda f: f['btc7'] > 0,
    'btc_above_7d_low_3': lambda f: f['btc_ab7lo'] > 0.03,
    'rs7_or_btc30': lambda f: f['btc30'] > 0 or f['r7'] > f['btc7'],
}


def passes(entry, f, gate='btc30', min_kv=0.0):
    """f: dict of previous completed day's features (incl sc). Returns (ok, reason)."""
    if f is None: return False, 'no daily features'
    if not (f['exv30'] >= 2e4): return False, 'exv30<20k'
    if min_kv and not (f['kv30'] >= min_kv): return False, 'kv30 low'
    if not (f['sc'] >= 4): return False, 'score<4'
    if not (f['fromlo90'] < 0.5): return False, 'fromlo90>=50%'
    if not (entry['d1'] != 1): return False, 'daily structure up'
    if not GATES[gate](f): return False, f'gate {gate} off'
    return True, 'ok'


def sim5r(o, h, l, c, i, entry, stop, maxh=MAX_HOLD_H):
    risk = entry - stop; end = min(len(c) - 1, i + maxh); j = i + 1
    while j <= end:
        if l[j] <= stop: return min(o[j], stop), j
        if h[j] >= entry + TARGET_R * risk: return entry + TARGET_R * risk, j
        j += 1
    return c[end], end
