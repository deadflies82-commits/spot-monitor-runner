"""Equity valuation and funding via Kraken spot pairs only."""
from decimal import Decimal, ROUND_DOWN

USD = ('ZUSD', 'USD')
STABLES = {'USDT', 'USDC', 'USDG', 'DAI', 'PYUSD', 'USD1', 'RLUSD', 'USDS', 'EURC', 'USDE', 'FDUSD', 'TUSD', 'USDD', 'UST', 'GHO', 'EURQ', 'USDQ', 'USDR', 'EURR'}
FEE = 0.008


def _v(x, info):
    q = Decimal(1).scaleb(-info['lot_decimals'])
    return Decimal(str(max(x, 0))).quantize(q, rounding=ROUND_DOWN)


def _ok(v, px, info):
    return v > 0 and v >= Decimal(info.get('ordermin') or '0') and v * Decimal(str(px)) >= Decimal(info.get('costmin') or '0')


class Book:
    def __init__(self, ap, tk):
        self.ap = {p: v for p, v in ap.items() if v.get('status', 'online') == 'online' and p in tk}
        self.tk = tk
        self.idx = {(v['base'], v['quote']): p for p, v in self.ap.items()}
        self.u = 'ZUSD'

    def pair(self, a, b):
        """Return (pair, side) to turn asset a into asset b."""
        if (a, b) in self.idx: return self.idx[(a, b)], 'sell'
        if (b, a) in self.idx: return self.idx[(b, a)], 'buy'
        return None

    def rate(self, asset):
        if asset in USD: return 1.0
        r = self.pair(asset, self.u)
        if r:
            p, side = r; px = float(self.tk[p]['c'][0])
            if px > 0: return px if side == 'sell' else 1 / px
        for hub in ('USDT', 'USDC', 'ZEUR', 'XXBT'):
            if hub == asset: continue
            r = self.pair(asset, hub); h = self.pair(hub, self.u)
            if r and h:
                hr = self.rate(hub)
                p, side = r; px = float(self.tk[p]['c'][0])
                if hr and px > 0: return (px if side == 'sell' else 1 / px) * hr
        return None

    def equity(self, bal):
        tot = 0.0
        for a, q in bal.items():
            if q <= 0: continue
            r = self.rate(a)
            if r: tot += q * r
        return tot

    def swap_order(self, a, b, amount_a):
        r = self.pair(a, b)
        if not r: return None
        p, side = r; info = self.ap[p]; t = self.tk[p]
        if side == 'sell':
            px = float(t['b'][0]); v = _v(amount_a, info)
            out = float(v) * px * (1 - FEE)
        else:
            px = float(t['a'][0])
            if px <= 0: return None
            v = _v(amount_a / (px * (1 + FEE)), info)
            out = float(v)
        if px <= 0 or not _ok(v, px, info): return None
        return dict(pair=p, side=side, volume=format(v, 'f'), out=out, src=a, dst=b)


def free_holdings(bal, reserved):
    out = {}
    for a, q in bal.items():
        f = q - reserved.get(a, 0.0)
        if f > 0: out[a] = f
    return out


def plan_funding(book, free, quote, need_q, exclude=()):
    """Plan swaps so need_q of quote is available. Returns (steps, ok)."""
    have = free.get(quote, 0.0)
    if have >= need_q: return [], True
    qr = book.rate(quote)
    if not qr: return [], False
    short_usd = (need_q - have) * qr
    srcs = [a for a in free if a != quote and a not in exclude and book.rate(a)]
    srcs.sort(key=lambda a: (a not in USD, a not in STABLES, -free[a] * book.rate(a)))
    steps = []
    for a in srcs:
        if short_usd <= 1e-9: break
        ar = book.rate(a)
        want_usd = min(free[a] * ar, short_usd * (1 + 2 * FEE) + 0.02)
        amt = min(free[a], want_usd / ar)
        direct = book.swap_order(a, quote, amt) or book.swap_order(a, quote, free[a])
        if direct:
            steps.append(direct); short_usd -= direct['out'] * qr; continue
        if a not in USD and quote not in USD:
            s1 = book.swap_order(a, book.u, amt) or book.swap_order(a, book.u, free[a])
            if s1:
                s2 = book.swap_order(book.u, quote, s1['out'])
                if s2:
                    steps += [s1, s2]; short_usd -= s2['out'] * qr
    return steps, short_usd <= 1e-6


def direct_swap(book, free, base, notional_usd, exclude=()):
    """One-leg buy of base from a free non-USD holding through a cross pair."""
    best = None
    for a, q in free.items():
        if a in USD or a in exclude or a == base: continue
        ar = book.rate(a)
        if not ar or q * ar < notional_usd * (1 + FEE): continue
        p = book.idx.get((base, a))
        if not p: continue
        t = book.tk[p]; ask = float(t['a'][0]); bid = float(t['b'][0])
        if ask <= 0: continue
        spread = (ask - bid) / ask
        o = book.swap_order(a, base, notional_usd * (1 + FEE) / ar)
        if o and (best is None or spread < best[0]):
            best = (spread, o)
    return best
