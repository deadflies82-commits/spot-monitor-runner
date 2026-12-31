import os, sys, json, time, math, logging, argparse, traceback, pickle, datetime, signal as sig
from decimal import Decimal, ROUND_DOWN, ROUND_UP
import numpy as np
from .kraken import Kraken, KrakenError
from . import signals as S
from . import data as Dm
from . import funding as Fu
from .bans import BanList, norm as norm_coin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HST = datetime.timezone(datetime.timedelta(hours=-10))
FEE = 0.008  # per side, Kraken Tier 1 taker as modeled in the report
log = logging.getLogger('kp')


def mem_mb():
    try:
        s = open('/proc/self/status').read()
        g = lambda k: int(s.split(k + ':')[1].split()[0]) / 1024
        return g('VmRSS'), g('VmHWM')
    except Exception:
        return 0.0, 0.0


def hst(t): return datetime.datetime.fromtimestamp(t, HST).strftime('%Y-%m-%d %H:%M HST')


class HSTFmt(logging.Formatter):
    def formatTime(self, r, d=None):
        return datetime.datetime.fromtimestamp(r.created, HST).strftime('%Y-%m-%d %H:%M:%S HST')


def setup_log(path):
    log.setLevel(logging.INFO); log.handlers.clear()
    f = HSTFmt('%(asctime)s %(levelname)s %(message)s')
    from logging.handlers import RotatingFileHandler
    for h in (RotatingFileHandler(path, maxBytes=2_000_000, backupCount=2), logging.StreamHandler(sys.stdout)):
        h.setFormatter(f); log.addHandler(h)


def floor_to(x, dec):
    q = Decimal(1).scaleb(-dec)
    return Decimal(str(x)).quantize(q, rounding=ROUND_DOWN)


def price_str(x, info, up=False):
    tick = Decimal(info.get('tick_size') or str(Decimal(1).scaleb(-info['pair_decimals'])))
    n = (Decimal(str(x)) / tick).to_integral_value(rounding=ROUND_UP if up else ROUND_DOWN)
    return format((n * tick).quantize(Decimal(1).scaleb(-info['pair_decimals'])), 'f')


def vol_str(x, info):
    return format(floor_to(x, info['lot_decimals']), 'f')


def size_order(notional_q, px, info, stop=None):
    """Return (volume_str, reason). notional in quote currency."""
    v = floor_to(notional_q / px, info['lot_decimals'])
    omin = Decimal(info.get('ordermin') or '0'); cmin = Decimal(info.get('costmin') or '0')
    if v <= 0 or v < omin: return None, f'volume {v} < ordermin {omin}'
    if v * Decimal(str(px)) < cmin: return None, f'cost {float(v)*px:.4f} < costmin {cmin}'
    if stop is not None and v * Decimal(str(stop)) < cmin: return None, f'stop cost < costmin {cmin}'
    return format(v, 'f'), 'ok'


def find_route(ap, asset):
    """Pair linking USD and asset. Returns (pair, info, side_to_acquire_asset)."""
    for p, v in ap.items():
        if v.get('status', 'online') != 'online': continue
        if v['base'] == asset and v['quote'] in ('ZUSD', 'USD'): return p, v, 'buy'
    for p, v in ap.items():
        if v.get('status', 'online') != 'online': continue
        if v['quote'] == asset and v['base'] in ('ZUSD', 'USD'): return p, v, 'sell'
    return None


class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.live = cfg['live']
        self.k = Kraken(live=self.live)
        self.dir = cfg['dir']; os.makedirs(self.dir, exist_ok=True)
        self.sp = os.path.join(self.dir, 'state.json')
        self.state = self.load()
        seed = os.environ.get('KP_SEED') or os.path.join(ROOT, 'seed', 'daily_seed.npz.xz')
        self.daily = Dm.Daily(os.path.join(self.dir, 'daily.pkl'), seed)
        self.cache_p = os.path.join(self.dir, 'candles')
        self.cache = {}
        self.ap = {}; self.uni = {}
        self.bans = BanList(os.path.join(self.dir, 'banned.json'))
        import threading
        self.mlock = threading.RLock(); self.slock = threading.RLock()

    # ---------- state ----------
    def load(self):
        if os.path.exists(self.sp):
            with open(self.sp) as f: st = json.load(f)
            if not self.cfg.get('read_only') and st.get('mode') != ('LIVE' if self.live else 'DRY_RUN'):
                raise SystemExit('state file mode mismatch; refusing to mix dry-run and live state')
            return st
        return dict(mode='LIVE' if self.live else 'DRY_RUN', positions={}, pending={}, closed=[], seen={},
                    last_exit={}, last_scan=0, paper_cash=65.40, userref=int(time.time()) % 1000000)

    def save(self):
        with self.slock:
            self._save()

    def _save(self):
        self.state['updated'] = hst(time.time())
        tmp = self.sp + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.state, f, indent=1, default=float); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.sp)

    def next_ref(self):
        self.state['userref'] += 1; self.save(); return self.state['userref']

    # ---------- market ----------
    def load_pairs(self):
        keep = ('altname', 'wsname', 'base', 'quote', 'pair_decimals', 'lot_decimals', 'tick_size', 'ordermin', 'costmin', 'status')
        ap = self.k.public('AssetPairs')
        self.ap = {p: {k: v[k] for k in keep if k in v} for p, v in ap.items()}
        self.uni = Dm.universe(self.ap)

    def tickers(self, pairs=None):
        if pairs: return self.k.public('Ticker', pair=','.join(pairs))
        return self.k.public('Ticker')

    def usd_rate(self, asset, tk):
        """USD per 1 unit of asset."""
        if asset in ('ZUSD', 'USD'): return 1.0
        r = find_route(self.ap, asset)
        if not r or r[0] not in tk: return None
        px = float(tk[r[0]]['c'][0])
        return px if r[2] == 'buy' else 1 / px

    def refresh_candles(self, interval, now):
        step = interval * 60
        C = self.cache.get(interval)
        if C is None: C = self.cache[interval] = Dm.Candles(self.cache_p, interval)
        want = int(now // step) * step - step
        need = [p for p in self.uni if not C.fresh(p, want)]
        if need:
            sink = lambda p, a: C.put(p, want, a)
            miss = Dm.fetch_many(self.k, need, interval, now=now, sink=sink)
            if miss:
                time.sleep(5); Dm.fetch_many(self.k, miss, interval, workers=2, now=now, sink=sink)
            C.save()
            Dm.trim()
        return Dm.CandleView(C, want, self.uni)

    def save_cache(self):
        pass

    def ensure_daily(self, now, kd):
        last = int(now // S.DAY) * S.DAY - S.DAY
        if getattr(self.daily, 'day', None) != last:
            self.daily.refresh(self.uni, kd, now)

    # ---------- account ----------
    def account(self, tk=None):
        if not self.live:
            eq = self.state['paper_cash'] + sum(p['cost_usd'] for p in self.state['positions'].values())
            return eq, self.state['paper_cash'], {'ZUSD': self.state['paper_cash']}
        bal = {a: float(v) for a, v in self.k.private('Balance').items()}
        book = Fu.Book(self.ap, tk or self.tickers())
        eq = book.equity(bal)
        return eq, bal.get('ZUSD', 0.0), bal

    def reserved(self):
        r = {}
        for pos in list(self.state['positions'].values()) + list(self.state['pending'].values()):
            r[pos['base']] = r.get(pos['base'], 0.0) + float(pos.get('vol', 0.0))
        return r

    def run_swaps(self, steps):
        for st in steps:
            bal = float(self.k.private('Balance').get(st['src'], 0))
            book = Fu.Book(self.ap, self.tickers([st['pair']]))
            info = self.ap[st['pair']]
            amt = float(st['volume']) if st['side'] == 'sell' else float(st['volume']) * float(book.tk[st['pair']]['a'][0]) * (1 + FEE)
            free = bal - self.reserved().get(st['src'], 0.0)
            o2 = book.swap_order(st['src'], st['dst'], min(amt, free))
            if not o2: raise KrakenError(f"swap {st['src']}->{st['dst']} not possible")
            txid, o = self.market(o2['pair'], o2['side'], o2['volume'], self.next_ref())
            log.info('SWAP %s->%s via %s %s %s filled %s', o2['src'], o2['dst'], info['wsname'], o2['side'], o2['volume'], o['vol_exec'])

    def order(self, pair, side, otype, volume, price=None, ref=None, validate=False):
        prm = dict(pair=pair, type=side, ordertype=otype, volume=volume, oflags='fciq')
        if price is not None: prm['price'] = price
        if ref is not None: prm['userref'] = str(ref)
        if validate: prm['validate'] = 'true'
        return self.k.private('AddOrder', **prm)

    def wait_fill(self, txid, timeout=30):
        end = time.time() + timeout; o = None
        while time.time() < end:
            o = self.k.private('QueryOrders', txid=txid)[txid]
            if o['status'] in ('closed', 'canceled', 'expired'): return o
            time.sleep(1)
        return o

    def market(self, pair, side, volume, ref):
        r = self.order(pair, side, 'market', volume, ref=ref)
        txid = r['txid'][0]
        o = self.wait_fill(txid)
        return txid, o

    def find_by_ref(self, ref):
        out = {}
        out.update(self.k.private('OpenOrders', userref=str(ref)).get('open', {}))
        out.update(self.k.private('ClosedOrders', userref=str(ref)).get('closed', {}))
        return out

    # ---------- conversion ----------
    def convert_from_usd(self, asset, usd, tk):
        r = find_route(self.ap, asset)
        if not r: raise KrakenError(f'no USD route to {asset}')
        p, info, side = r
        t = tk[p]
        if side == 'buy':
            px = float(t['a'][0]); v, why = size_order(usd / (1 + FEE), px, info)
        else:
            px = float(t['b'][0]); v = vol_str(usd, info); why = 'ok'
            if float(v) < float(info.get('ordermin') or 0): v, why = None, 'below ordermin'
        if v is None: raise KrakenError(f'conversion {p}: {why}')
        txid, o = self.market(p, side, v, self.next_ref())
        got = float(o['vol_exec']) if side == 'buy' else float(o['cost']) - float(o['fee'])
        log.info('CONVERT USD->%s via %s got %.8f', asset, p, got)
        return got

    def convert_to_usd(self, asset, amount):
        r = find_route(self.ap, asset)
        if not r or amount <= 0: return
        p, info, side = r
        t = self.tickers([p])[p]
        if side == 'buy':
            px = float(t['b'][0]); v, why = size_order(amount * px, px, info); s2 = 'sell'
        else:
            px = float(t['a'][0]); v, why = size_order(amount / (1 + FEE), px, info); s2 = 'buy'
        if v is None:
            log.warning('cannot convert %s back to USD: %s', asset, why); return
        self.market(p, s2, v, self.next_ref())
        log.info('CONVERT %s->USD via %s', asset, p)

    # ---------- entry ----------
    def enter(self, p, e, f):
        if os.path.exists(os.path.join(self.dir, 'PAUSE_NEW_ENTRIES')):
            log.info('SKIP %s: new entries paused by PAUSE_NEW_ENTRIES', p)
            return
        u = self.uni[p]; info = u['info']
        self.bans.reload_if_changed()
        blk = self.blocked(p, u)
        if blk == 'banned':
            log.info('SKIP %s: banned forever (earlier trade closed at a loss)', info['wsname']); return
        if blk == 'restricted':
            log.info('SKIP %s: restricted on this account', info['wsname']); return
        if any(x['base'] == u['base'] for x in list(self.state['positions'].values()) + list(self.state['pending'].values())): return
        if len(self.state['positions']) + len(self.state['pending']) >= self.cfg['max_open']:
            log.info('SKIP %s: max %d open', info['wsname'], self.cfg['max_open']); return
        tk = self.tickers()
        book = Fu.Book({q: i for q, i in self.ap.items() if self.blocked(q) != 'restricted'}, tk)
        ask = float(tk[p]['a'][0]); bid = float(tk[p]['b'][0])
        R = e['e'] - e['s']
        if ask <= e['s']:
            log.info('SKIP %s: ask %.8g already at/below stop', info['wsname'], ask); return
        if ask > e['e'] + self.cfg['max_chase_r'] * R:
            log.info('SKIP %s: ask %.8g ran > %.2fR above signal %.8g', info['wsname'], ask, self.cfg['max_chase_r'], e['e']); return
        spread = (ask - bid) / ask if ask > 0 else 1
        eq, cash, bal = self.account(tk)
        notional = self.cfg['frac'] * eq
        quote = u['quote']
        rate = book.rate(quote)
        if not rate:
            log.warning('SKIP %s: no USD rate for %s', info['wsname'], u['qsym']); return
        res = self.reserved()
        free = Fu.free_holdings(bal, res)
        excl = set(res) | {u['base']}
        q_amt = notional / rate
        need_q = q_amt * (1 + FEE)
        steps, ok = Fu.plan_funding(book, free, quote, need_q, excl)
        stop = e['s']; sig_e = e['e']; xp = p
        if steps or not ok:
            ds = Fu.direct_swap(book, free, u['base'], notional, excl)
            if ds:
                dspread, d = ds
                alt_cost = len(steps) * FEE + FEE + spread if ok else 9
                if FEE + dspread < alt_cost:
                    xi = self.ap[d['pair']]; xask = float(tk[d['pair']]['a'][0]); k_ = xask / ask
                    xp = d['pair']; info = xi; quote = d['src']; rate = book.rate(quote)
                    stop = e['s'] * k_; sig_e = e['e'] * k_; ask = xask; q_amt = notional / rate
                    steps, ok = [], True
                    log.info('DIRECT SWAP into %s from %s', info['wsname'], quote)
        if not ok:
            log.info('SKIP %s: cannot fund $%.2f from free holdings', info['wsname'], notional); return
        v, why = size_order(q_amt, ask, info, stop)
        if v is None:
            log.info('SKIP %s: 10%% size $%.2f below pair minimum (%s)', info['wsname'], notional, why); return
        log.info('ENTRY %s vol=%s ask=%.8g stop=%.8g notional=$%.2f equity=$%.2f spread=%.2f%% score=%d swaps=%d',
                 info['wsname'], v, ask, stop, notional, eq, spread * 100, f['sc'], len(steps))
        pos = dict(pair=xp, name=info['wsname'], base=u['base'], quote=quote, stop=stop, signal_t=e['t'],
                   signal_e=sig_e, opened=time.time(), sc=f['sc'], stop_txid=None, conv=quote not in Fu.USD)
        if not self.live:
            vol = float(v); cost = vol * ask * rate
            self.state['paper_cash'] -= cost * (1 + FEE * (2 if pos['conv'] else 1))
            pos.update(vol=vol, entry=ask, cost_usd=cost, target=ask + S.TARGET_R * (ask - stop))
            self.state['positions'][xp] = pos; self.save()
            log.info('DRY_RUN filled %s @ %.8g target %.8g', pos['name'], ask, pos['target']); return
        try:
            # pre-flight: validate every leg (catches regional restrictions) before any real order
            for st in steps:
                self.order(st['pair'], st['side'], 'market', st['volume'], validate=True)
            self.order(xp, 'buy', 'market', v, validate=True)
            self.order(xp, 'sell', 'stop-loss', v, price_str(stop, info), validate=True)
        except KrakenError as ex:
            log.warning('SKIP %s: pre-flight validation failed: %s', pos['name'], ex)
            if 'restricted' in str(ex):
                bad = [q for q in [st['pair'] for st in steps] + [xp] if self.ap[q]['wsname'] in str(ex)] or [xp]
                for q in bad:
                    self.state.setdefault('restricted', {})[q] = str(ex)
                    qi = self.ap.get(q) or {}
                    self.bans.restrict(str(qi.get('wsname', q)).split('/')[0], str(ex), pair=qi.get('wsname', q))
                self.save()
            return
        try:
            if steps:
                self.run_swaps(steps)
                have = float(self.k.private('Balance').get(quote, 0))
                v, why = size_order(min(q_amt, have / (1 + FEE)), ask, info, stop)
                if v is None:
                    log.warning('SKIP %s after swaps: %s', pos['name'], why); return
        except KrakenError as ex:
            log.error('FUNDING %s failed: %s', pos['name'], ex); return
        ref = self.next_ref()
        pos['ref'] = ref
        self.state['pending'][xp] = pos; self.save()
        try:
            txid, o = self.market(xp, 'buy', v, ref)
        except KrakenError as ex:
            log.error('ENTRY %s rejected: %s', pos['name'], ex)
            del self.state['pending'][xp]; self.save(); return
        self.finish_entry(xp, pos, o, rate)

    def finish_entry(self, p, pos, o, rate):
        vol = float(o['vol_exec'])
        if vol <= 0:
            if o['status'] in ('closed', 'canceled', 'expired'):
                del self.state['pending'][p]; self.save()
            log.warning('ENTRY %s not filled (%s)', pos['name'], o['status']); return
        entry = float(o['price'])
        pos.update(vol=vol, entry=entry, cost_usd=float(o['cost']) * rate, fee_in=float(o['fee']) * rate,
                   target=entry + S.TARGET_R * (entry - pos['stop']))
        self.state['positions'][p] = pos; del self.state['pending'][p]; self.save()
        log.info('FILLED %s %.8f @ %.8g stop %.8g target %.8g', pos['name'], vol, entry, pos['stop'], pos['target'])
        if entry <= pos['stop']:
            self.exit(p, 'filled_below_stop', entry); return
        self.protect(p)

    def recover_pending(self):
        for p, pos in list(self.state['pending'].items()):
            found = self.find_by_ref(pos['ref'])
            if found:
                o = list(found.values())[0]
                tk = self.tickers()
                self.finish_entry(p, pos, o, self.usd_rate(pos['quote'], tk) or 1.0)
            else:
                log.warning('pending %s had no order; clearing', pos['name'])
                del self.state['pending'][p]; self.save()

    def held_vol(self, pos):
        bal = self.k.private('Balance')
        return min(pos['vol'], float(bal.get(pos['base'], 0)))

    def protect(self, p):
        pos = self.state['positions'][p]
        if not self.live: return
        info = self.ap[p]
        for i in range(3):
            try:
                vol = self.held_vol(pos)
                v = vol_str(vol, info)
                r = self.order(p, 'sell', 'stop-loss', v, price_str(pos['stop'], info), ref=self.next_ref())
                pos['stop_txid'] = r['txid'][0]; self.save()
                log.info('STOP placed %s @ %s txid %s', pos['name'], price_str(pos['stop'], info), pos['stop_txid'])
                return
            except Exception as ex:
                log.error('STOP %s failed (%d): %s', pos['name'], i + 1, ex); time.sleep(2)
        log.error('STOP %s not on exchange; engine-side stop active and will retry', pos['name'])

    # ---------- exits ----------
    def close_record(self, p, px, why, proceeds_usd=None):
        pos = self.state['positions'].pop(p)
        if proceeds_usd is None: proceeds_usd = pos['cost_usd'] * px / pos['entry']
        pnl = proceeds_usd - pos['cost_usd'] - pos.get('fee_in', pos['cost_usd'] * FEE)
        pos.update(exit=px, why=why, closed_at=time.time(), pnl_usd=pnl)
        self.state['closed'].append(pos)
        self.state['last_exit'][p] = int(time.time() // 3600) * 3600
        self.save()
        log.info('CLOSED %s %s @ %.8g pnl $%.2f', pos['name'], why, px, pnl)
        self.judge_close(pos)

    def coin_names(self, pos):
        # All symbols that identify this position's coin (display symbol and Kraken base code).
        return [str(pos.get('name', '')).split('/')[0], pos.get('base')]

    def judge_close(self, pos):
        # A trade that closed at a net loss (after fees) bans its coin forever.
        try:
            pnl = float(pos.get('pnl_usd', 0.0))
            if pnl < 0:
                coin = self.coin_names(pos)[0] or pos.get('base')
                self.bans.ban(coin, 'closed at a loss (%s)' % pos.get('why'), pnl, pair=pos.get('name'),
                              base=pos.get('base'), why=pos.get('why'))
        except Exception as ex:
            log.error('ban check failed for %s: %s', pos.get('name'), ex)

    def reconcile_bans(self):
        # Ban any losing closed trade recorded in state (covers closes seen before this code ran).
        for pos in self.state.get('closed', []):
            self.judge_close(pos)

    def blocked(self, p, u=None):
        u = u or self.uni.get(p) or {}
        info = u.get('info') or self.ap.get(p) or {}
        names = [str(info.get('wsname', '')).split('/')[0], u.get('base') or info.get('base')]
        b = self.bans.blocked(*names)
        if b: return b
        rs = self.state.get('restricted', {})
        if p in rs: return 'restricted'
        bases = {norm_coin(n) for n in names if n}
        for q in rs:
            qi = self.ap.get(q) or {}
            if norm_coin(qi.get('base')) in bases or norm_coin(str(qi.get('wsname', '')).split('/')[0]) in bases:
                return 'restricted'
        return None

    def exit(self, p, why, px):
        pos = self.state['positions'][p]
        if not self.live:
            proceeds = pos['cost_usd'] * px / pos['entry'] * (1 - FEE * (2 if pos.get('conv') else 1))
            self.state['paper_cash'] += proceeds
            self.close_record(p, px, why, proceeds); return
        info = self.ap[p]
        if pos.get('stop_txid'):
            try:
                self.k.private('CancelOrder', txid=pos['stop_txid'])
            except KrakenError as ex:
                log.warning('cancel stop %s: %s', pos['name'], ex)
            o = self.k.private('QueryOrders', txid=pos['stop_txid'])[pos['stop_txid']]
            if o['status'] in ('open', 'pending'):
                log.warning('stop %s still open; retry exit next loop', pos['name']); return
            if float(o['vol_exec']) > 0:
                pos['vol'] -= float(o['vol_exec'])
                if pos['vol'] <= 1e-12 or o['status'] == 'closed':
                    self.after_exit(p, o, 'stop'); return
            pos['stop_txid'] = None; self.save()
        vol = self.held_vol(pos)
        v = vol_str(vol, info)
        if float(v) < float(info.get('ordermin') or 0):
            log.error('EXIT %s: held %s below ordermin; marking closed', pos['name'], v)
            self.close_record(p, px, why + '_dust', 0.0); return
        txid, o = self.market(p, 'sell', v, self.next_ref())
        if float(o['vol_exec']) > 0:
            self.after_exit(p, o, why)

    def after_exit(self, p, o, why):
        pos = self.state['positions'][p]
        proceeds_q = float(o['cost']) - float(o['fee'])
        rate = 1.0
        if pos.get('conv'):
            tk = self.tickers(); rate = self.usd_rate(pos['quote'], tk) or 1.0
            try:
                bal = float(self.k.private('Balance').get(pos['quote'], 0))
                self.convert_to_usd(pos['quote'], min(bal, proceeds_q))
            except Exception as ex:
                log.error('convert back failed: %s', ex)
        self.close_record(p, float(o['price']), why, proceeds_q * rate)

    def find_closing_sell(self, pos):
        # Look through Kraken's closed orders for a filled sell of this position's pair placed after entry.
        try:
            cl = self.k.private('ClosedOrders').get('closed', {})
        except Exception as ex:
            log.error('ClosedOrders lookup for %s failed: %s', pos['name'], ex); return None
        best = None
        names = {pos['pair'], pos['name'], pos['name'].replace('/', '')}
        for txid, o in cl.items():
            d = o.get('descr') or {}
            if (d.get('type') or o.get('side')) != 'sell' or float(o.get('vol_exec') or 0) <= 0: continue
            if d.get('pair') not in names and o.get('pair') not in names: continue
            t = float(o.get('closetm') or o.get('opentm') or 0)
            if t and t < float(pos['opened']) - 60: continue
            vol_exec = float(o.get('vol_exec') or 0)
            if vol_exec < pos['vol'] * 0.5 or vol_exec > pos['vol'] * 1.001 + 1e-12: continue
            if best is None or t > best[0]: best = (t, txid, o)
        return best

    def check_gone(self, p):
        # The position's coins are no longer in the account and its stop is not resting on Kraken:
        # it was closed outside the engine's own exit path (e.g. stop filled, or sold by hand).
        # Record the close from the real fill so the net PnL (and any ban) is computed. Never places or cancels orders.
        pos = self.state['positions'][p]
        if pos.get('stop_txid'):
            o = self.k.private('QueryOrders', txid=pos['stop_txid'])[pos['stop_txid']]
            if o['status'] in ('open', 'pending'): return False
            if o['status'] == 'closed' or float(o['vol_exec']) >= pos['vol'] * 0.999:
                log.warning('GONE %s: stop order %s is %s; recording close', pos['name'], pos['stop_txid'], o['status'])
                self.after_exit(p, o, 'stop'); return True
        bal = float(self.k.private('Balance').get(pos['base'], 0))
        if bal >= pos['vol'] * 0.5: return False
        info = self.ap.get(p) or {}
        if bal >= float(info.get('ordermin') or 0) and bal > 0:
            log.warning('GONE? %s: only %.8f of %.8f held and no resting stop; leaving for normal management', pos['name'], bal, pos['vol'])
            return False
        found = self.find_closing_sell(pos)
        if found:
            _, txid, o = found
            log.warning('GONE %s: coins not held; recording close from sell %s', pos['name'], txid)
            self.after_exit(p, o, 'closed_on_exchange'); return True
        px = float(self.tickers([p]).get(p, {}).get('c', [pos['entry']])[0])
        log.error('GONE %s: coins not held and no closing sell found; marking closed at last %.8g', pos['name'], px)
        self.close_record(p, px, 'gone_unmatched'); return True

    def manage(self):
        with self.mlock:
            self._manage()

    def _manage(self):
        P = self.state['positions']
        if not P: return
        tk = self.tickers(list(P))
        now = time.time()
        for p in list(P):
            pos = P[p]
            try:
                if self.live and pos.get('stop_txid'):
                    o = self.k.private('QueryOrders', txid=pos['stop_txid'])[pos['stop_txid']]
                    if o['status'] == 'closed':
                        self.after_exit(p, o, 'stop'); continue
                    if o['status'] in ('canceled', 'expired') and self.check_gone(p): continue
                elif self.live and self.check_gone(p):
                    continue
                if self.live and pos.get('stop_txid'):
                    o = self.k.private('QueryOrders', txid=pos['stop_txid'])[pos['stop_txid']]
                    if o['status'] in ('canceled', 'expired'):
                        pos['vol'] -= float(o['vol_exec']); pos['stop_txid'] = None; self.save()
                        log.warning('stop %s was %s', pos['name'], o['status'])
                t = tk.get(p)
                if t is None: continue
                bid = float(t['b'][0]); last = float(t['c'][0])
                if bid >= pos['target'] or last >= pos['target']:
                    self.exit(p, 'target', bid); continue
                if now - pos['opened'] >= S.MAX_HOLD_H * 3600:
                    self.exit(p, 'time60d', bid); continue
                if not self.live or not pos.get('stop_txid'):
                    if last <= pos['stop'] or bid <= pos['stop']:
                        self.exit(p, 'stop', bid); continue
                    if self.live: self.protect(p)
                elif last < pos['stop'] * 0.97:
                    # exchange stop should have fired; fall back
                    log.warning('price %.8g well below stop on %s; forcing exit', last, pos['name'])
                    self.exit(p, 'stop_fallback', bid)
            except Exception as ex:
                log.error('manage %s: %s', pos['name'], ex)

    # ---------- scan ----------
    def scan_all(self, now=None, trade=True):
        now = now or time.time()
        t0 = time.time()
        self.load_pairs()
        kd = self.refresh_candles(1440, now)
        self.ensure_daily(now, kd)
        h1 = self.refresh_candles(60, now)
        h4 = self.refresh_candles(240, now)
        self.save_cache()
        bar = int(now // 3600) * 3600 - 3600
        tk = self.tickers()
        gate = self.cfg['gate']
        scanned = 0; evaluated = 0; nodata = []; cands = []; watch = []
        reasons = {}
        self.bans.reload_if_changed()
        self.reconcile_bans()
        for p, u in self.uni.items():
            blk = self.blocked(p, u)
            if blk:
                reasons[blk] = reasons.get(blk, 0) + 1; continue
            scanned += 1
            a = h1.get(p); b4 = h4.get(p); bd = kd.get(p)
            f = self.daily.feats.get(p)
            if a is None or len(a) < 2:
                nodata.append(u['info']['wsname']); reasons['no candles'] = reasons.get('no candles', 0) + 1; continue
            rate = self.usd_rate(u['quote'], tk) or 0.0
            A = S.fill(a, 3600)
            if rate != 1.0: A[:, 5] *= rate
            if A[-1, 0] < bar:
                pad = np.zeros((int((bar - A[-1, 0]) // 3600), 7)); pad[:, 0] = A[-1, 0] + 3600 * np.arange(1, len(pad) + 1)
                pad[:, 1:5] = A[-1, 4]; pad[:, 6] = np.nan; A = np.vstack([A, pad])
            B4 = S.fill(b4, S.H4) if b4 is not None and len(b4) > 10 else None
            BD = S.fill(bd, S.DAY) if bd is not None and len(bd) > 10 else None
            dvo = None
            if f and f.get('src_dv'):
                dvo = max(float(f['src_dv']), float(A[-168:, 5].sum() / 7))
            try:
                ents, ctx = S.scan(A, b4=B4, bd=BD, dv_override=dvo)
            except Exception as ex:
                log.error('scan %s: %s', u['info']['wsname'], ex); continue
            evaluated += 1
            i = len(A) - 1
            ff = f if (f and f.get('eligible') and f['day'] == int(now // S.DAY) * S.DAY - S.DAY) else None
            probe = dict(d1=float(ctx['HD']['st'][i]))
            ok, why = S.passes(probe, ff, gate, self.cfg['min_kv'])
            reasons[why] = reasons.get(why, 0) + 1
            if ff and ff['sc'] >= 4:
                watch.append(dict(coin=u['info']['wsname'], sc=ff['sc'], fromlo90=round(float(ff['fromlo90']), 3),
                                  h4=ctx['H4']['st'][i], d1=probe['d1'], sweep=ff['sweepbig20'], kv30=round(float(ff['kv30'])),
                                  dem=ctx['H4']['dem'][i], demlo=ctx['H4']['demlo'][i], px=A[i, 4], sh1h=ctx['sh'][i],
                                  low20=A[-21:, 3].min(), status=why))
            if ents and ents[-1]['t'] == bar:
                e = ents[-1]
                ok, why = S.passes(e, ff, gate, self.cfg['min_kv'])
                log.info('SIGNAL %s e=%.8g s=%.8g risk=%.1f%% -> %s', u['info']['wsname'], e['e'], e['s'], e['risk'] * 100, why)
                if ok: cands.append((p, e, ff))
        btc = self.daily.btc
        log.info('SCAN bar %s: scanned %d/%d coins, evaluated charts %d, no data %d, passing candidates %d, gate=%s, BTC30=%.1f%%, %.0fs',
                 hst(bar), scanned, len(self.uni), evaluated, len(nodata), len(cands), gate, btc['btc30'] * 100, time.time() - t0)
        log.info('SCAN breakdown: %s', json.dumps(reasons))
        self.state['last_scan_info'] = dict(bar=hst(bar), scanned=scanned, universe=len(self.uni), evaluated=evaluated,
                                            no_data=nodata, candidates=[c[0] for c in cands], gate=gate,
                                            btc30=float(btc['btc30']), breakdown=reasons)
        watch.sort(key=lambda w: (w['status'] != 'ok', w['h4'] != 1, -w['sc']))
        with open(os.path.join(self.dir, 'watchlist.json'), 'w') as fh:
            json.dump(watch, fh, indent=1, default=float)
        self.save()
        del tk, h1, h4, kd
        Dm.trim()
        log.info('MEMORY rss %.0f MB peak %.0f MB', *mem_mb())
        if trade:
            for p, e, f in sorted(cands, key=lambda c: c[0]):
                if self.state['seen'].get(p) == e['t']: continue
                if self.blocked(p):
                    log.info('SKIP %s: %s', p, self.blocked(p)); continue
                self.state['seen'][p] = e['t']; self.save()
                if any(self.ap.get(x, {}).get('base') == self.uni[p]['base'] and tt >= e['t'] for x, tt in self.state['last_exit'].items()):
                    log.info('SKIP %s: exited on this bar', p); continue
                if time.time() - (e['t'] + 3600) > self.cfg['max_delay']:
                    log.info('SKIP %s: signal too old', p); continue
                with self.mlock:
                    self._manage()
                    self.enter(p, e, f)
        return watch

    def write_heartbeat_summary(self, mode_label, rows, note=''):
        ts = hst(time.time())
        paused = os.path.exists(os.path.join(self.dir, 'PAUSE_NEW_ENTRIES'))
        lines = [
            f'### Spot Monitor Heartbeat ({ts})',
            f'- **Mode:** `{mode_label}` | **New entries paused:** `{paused}` | **Open positions:** `{len(self.state.get("positions", {}))}`',
        ]
        if note:
            lines.append(f'- **Note:** {note}')
        if rows:
            lines.append('')
            lines.append('| Pair | Bid | Last | Stop | Target | Stop Status |')
            lines.append('|---|---:|---:|---:|---:|---|')
            for r in rows:
                lines.append(f"| {r['name']} | {r['bid']:.6g} | {r['last']:.6g} | {r['stop']:.6g} | {r['target']:.6g} | {r['stop_status']} |")
        summary_md = '\n'.join(lines) + '\n'
        sp = os.path.join(self.dir, 'heartbeat_summary.md')
        with open(sp, 'w') as fh:
            fh.write(summary_md)
        hlog = os.path.join(self.dir, 'heartbeat.log')
        pos_str = ', '.join(f"{r['name']}={r['bid']:.6g}({r['stop_status']})" for r in rows) or 'none'
        entry_line = f"{ts} | mode={mode_label} | paused={paused} | open={len(rows)} | {pos_str}" + (f" | {note}" if note else "")
        prev = []
        if os.path.exists(hlog):
            try:
                prev = open(hlog).read().splitlines()[-199:]
            except Exception:
                prev = []
        prev.append(entry_line)
        with open(hlog, 'w') as fh:
            fh.write('\n'.join(prev) + '\n')
        log.info('HEARTBEAT %s', entry_line)

    def public_check(self):
        log.info('PUBLIC_CHECK start (no private API calls, no orders)')
        self.load_pairs()
        P = self.state.get('positions', {})
        tk = self.tickers(list(P)) if P else {}
        rows = []
        for p, pos in P.items():
            t = tk.get(p) or {}
            bid = float(t.get('b', [0])[0])
            last = float(t.get('c', [0])[0])
            rows.append(dict(
                name=pos['name'], bid=bid, last=last, stop=pos['stop'], target=pos['target'],
                stop_status=f"unverified (txid {pos.get('stop_txid') or 'none'})",
            ))
            log.info('PUBLIC_CHECK %s bid=%.8g last=%.8g stop=%.8g target=%.8g', pos['name'], bid, last, pos['stop'], pos['target'])
        self.write_heartbeat_summary('public-check', rows, note='Kraken public ticker verified; private API not called.')
        return rows

    def observe(self):
        # Read-only verification against live Kraken account. Never places or cancels orders, never modifies state.json.
        log.info('OBSERVE start (read-only private API check, zero orders)')
        self.load_pairs()
        self.reconcile_bans()
        P = self.state.get('positions', {})
        tk = self.tickers(list(P)) if P else {}
        bal = self.k.private('Balance')
        rows = []
        for p, pos in P.items():
            t = tk.get(p) or {}
            bid = float(t.get('b', [0])[0])
            last = float(t.get('c', [0])[0])
            held = float(bal.get(pos['base'], 0))
            st_status = 'none'
            if pos.get('stop_txid'):
                o = self.k.private('QueryOrders', txid=pos['stop_txid'])[pos['stop_txid']]
                st_status = f"{o.get('status')} @ {o.get('descr', {}).get('price', pos['stop'])} ({pos['stop_txid']})"
            rows.append(dict(name=pos['name'], bid=bid, last=last, stop=pos['stop'], target=pos['target'], stop_status=st_status))
            log.info('OBSERVE %s held=%.8f (state %.8f) bid=%.8g last=%.8g stop=%.8g target=%.8g order=%s',
                     pos['name'], held, pos['vol'], bid, last, pos['stop'], pos['target'], st_status)
        self.write_heartbeat_summary('observe', rows, note='Read-only live Kraken check; no orders placed.')
        return rows

    def run_once(self):
        log.info('RUN_ONCE mode=%s gate=%s frac=%.2f max_open=%d', self.state['mode'], self.cfg['gate'], self.cfg['frac'], self.cfg['max_open'])
        self.load_pairs()
        self.reconcile_bans()
        if self.live:
            self.recover_pending()
            eq, cash, _ = self.account()
            log.info('ACCOUNT equity $%.2f cash $%.2f open %d', eq, cash, len(self.state['positions']))
        now = time.time()
        self.manage()
        hour = int(now // 3600)
        if hour != self.state.get('last_scan') and now % 3600 >= 20:
            late = now % 3600 > self.cfg['max_delay']
            self.scan_all(now, trade=not late)
            if late: log.info('scan ran late in the hour; observing only until next hourly close')
            self.state['last_scan'] = hour
        self.state['heartbeat'] = hst(time.time())
        self.save()
        # Collect post-pass summary
        P = self.state.get('positions', {})
        tk = self.tickers(list(P)) if P else {}
        rows = []
        for p, pos in P.items():
            t = tk.get(p) or {}
            bid = float(t.get('b', [0])[0])
            last = float(t.get('c', [0])[0])
            st_status = pos.get('stop_txid') or 'none'
            if self.live and pos.get('stop_txid'):
                try:
                    o = self.k.private('QueryOrders', txid=pos['stop_txid'])[pos['stop_txid']]
                    st_status = f"{o.get('status')} @ {o.get('descr', {}).get('price', pos['stop'])}"
                except Exception as ex:
                    st_status = f"err: {ex}"
            rows.append(dict(name=pos['name'], bid=bid, last=last, stop=pos['stop'], target=pos['target'], stop_status=st_status))
        self.write_heartbeat_summary('live-once' if self.live else 'dry-once', rows)

    def run(self):
        log.info('START mode=%s gate=%s frac=%.2f max_open=%d', self.state['mode'], self.cfg['gate'], self.cfg['frac'], self.cfg['max_open'])
        self.load_pairs()
        self.reconcile_bans()
        log.info('BAN LIST %s: banned forever %s; restricted %s',
                 self.bans.path, sorted(self.bans.data['banned']) or 'none', sorted(self.bans.data['restricted']) or 'none')
        if self.live:
            self.recover_pending()
            eq, cash, _ = self.account()
            log.info('ACCOUNT equity $%.2f cash $%.2f open %d', eq, cash, len(self.state['positions']))
        self.save()
        import threading
        def mgr():
            while True:
                time.sleep(60)
                try: self.manage()
                except Exception as ex: log.error('manager: %s', ex)
        threading.Thread(target=mgr, daemon=True).start()
        while True:
            now = time.time()
            try:
                if self.live and self.state['pending']:
                    with self.mlock: self.recover_pending()
                self.manage()
                hour = int(now // 3600)
                if hour != self.state.get('last_scan') and now % 3600 >= 20:
                    late = now % 3600 > self.cfg['max_delay']
                    self.scan_all(now, trade=not late)
                    if late: log.info('scan ran late in the hour; observing only until next hourly close')
                    self.state['last_scan'] = hour; self.save()
                self.state['heartbeat'] = hst(time.time()); self.save()
            except Exception:
                log.error('loop error: %s', traceback.format_exc())
            time.sleep(max(5, 60 - (time.time() - now)))


def config():
    live = os.environ.get('LIVE_TRADING_CONFIRM') == 'I_ACCEPT_RISK' and os.environ.get('DRY_RUN', '0') != '1'
    gate = os.environ.get('REGIME_GATE', 'btc30_or_sweepbig20')
    if gate not in S.GATES: raise SystemExit(f'unknown REGIME_GATE {gate}; choose {list(S.GATES)}')
    d = os.environ.get('KP_DIR') or os.environ.get('DATA_DIR') or os.path.join(ROOT, 'data', 'live' if live else 'dry')
    return dict(live=live, gate=gate, dir=d, frac=float(os.environ.get('TRADE_FRAC', '0.10')),
                max_open=int(os.environ.get('MAX_OPEN', '4')), min_kv=float(os.environ.get('MIN_KV30', '0')),
                max_chase_r=float(os.environ.get('MAX_CHASE_R', '0.5')), max_delay=int(os.environ.get('MAX_ENTRY_DELAY', '900')))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--once', action='store_true', help='one scan, no trading')
    ap.add_argument('--run-once', action='store_true', help='one full manage + hourly-scan pass (for scheduled runners)')
    ap.add_argument('--observe', action='store_true', help='read-only live account & stop verification, zero orders')
    ap.add_argument('--public-check', action='store_true', help='public ticker & state verification, no API keys')
    args = ap.parse_args()
    cfg = config()
    if args.observe or args.public_check:
        cfg['live'] = False
        cfg['read_only'] = True
    os.makedirs(cfg['dir'], exist_ok=True)
    setup_log(os.path.join(cfg['dir'], 'engine.log'))
    lock = open(os.path.join(cfg['dir'], 'engine.lock'), 'w')
    try:
        import fcntl
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    except OSError: raise SystemExit('another engine instance is running')
    if cfg['live'] or args.observe:
        for k in ('KRAKEN_API_KEY', 'KRAKEN_API_SECRET'):
            if not os.environ.get(k): raise SystemExit(f'{k} is not set')
    if (cfg['live'] or args.observe) and not os.path.exists(os.path.join(cfg['dir'], 'state.json')) and os.environ.get('KP_ALLOW_EMPTY_STATE') != '1':
        raise SystemExit(f"no state.json in {cfg['dir']}; copy the current state.json and banned.json there first "
                         "(or set KP_ALLOW_EMPTY_STATE=1 to start a brand-new account)")
    eng = Engine(cfg)
    if args.public_check:
        eng.public_check()
        return
    if args.observe:
        eng.observe()
        return
    if args.run_once:
        eng.run_once()
        return
    if args.once:
        w = eng.scan_all(trade=False)
        for x in w[:25]: print(json.dumps(x, default=float))
        return
    eng.run()


if __name__ == '__main__':
    main()
