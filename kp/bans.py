import os, json, time, datetime, logging, threading

log = logging.getLogger('kp')
HST = datetime.timezone(datetime.timedelta(hours=-10))
ALIAS = {'XBT': 'BTC', 'XXBT': 'BTC', 'XDG': 'DOGE', 'XXDG': 'DOGE', 'XETH': 'ETH'}

# Coins Kraken refuses for this account (Hawaii). Seeded from validate=true checks on 2026-12-29.
HAWAII_RESTRICTED = {
    'GRASS': 'EAccount:Invalid permissions:GRASS trading restricted for US:HI.',
    'GENIUS': 'EAccount:Invalid permissions:GENIUS trading restricted for US:HI.',
    'KMNO': 'EAccount:Invalid permissions:KMNO trading restricted for US:HI.',
    'YB': 'EAccount:Invalid permissions:YB trading restricted for US:HI.',
    'PONS': 'EAccount:Invalid permissions:PONS trading restricted for US:HI.',
}


def norm(sym):
    """Normalize a coin symbol (display or Kraken base code) so bans match across all quote pairs."""
    if sym is None: return ''
    s = str(sym).upper().strip()
    if '/' in s: s = s.split('/')[0]
    return ALIAS.get(s, s)


def now_hst():
    return datetime.datetime.now(HST).strftime('%Y-%m-%d %H:%M:%S HST')


class BanList:
    """Persistent ban file: {"banned": {COIN: {...}}, "restricted": {COIN: {...}}}.

    banned     = coins whose trade closed at a net loss; never traded again.
    restricted = coins Kraken blocks for this account/region; skipped.
    """

    def __init__(self, path):
        self.path = path
        self.lock = threading.RLock()
        self.data = {'banned': {}, 'restricted': {}}
        self._mtime = None
        self.load()
        self._seed_restricted()

    def load(self):
        with self.lock:
            if not os.path.exists(self.path):
                return
            try:
                m = os.path.getmtime(self.path)
                with open(self.path) as f: d = json.load(f)
                self.data = {'banned': {norm(k): v for k, v in (d.get('banned') or {}).items()},
                             'restricted': {norm(k): v for k, v in (d.get('restricted') or {}).items()}}
                self._mtime = m
            except Exception as ex:
                # Never silently forget bans: keep what is in memory and do not overwrite the file.
                log.error('BAN file %s unreadable (%s); keeping %d bans in memory', self.path,
                          ex, len(self.data['banned']))

    def reload_if_changed(self):
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            return
        if m != self._mtime: self.load()

    def save(self):
        with self.lock:
            tmp = self.path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(self.data, f, indent=1, default=float); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, self.path)
            self._mtime = os.path.getmtime(self.path)

    def _seed_restricted(self):
        changed = not os.path.exists(self.path)
        for c, why in HAWAII_RESTRICTED.items():
            if c not in self.data['restricted']:
                self.data['restricted'][c] = dict(coin=c, reason=why, time=now_hst())
                changed = True
        if changed: self.save()

    def is_banned(self, *syms):
        return any(norm(s) in self.data['banned'] for s in syms if s)

    def is_restricted(self, *syms):
        return any(norm(s) in self.data['restricted'] for s in syms if s)

    def blocked(self, *syms):
        """Return 'banned', 'restricted' or None."""
        if self.is_banned(*syms): return 'banned'
        if self.is_restricted(*syms): return 'restricted'
        return None

    def ban(self, coin, reason, pnl, pair=None, base=None, why=None):
        """Add coin (forever). Returns True if newly banned."""
        c = norm(coin)
        with self.lock:
            self.reload_if_changed()
            if c in self.data['banned']: return False
            self.data['banned'][c] = dict(coin=c, base=base, pair=pair, reason=reason, why=why,
                                          pnl_usd=round(float(pnl), 6), time=now_hst())
            self.save()
        log.info('BANNED %s forever (%s, net pnl $%.2f)', c, reason, float(pnl))
        return True

    def restrict(self, coin, reason, pair=None):
        c = norm(coin)
        with self.lock:
            self.reload_if_changed()
            if c in self.data['restricted']: return False
            self.data['restricted'][c] = dict(coin=c, pair=pair, reason=reason, time=now_hst())
            self.save()
        log.info('RESTRICTED %s added (%s)', c, reason)
        return True
