"""Decrypt state, run one private engine pass, and persist only encrypted state."""
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODES = {"auto", "observe", "public-check", "live"}
MIN_INTERVAL = 180


def main():
    report = {"mode": "unknown", "open": "unknown", "result": "failure", "skipped": False}
    work = None
    code = 1
    try:
        os.umask(0o077)
        from state_crypto import (
            STATE_FILES, REQUIRED, ALLOWED_ENCRYPTED, encrypt, decrypt, cipher,
        )
        key = os.environ.get("STATE_KEY", "").strip()
        cipher(key)
        state_repo = Path(os.environ.get("STATE_REPO", str(ROOT / "state_dir"))).resolve()
        cache_dir = Path(os.environ.get("MARKET_CACHE", str(ROOT / "market_cache"))).resolve()
        work = Path(tempfile.mkdtemp(prefix="spot-private-", dir=os.environ.get("RUNNER_TEMP")))
        private = work / "data"
        private.mkdir(mode=0o700)

        def git(*args):
            return subprocess.run(
                ["git", "-C", str(state_repo), *args],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            ).stdout

        def read_encrypted(name):
            return decrypt((state_repo / (name + ".enc")).read_bytes(), name, key)

        def write_encrypted(name, data):
            token = encrypt(data, name, key)
            if decrypt(token, name, key) != data:
                raise RuntimeError("encryption verification failed")
            (state_repo / (name + ".enc")).write_bytes(token)

        tracked = [p.decode() for p in git("ls-files", "-z").split(b"\0") if p]
        if set(tracked) - ALLOWED_ENCRYPTED:
            raise RuntimeError("unexpected files on state branch")
        for entry in state_repo.iterdir():
            if entry.name == ".git":
                continue
            if entry.name not in ALLOWED_ENCRYPTED or entry.is_symlink() or not entry.is_file():
                raise RuntimeError("unexpected files on state branch")

        original = {}
        for name in STATE_FILES:
            p = state_repo / (name + ".enc")
            if p.exists():
                original[name] = read_encrypted(name)
                (private / name).write_bytes(original[name])
            elif name in REQUIRED:
                raise RuntimeError("missing required state")

        def count():
            try:
                return str(len(json.loads((private / "state.json").read_bytes())["positions"]))
            except Exception:
                return "unknown"

        report["open"] = count()
        requested = (os.environ.get("REQ_MODE") or "auto").strip()
        if requested not in MODES:
            raise RuntimeError("unknown mode")
        mode = original["ENABLED"].decode().strip() if requested == "auto" else requested
        if mode not in MODES - {"auto"}:
            raise RuntimeError("unknown mode")
        report["mode"] = mode

        def commit_and_push():
            # Build a fresh index containing only the encrypted allowlist.
            git("rm", "-r", "-q", "--cached", "--ignore-unmatch", "--", ".")
            files = []
            for p in sorted(state_repo.iterdir()):
                if p.name == ".git":
                    continue
                if p.name not in ALLOWED_ENCRYPTED or p.is_symlink() or not p.is_file():
                    raise RuntimeError("unexpected files on state branch")
                files.append(p.name)
            git("add", "-f", "--", *files)
            staged = [p.decode() for p in git("ls-files", "-z").split(b"\0") if p]
            if set(staged) != set(files):
                raise RuntimeError("unexpected staged files")
            git("-c", "user.name=github-actions[bot]",
                "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
                "commit", "-q", "-m", "Update encrypted state")
            git("push", "-q", "origin", "HEAD:refs/heads/state")

        now = time.time()
        last_path = state_repo / "last_run.enc"
        if last_path.exists():
            last = float(json.loads(read_encrypted("last_run"))["started"])
            if now - last < MIN_INTERVAL:
                report["skipped"] = True
                report["result"] = "success"
                return 0

        write_encrypted("last_run", json.dumps({
            "started": now, "run_id": os.environ.get("GITHUB_RUN_ID", "")
        }).encode())
        # Record the start before running, so even a crashed run triggers the guard.
        commit_and_push()

        cache_file = cache_dir / "market.tar.enc"
        if cache_file.exists():
            try:
                raw = decrypt(cache_file.read_bytes(), "market-cache", key)
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
                    for member in tf:
                        parts = Path(member.name).parts
                        if (not parts or parts[0] not in ("daily.pkl", "candles")
                                or ".." in parts or Path(member.name).is_absolute()
                                or not member.isfile()):
                            continue
                        dest = private.joinpath(*parts)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tf.extractfile(member) as src, open(dest, "wb") as out:
                            shutil.copyfileobj(src, out)
            except Exception:
                # Market data cache is disposable and can be rebuilt.
                (private / "daily.pkl").unlink(missing_ok=True)
                shutil.rmtree(private / "candles", ignore_errors=True)

        env = os.environ.copy()
        for name in ("STATE_KEY", "GITHUB_TOKEN", "GH_TOKEN", "GH_SECRETS_TOKEN",
                     "LIVE_TRADING_CONFIRM", "KP_ALLOW_EMPTY_STATE"):
            env.pop(name, None)
        env["KP_DIR"] = str(private)
        has_keys = bool(env.get("KRAKEN_API_KEY") and env.get("KRAKEN_API_SECRET"))
        effective = mode
        if mode == "observe" and not has_keys:
            effective = "public-check"
        if effective == "live" and not has_keys:
            raise RuntimeError("missing exchange credentials")
        if effective == "live":
            # The encrypted control flag is authoritative for live trading.
            if original["ENABLED"].decode().strip() != "live":
                raise RuntimeError("live trading is disabled")
            env["LIVE_TRADING_CONFIRM"] = "I_ACCEPT_RISK"
            arg = "--run-once"
        elif effective == "observe":
            arg = "--observe"
        else:
            env.pop("KRAKEN_API_KEY", None)
            env.pop("KRAKEN_API_SECRET", None)
            arg = "--public-check"
        report["mode"] = effective

        proc = None

        def stop(signum, frame):
            raise InterruptedError("run interrupted")

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        engine_ok = False
        try:
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "main.py"), arg],
                cwd=str(ROOT), env=env,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            engine_ok = proc.wait(timeout=int(os.environ.get("ENGINE_TIMEOUT", "660"))) == 0
        except BaseException:
            engine_ok = False
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()

        report["open"] = count()

        # Preserve trading state even after a failed pass: an order may already
        # have been placed before the failure.
        changed = {}
        for name in STATE_FILES:
            p = private / name
            if p.is_symlink():
                raise RuntimeError("unexpected state symlink")
            if p.exists():
                changed[name] = p.read_bytes()
            elif name in REQUIRED:
                raise RuntimeError("required state disappeared")
            elif name in original and name != "PAUSE_NEW_ENTRIES":
                raise RuntimeError("state disappeared")

        for name in ("state.json", "banned.json", "watchlist.json"):
            if name in changed:
                json.loads(changed[name])

        for name in STATE_FILES:
            target = state_repo / (name + ".enc")
            if name in changed:
                if changed[name] != original.get(name):
                    write_encrypted(name, changed[name])
            else:
                target.unlink(missing_ok=True)
        commit_and_push()

        if engine_ok:
            try:
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:") as tf:
                    for name in ("daily.pkl", "candles"):
                        base = private / name
                        candidates = [base] if base.is_file() else (
                            sorted(base.rglob("*")) if base.is_dir() else []
                        )
                        for p in candidates:
                            if p.is_file() and not p.is_symlink():
                                tf.add(p, arcname=str(p.relative_to(private)), recursive=False)
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(encrypt(buf.getvalue(), "market-cache", key))
            except Exception:
                cache_file.unlink(missing_ok=True)
            report["result"] = "success"
            code = 0
        return code
    except BaseException:
        report["result"] = "failure"
        return 1
    finally:
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
        line = (
            f"mode={report['mode']} open_positions={report['open']} "
            f"result={report['result']}"
        )
        if report["skipped"]:
            line += " skipped=true"
        print(line, flush=True)
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            try:
                with open(summary, "a") as f:
                    f.write(line + "\n")
            except OSError:
                pass


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    # The imports above are standard-library only; fail privately if anything escapes.
    try:
        result = main()
    except BaseException:
        print("mode=unknown open_positions=unknown result=failure")
        result = 1
    sys.exit(result)
