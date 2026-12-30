"""固定形态的纯程序回测，不调用模型，不下真实订单。

  python -m sim.setup_backtest --data <缓存目录> --period choose    # 最近一年：检验条件
  python -m sim.setup_backtest --data <缓存目录> --period confirm   # 更早两年：只做最后确认

A 顺势回调；B 确认突破后的第一次回踩。规则只按做多写，做空用价格取负的镜像行情跑同一段代码，保证对称。
每种形态都跑"只看 PA"和"PA + 订单流"两版，用来看订单流有没有贡献。
基准：同品种、同方向、同样的止损止盈距离（按 ATR），在信号之后 30 天内随机时刻进场，用来扣掉行情本身的涨跌。
只取信号之后：信号之前那段涨跌正是形态成立的原因，取进来会把基准抬高。
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .structure import _swings

SYMBOLS = ("BTC ETH SOL BNB XRP DOGE ADA LINK AVAX PEPE ZEC NEAR "
           "LTC BCH DOT UNI AAVE ATOM ETC FIL ARB OP SUI TRX").split()
END = 1798200000 // 14400 * 14400
CHOOSE_START = END - 365 * 86400
CONFIRM_START = CHOOSE_START - 730 * 86400
COST_BPS = 12.0          # 来回：手续费 5bp + 滑点 1bp，两边
MAX_HOLD = 80
RETRACE = (0.30, 0.70)
MIN_RR = 1.5             # 只用于 A
STOP_PAD = 0.1           # A 的止损放在回调低点外多少 ATR
RETEST_BARS = 24
BREAK_VOL = 1.5
EDGE_ATR = 0.5


def mirror(f: pd.DataFrame) -> pd.DataFrame:
    return f.assign(open=-f.open, close=-f.close, high=-f.low, low=-f.high,
                    taker_buy_volume=f.tick_volume - f.taker_buy_volume)


def big_bars(f: pd.DataFrame) -> pd.DataFrame:
    b = f.groupby(f.time // 14400 * 14400).agg(high=("high", "max"), low=("low", "min"), n=("open", "size"))
    return b[b.n == 4].rename_axis("time").reset_index()


def find(f: pd.DataFrame) -> list[dict]:
    """逐根只用已收盘数据找做多机会，在下一根开盘进场。"""
    O, H, L, C, V, A, T = (f[c].to_numpy(float) for c in
                           ("open", "high", "low", "close", "tick_volume", "atr", "time"))
    delta = 2 * f.taker_buy_volume.to_numpy(float) - V
    imb = np.divide(delta, V, out=np.zeros_like(V), where=V > 0)
    cv, cd = np.concatenate([[0], V.cumsum()]), np.concatenate([[0], delta.cumsum()])
    big = big_bars(f)
    bt = big.time.to_numpy()
    out, seen_a, broken, wait = [], set(), set(), None
    k_old, swings = -1, []
    for j in range(330, len(f) - 1):
        k = int(np.searchsorted(bt + 14400, T[j] + 3600, side="right"))
        if k != k_old:
            k_old, first = k, max(0, k - 80)
            swings = [(int(bt[first + i]) + 14400, t, p)
                      for i, t, p in _swings(big.iloc[first:k].reset_index(drop=True))]
        highs, lows = [s for s in swings if s[1] == "H"], [s for s in swings if s[1] == "L"]
        if len(highs) < 2 or len(lows) < 2 or not A[j] > 0:
            continue
        (ht, _, hi), lo = highs[-1], lows[-1][2]

        # ---- B：先登记确认突破，再等第一次回踩 ----
        if wait is None and ht not in broken and C[j] > hi and C[j - 1] > hi:
            broken.add(ht)
            if C[j - 2] <= hi:
                vol = V[j - 1:j + 1].mean()
                flow = vol >= BREAK_VOL * np.median(V[j - 21:j - 1]) and delta[j - 1:j + 1].sum() > 0
                wait = dict(bar=j, level=hi, height=hi - lo, vol=vol, flow=flow)
        elif wait is not None:
            level = wait["level"]
            if C[j] < level or j - wait["bar"] > RETEST_BARS:
                wait = None
            elif L[j] <= level + EDGE_ATR * A[j] and C[j] > O[j]:
                out.append(dict(setup="B", j=j, sl=level - EDGE_ATR * A[j], tp=level + wait["height"],
                                flow=bool(wait["flow"] and V[j] < wait["vol"])))
                wait = None

        # ---- A：上升结构里的回调 ----
        before = [s for s in lows if s[0] < ht]
        if not before or ht in seen_a or not (hi > highs[-2][2] and lo > lows[-2][2]):
            continue
        lt, _, start = before[-1]
        if C[j] < lo and C[j - 1] < lo:
            continue
        a, b = int(np.searchsorted(T, lt)), int(np.searchsorted(T, ht))
        if a < 1 or j - b < 2 or b - a < 2 or H[b:j + 1].max() > hi:
            continue
        pull = L[b:j + 1].min()
        if not RETRACE[0] <= (hi - pull) / (hi - start) <= RETRACE[1]:
            continue
        if not (C[j - 1] < C[j - 3] and C[j] > H[j - 1] and C[j] - L[j] >= (H[j] - L[j]) * 2 / 3):
            continue
        sl = pull - STOP_PAD * A[j]
        if (hi - C[j]) < MIN_RR * (C[j] - sl):
            continue
        up_v, up_d = (cv[b] - cv[a]) / (b - a), cd[b] - cd[a]
        dn_v, dn_d = (cv[j] - cv[b]) / (j - b), cd[j] - cd[b]
        flow = (dn_v < up_v and imb[j] > max(0, np.median(imb[j - 20:j]))
                and -dn_d <= max(up_d, 0) and cd[j + 1] > cd[j - 18:j + 1].min())
        seen_a.add(ht)
        out.append(dict(setup="A", j=j, sl=sl, tp=hi, flow=bool(flow)))
    return out


def settle(O, H, L, C, i: int, sl: float, tp: float) -> tuple[float, int] | None:
    """i 根开盘买入；同一根同时碰到止损止盈，按止损算。返回 (毛 R, 出场根)。"""
    e = O[i]
    risk = e - sl
    if risk <= 0 or tp <= e:
        return None
    last = min(i + MAX_HOLD, len(O)) - 1
    for n in range(i, last + 1):
        if L[n] <= sl:
            return (min(sl, O[n]) - e) / risk, n
        if H[n] >= tp:
            return (max(tp, O[n]) - e) / risk, n
    return (C[last] - e) / risk, last


def run(job) -> list[dict]:
    path, begin, end = job
    f = pd.read_pickle(path)
    f = f[(f.time >= begin - 30 * 86400) & (f.time < end)].reset_index(drop=True)
    if len(f) < 1000:
        return []
    rng, rows = np.random.default_rng(7), []
    for side, g in (("多", f), ("空", mirror(f))):
        O, H, L, C, A, T = (g[c].to_numpy(float) for c in ("open", "high", "low", "close", "atr", "time"))
        for s in find(g):
            i = s["j"] + 1
            r = settle(O, H, L, C, i, s["sl"], s["tp"])
            if r is None or T[i] < begin or i + MAX_HOLD > len(g):
                continue
            atr, risk, gain = A[s["j"]], O[i] - s["sl"], s["tp"] - O[i]
            fee = COST_BPS / 1e4
            base = []
            for x in rng.integers(i, min(len(g) - MAX_HOLD, i + 720) + 1, 40):
                q = settle(O, H, L, C, x, O[x] - risk / atr * A[x - 1], O[x] + gain / atr * A[x - 1])
                if q:
                    base.append(q[0] - fee * abs(O[x]) / (risk / atr * A[x - 1]))
            rows.append(dict(sym=Path(path).stem, t=int(T[i]), side=side, setup=s["setup"], flow=s["flow"],
                             rr=gain / risk, gross=r[0], R=r[0] - fee * abs(O[i]) / risk, base=float(np.mean(base))))
    return rows


def ci(x: pd.Series, t: pd.Series) -> str:
    """各币同涨同跌，所以误差按周聚类。"""
    if len(x) < 2:
        return "样本不足"
    m = x.mean()
    half = 1.96 * np.sqrt(((x - m).groupby(t // 604800).sum() ** 2).sum()) / len(x)
    return f"{m:+.3f} [{m - half:+.3f}, {m + half:+.3f}]"


def report(d: pd.DataFrame):
    for setup in ("A", "B"):
        for name, g in (("只看PA", d[d.setup == setup]), ("PA+订单流", d[(d.setup == setup) & d.flow]),
                        ("订单流不符", d[(d.setup == setup) & ~d.flow])):
            print(f"\n{setup} {name}: {len(g)} 笔  胜率 {(g.R > 0).mean():.0%}  平均盈亏比 {g.rr.mean():.2f}")
            for side, s in (("合计", g), ("多", g[g.side == "多"]), ("空", g[g.side == "空"])):
                print(f"  {side} n={len(s):4d} 净R {ci(s.R, s.t)}  毛R {s.gross.mean():+.3f}  赢过随机 {ci(s.R - s.base, s.t)}")


def download(folder: Path):
    from .paper_replay import history
    folder.mkdir(parents=True, exist_ok=True)

    def one(s):
        p = folder / f"{s}.pkl"
        for attempt in range(3):
            if p.exists():
                return
            try:
                f = history(s + "USDT", "1h", CONFIRM_START - 30 * 86400)
                f[f.time < END].reset_index(drop=True).to_pickle(p)
            except Exception as exc:
                if attempt == 2:
                    print(s, "下载失败", type(exc).__name__, str(exc)[:100])
                time.sleep(2)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, SYMBOLS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--period", choices=("download", "choose", "confirm"), required=True)
    a = ap.parse_args()
    if a.period == "download":
        download(a.data)
        for p in sorted(a.data.glob("*.pkl")):
            f = pd.read_pickle(p)
            print(p.stem, len(f), "缺口", int((f.time.diff().dropna() != 3600).sum()), end=" | ")
        return
    span = (CHOOSE_START, END) if a.period == "choose" else (CONFIRM_START, CHOOSE_START)
    jobs = [(str(p), *span) for p in sorted(a.data.glob("*.pkl"))]
    with ProcessPoolExecutor(6) as pool:
        rows = [r for x in pool.map(run, jobs) for r in x]
    report(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
