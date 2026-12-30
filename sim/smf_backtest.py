"""SMF 路径的纯程序回测，不调用模型，不下真实订单。规则见 SMF_PROPOSAL.md 第 9 节，跑之前已写死。

  python -m sim.smf_backtest --data <缓存目录> [--out trades.pkl]

单边 → 第一根信号K（逆势，只观察）→ 震荡收敛 → 第二根信号K（顺势放量收在区间外）→ 下一根开盘进场。
只跑最近一年；更早两年留作最后确认，这里故意不提供入口。
规则只按做多写，做空用镜像行情跑同一段代码。基准与 setup_backtest 相同：信号之后 30 天内随机进场。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .setup_backtest import CHOOSE_START, COST_BPS, END, MAX_HOLD, big_bars, ci, mirror
from .structure import _swings

ABRUPT = 2.0             # 实体和成交量各自至少是前 20 根中位数的几倍
RANGE_BARS = 24          # 震荡至少多少根
S1_EXPIRE = 120          # 第一根信号K多少根后作废
CHASE_ATR = 1.0          # 收盘离区间上沿超过这么多 ATR 就不追
MIN_RR = 2.0


def find(f: pd.DataFrame) -> list[dict]:
    """逐根只用已收盘数据找做多机会，在下一根开盘进场。"""
    O, H, L, C, V, A, T = (f[c].to_numpy(float) for c in
                           ("open", "high", "low", "close", "tick_volume", "atr", "time"))
    body, delta = np.abs(C - O), 2 * f.taker_buy_volume.to_numpy(float) - V
    big = big_bars(f)
    bt = big.time.to_numpy()
    out, s1, k_old, up = [], None, -1, False
    for j in range(330, len(f) - 1):
        k = int(np.searchsorted(bt + 14400, T[j] + 3600, side="right"))
        if k != k_old:
            k_old = k
            sw = _swings(big.iloc[max(0, k - 80):k].reset_index(drop=True))
            hs, ls = [p for _, t, p in sw if t == "H"], [p for _, t, p in sw if t == "L"]
            up = len(hs) >= 2 and len(ls) >= 2 and hs[-1] > hs[-2] and ls[-1] > ls[-2]
        mb = np.median(body[j - 20:j])
        abrupt = mb > 0 and body[j] >= ABRUPT * mb and V[j] >= ABRUPT * np.median(V[j - 20:j])
        if abrupt and C[j] < O[j]:
            s1 = j                                  # 第一根信号K：只观察，不交易
            continue
        if s1 is not None and j - s1 > S1_EXPIRE:
            s1 = None
        a = (s1 or 0) + 1
        if s1 is None or j - a < RANGE_BARS or not up or not A[j] > 0:
            continue
        rh, rl = H[a:j].max(), L[a:j].min()
        if not (abrupt and C[j] > O[j] and C[j] > rh and delta[j] > 0):
            continue
        s1, mid = None, (a + j) // 2                # 第二根信号K用掉第一根，不管最后做不做
        if H[mid:j].max() - L[mid:j].min() >= H[a:mid].max() - L[a:mid].min():
            continue
        if C[j] - rh > CHASE_ATR * A[j]:
            continue
        out.append(dict(j=j, sl=L[j], tp=rh + (rh - rl), back=rh))
    return out


def settle(O, H, L, C, i: int, sl: float, tp: float, back: float) -> tuple[float, int, str] | None:
    """i 根开盘买入；同一根同时碰到止损止盈按止损算；收盘跌回 back 以下按收盘离场。返回 (毛 R, 出场根, 原因)。"""
    e = O[i]
    risk = e - sl
    if risk <= 0 or tp - e < MIN_RR * risk:
        return None
    last = min(i + MAX_HOLD, len(O)) - 1
    for n in range(i, last + 1):
        if L[n] <= sl:
            return (min(sl, O[n]) - e) / risk, n, "止损"
        if H[n] >= tp:
            return (max(tp, O[n]) - e) / risk, n, "止盈"
        if C[n] < back:
            return (C[n] - e) / risk, n, "跌回区间"
    return (C[last] - e) / risk, last, "到时"


def run(job) -> list[dict]:
    path, begin, end = job
    f = pd.read_pickle(path)
    f = f[(f.time >= begin - 30 * 86400) & (f.time < end)].reset_index(drop=True)
    if len(f) < 1000:
        return []
    rng, rows, fee = np.random.default_rng(7), [], COST_BPS / 1e4
    for side, g in (("多", f), ("空", mirror(f))):
        O, H, L, C, A, T = (g[c].to_numpy(float) for c in ("open", "high", "low", "close", "atr", "time"))
        for s in find(g):
            i = s["j"] + 1
            r = settle(O, H, L, C, i, s["sl"], s["tp"], s["back"])
            if r is None or T[i] < begin or i + MAX_HOLD > len(g):
                continue
            atr = A[s["j"]]
            risk, gain, drop = (O[i] - s["sl"]) / atr, (s["tp"] - O[i]) / atr, (O[i] - s["back"]) / atr
            base = []
            for x in rng.integers(i, min(len(g) - MAX_HOLD, i + 720) + 1, 40):
                a = A[x - 1]
                q = settle(O, H, L, C, x, O[x] - risk * a, O[x] + gain * a, O[x] - drop * a)
                if q:
                    base.append(q[0] - fee * abs(O[x]) / (risk * a))
            rows.append(dict(sym=Path(path).stem, t=int(T[i]), side=side, sl=s["sl"], tp=s["tp"], back=s["back"],
                             rr=gain / risk, gross=r[0], why=r[2],
                             R=r[0] - fee * abs(O[i]) / (risk * atr), base=float(np.mean(base))))
    return rows


def report(d: pd.DataFrame):
    if d.empty:
        print("0 笔")
        return
    for side, s in (("合计", d), ("多", d[d.side == "多"]), ("空", d[d.side == "空"])):
        print(f"{side} n={len(s):4d} 胜率 {(s.R > 0).mean():.0%} 平均盈亏比 {s.rr.mean():.2f} "
              f"净R {ci(s.R, s.t)}  毛R {s.gross.mean():+.3f}  赢过随机 {ci(s.R - s.base, s.t)}")
    print("出场:", d.why.value_counts().to_dict(), " 有信号的币:", d.sym.nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    jobs = [(str(p), CHOOSE_START, END) for p in sorted(a.data.glob("*.pkl"))]
    with ProcessPoolExecutor(6) as pool:
        d = pd.DataFrame([r for x in pool.map(run, jobs) for r in x])
    if a.out:
        d.to_pickle(a.out)
    report(d)


if __name__ == "__main__":
    main()
