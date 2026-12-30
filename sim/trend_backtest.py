"""趋势做法的纯程序回测（收敛后带量突破进场、严格止损、不设止盈、趋势坏了才走）。不调用模型，不下真实订单。

  python -m sim.trend_backtest --data <缓存目录> [--period confirm] [--out trades.pkl]
  python -m sim.trend_backtest --data <缓存目录> --bar 86400 --begin 0 --end <秒>    # 第 14 节：日线、自定时间段
  python -m sim.trend_backtest --data <缓存目录> --bar 86400 --begin 0 --end <秒> --long-only --week 1    # 第 16 节

规则见 SMF_PROPOSAL.md 第 11 节，跑之前已写死。用 4 小时 K 线，由 1 小时数据合成。
默认跑最近一年；--period confirm 跑更早两年，只用于规则不变的最后确认。规则只按做多写，做空用镜像行情跑同一段代码。
基准：同品种同方向，信号之后 30 天内随机进场，止损距离按 ATR 相同，持有同样多根。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .setup_backtest import CHOOSE_START, CONFIRM_START, COST_BPS, END, ci, mirror

BAR = 14400
ZONE = 12                # 收敛区根数
BEFORE = 36              # 收敛区之前用来比较的根数
SHRINK = 0.5             # 收敛区高度最多是之前那段的多少
FAST, SLOW = 20, 60      # 均线


def bars(f: pd.DataFrame, bar: int = BAR) -> pd.DataFrame:
    """把数据合成 bar 秒一根（默认 1 小时合成 4 小时），只保留凑满的；数据本身就是这个周期时原样通过。"""
    need = max(1, bar // int(f.time.diff().median()))
    b = f.groupby(f.time // bar * bar).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        tick_volume=("tick_volume", "sum"), taker_buy_volume=("taker_buy_volume", "sum"), n=("open", "size"))
    b = b[b.n == need].drop(columns="n").rename_axis("time").reset_index()
    b["atr"] = (b.high - b.low).rolling(14).mean()
    return b


def ema(close: pd.Series, span: int) -> np.ndarray:
    return close.ewm(span=span, adjust=False).mean().to_numpy(float)


def weekly_up(g: pd.DataFrame) -> np.ndarray:
    """每根日线对应一个真假：上一个已走完的周，周线收盘在 EMA60 之上且 EMA20 在 EMA60 之上。
    本周还没走完不能用；走完的周不足 120 个时一律算假。"""
    week = (g.time + 3 * 86400) // 604800            # 周一到周日算一周
    c = g.groupby(week).close.last()
    ok = pd.Series((c.to_numpy(float) > ema(c, SLOW)) & (ema(c, FAST) > ema(c, SLOW)), index=c.index)
    ok.iloc[:SLOW * 2 - 1] = False
    return week.map(ok.shift(1, fill_value=False)).to_numpy(bool)


def find(g: pd.DataFrame) -> list[dict]:
    """逐根只用已收盘数据找做多信号，在下一根开盘进场。"""
    H, L, C, V = (g[c].to_numpy(float) for c in ("high", "low", "close", "tick_volume"))
    fast, slow = ema(g.close, FAST), ema(g.close, SLOW)
    out = []
    for j in range(SLOW * 3, len(g) - 1):
        a = j - ZONE
        top, bottom = H[a:j].max(), L[a:j].min()
        if not (C[j] > slow[j] and fast[j] > slow[j]):
            continue
        if top - bottom > SHRINK * (H[a - BEFORE:a].max() - L[a - BEFORE:a].min()):
            continue
        if C[j] > top and V[j] > V[j - 20:j].mean():
            out.append(dict(j=j, sl=bottom))
    return out


def settle(O, L, C, slow, i: int, sl: float) -> tuple[float, int, str] | None:
    """i 根开盘买入，不设止盈。碰到止损按止损走（跳空按开盘）；收盘跌破慢均线按收盘走。返回 (毛 R, 出场根, 原因)。"""
    e = O[i]
    risk = e - sl
    if risk <= 0:
        return None
    for n in range(i, len(O)):
        if L[n] <= sl:
            return (min(sl, O[n]) - e) / risk, n, "止损"
        if C[n] < slow[n]:
            return (C[n] - e) / risk, n, "趋势坏了"
    return (C[-1] - e) / risk, len(O) - 1, "未结束"


def run(job) -> list[dict]:
    path, begin, end, bar, week, long_only = job
    f = pd.read_pickle(path)
    f = f[(f.time >= begin - 60 * 86400) & (f.time < end)].reset_index(drop=True)
    if len(f) < 1000:
        return []
    rng, rows, fee = np.random.default_rng(7), [], COST_BPS / 1e4
    for side, h in (("多", f),) if long_only else (("多", f), ("空", mirror(f))):
        g = bars(h, bar)
        up = weekly_up(g) if week else None
        O, L, C, A, T = (g[c].to_numpy(float) for c in ("open", "low", "close", "atr", "time"))
        slow, free = ema(g.close, SLOW), 0
        for s in find(g):
            i = s["j"] + 1
            if i < free or T[i] < begin:
                continue                             # 同一时间只拿一单
            if week and up[s["j"]] != (week > 0):
                continue                             # 周线方向不符
            r = settle(O, L, C, slow, i, s["sl"])
            if r is None:
                continue
            free, held, risk = r[1] + 1, r[1] - i + 1, (O[i] - s["sl"]) / A[s["j"]]
            base = []
            for x in rng.integers(i, min(len(g) - held, i + 180) + 1, 40):
                stop = O[x] - risk * A[x - 1]
                hit = np.nonzero(L[x:x + held] <= stop)[0]
                out = min(stop, O[x + hit[0]]) if len(hit) else C[x + held - 1]
                base.append((out - O[x]) / (risk * A[x - 1]) - fee * abs(O[x]) / (risk * A[x - 1]))
            rows.append(dict(sym=Path(path).stem, t=int(T[i]), side=side, sl=s["sl"], held=held, why=r[2],
                             gross=r[0], R=r[0] - fee * abs(O[i]) / (O[i] - s["sl"]), base=float(np.mean(base))))
    return rows


def report(d: pd.DataFrame):
    if d.empty:
        print("0 笔")
        return
    for side, s in (("合计", d), ("多", d[d.side == "多"]), ("空", d[d.side == "空"])):
        print(f"{side} n={len(s):4d} 胜率 {(s.R > 0).mean():.0%} 平均持有 {s.held.mean():.0f} 根 "
              f"净R {ci(s.R, s.t)}  毛R {s.gross.mean():+.3f}  中位 {s.R.median():+.2f}  赢过随机 {ci(s.R - s.base, s.t)}")
    print("出场:", d.why.value_counts().to_dict(), " 有信号的币:", d.sym.nunique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--period", choices=("choose", "confirm"), default="choose")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--bar", type=int, default=BAR, help="一根 K 线的秒数")
    ap.add_argument("--begin", type=int, help="起始秒，给了就不按 --period")
    ap.add_argument("--end", type=int)
    ap.add_argument("--long-only", action="store_true")
    ap.add_argument("--week", type=int, choices=(0, 1, -1), default=0, help="1 只在周线向上时做，-1 只在周线不向上时做")
    a = ap.parse_args()
    span = (CHOOSE_START, END) if a.period == "choose" else (CONFIRM_START, CHOOSE_START)
    if a.begin is not None:
        span = (a.begin, a.end or END)
    jobs = [(str(p), *span, a.bar, a.week, a.long_only) for p in sorted(a.data.glob("*.pkl"))]
    with ProcessPoolExecutor(6) as pool:
        d = pd.DataFrame([r for x in pool.map(run, jobs) for r in x])
    if a.out:
        d.to_pickle(a.out)
    report(d)


if __name__ == "__main__":
    main()
