"""市场结构（程序计算，无未来函数）：大周期高低点、关键位是否真破、涨跌两段的量，以及开仓方向核对。

模型只负责比较多空、估胜率；结构是事实，不由模型自己改标签决定。
"""
from __future__ import annotations
from dataclasses import dataclass

import pandas as pd

from .prompt import fmt_price, fmt_vol

UP, DOWN, MIXED = "上升", "下降", "混合"
PIVOT_K = 2             # 高低点左右各需几根大周期 K 线确认
PIVOT_ATR = 1.5         # 相邻高低点至少相差多少 ATR
FOLLOW_CLOSES = 2       # 连续几根当前周期收盘站在关键位外才算真突破（突破 + 跟随）
FAILED_BARS = 10        # 刺破后收回，多少根以内仍算有效的假突破
EDGE = 1 / 3            # 结构混合时，限价单只能挂在区间靠边的这一段


@dataclass
class Structure:
    state: str                      # 上升 / 下降 / 混合
    high: float                     # 最近一个已确认的大周期高点
    low: float
    high_break: str                 # 未破 / 收盘越过未跟随 / 确认突破 / 假突破
    low_break: str
    text: str


def _swings(df: pd.DataFrame) -> list[tuple[int, str, float]]:
    from .cards import _pivots
    high, low = df["high"].astype(float).tolist(), df["low"].astype(float).tolist()
    atr = float((df["high"] - df["low"]).astype(float).tail(50).mean())
    return _pivots(high, low, PIVOT_ATR * atr, k=PIVOT_K) if atr > 0 else []


def _break_state(base: pd.DataFrame, since: int, level: float, up: bool) -> str:
    """关键位形成之后，当前周期的收盘有没有越过并站住。只有影线越过不算突破。"""
    after = base[base["time"] >= since]
    if after.empty:
        return "未破"
    sign = 1 if up else -1
    closes = [sign * (float(c) - level) > 0 for c in after["close"]]
    touched = [sign * (float(p) - level) > 0 for p in after["high" if up else "low"]]
    if closes[-1]:
        return "确认突破" if len(closes) >= FOLLOW_CLOSES and all(closes[-FOLLOW_CLOSES:]) else "收盘越过未跟随"
    return "假突破" if any(touched[-FAILED_BARS:]) else "未破"


def _leg(big: pd.DataFrame, a: int, b: int) -> str:
    """一段走势的平均量和主动净量占比。起点那根属于上一段。"""
    seg = big.iloc[a + 1:b + 1]
    if seg.empty or "tick_volume" not in seg.columns:
        return ""
    vol = seg["tick_volume"].astype(float)
    text = f"每根均量 {fmt_vol(vol.mean())}"
    if "taker_buy_volume" in seg.columns and seg["taker_buy_volume"].notna().all() and vol.sum() > 0:
        net = (2 * seg["taker_buy_volume"].astype(float) - vol).sum() / vol.sum()
        text += f"，主动买减卖占成交量 {net:+.1%}"
    return text


def analyze(big: pd.DataFrame, big_sec: int, base: pd.DataFrame) -> Structure | None:
    """big 只能含已收盘的大周期 K 线。高低点不足以判断时返回 None。"""
    if big is None or len(big) < 20 or "time" not in big.columns or "time" not in base.columns:
        return None
    big = big.reset_index(drop=True)
    swings = _swings(big)
    highs = [(i, p) for i, t, p in swings if t == "H"]
    lows = [(i, p) for i, t, p in swings if t == "L"]
    if len(highs) < 2 or len(lows) < 2:
        return None
    (hi_i, hi), (lo_i, lo) = highs[-1], lows[-1]
    hh, hl = hi > highs[-2][1], lo > lows[-2][1]
    state = UP if hh and hl else DOWN if not hh and not hl else MIXED
    # 关键位那根大周期 K 线收盘之后，才开始数有没有被突破。
    hb = _break_state(base, int(big["time"].iloc[hi_i]) + big_sec, hi, True)
    lb = _break_state(base, int(big["time"].iloc[lo_i]) + big_sec, lo, False)
    if (state == UP and lb == "确认突破") or (state == DOWN and hb == "确认突破"):
        state = MIXED

    n = len(big) - 1
    lab = lambda i: i - n
    close = float(base["close"].iloc[-1])
    lines = [
        "高点（旧→新）: " + " → ".join(f"{fmt_price(p)}({lab(i)})" for i, p in highs[-3:])
        + ("，抬高" if hh else "，降低"),
        "低点（旧→新）: " + " → ".join(f"{fmt_price(p)}({lab(i)})" for i, p in lows[-3:])
        + ("，抬高" if hl else "，降低"),
        f"大周期结构: {state}",
        f"上方关键位 {fmt_price(hi)}: {hb}；下方关键位 {fmt_price(lo)}: {lb}"
        f"（要连续 {FOLLOW_CLOSES} 根收盘站在外面才算确认突破）",
    ]
    if hi > lo:
        lines.append(f"现价在两个关键位之间的位置: {(close - lo) / (hi - lo):.0%}（0%=下沿，100%=上沿）")
    legs = [(abs(q - p), a, b, p, q) for (a, _, p), (b, _, q) in zip(swings, swings[1:])]
    size, a, b, p, q = max(legs)
    lines.append(f"窗口内最大一段: {'上涨' if q > p else '下跌'} {fmt_price(p)}({lab(a)}) → {fmt_price(q)}({lab(b)})，"
                 f"现价已回吐 {(q - close) / (q - p):.0%}；{_leg(big, a, b)}")
    if b < n:
        lines.append(f"这段之后到现在: {_leg(big, b, n)}")
    return Structure(state, hi, lo, hb, lb, "\n".join(lines))


def entry_problem(s: Structure | None, side: str, kind: str, entry: float) -> str:
    """开新仓的方向有没有结构依据；有则返回空串。多空规则完全对称。"""
    if s is None:
        return ""
    buy = side == "buy"
    if s.state == (UP if buy else DOWN):
        return ""
    if (s.high_break if buy else s.low_break) == "确认突破":
        return ""
    if (s.low_break if buy else s.high_break) == "假突破":
        return ""
    name, level = ("上方", s.high) if buy else ("下方", s.low)
    if s.state == MIXED and kind == "limit" and s.high > s.low:
        place = (entry - s.low) / (s.high - s.low)
        if (place if buy else 1 - place) <= EDGE:
            return ""
        return f"大周期结构混合，限价{'多' if buy else '空'}单只能挂在区间{'下' if buy else '上'}沿附近，{fmt_price(entry)} 离边界太远"
    return (f"大周期结构是{s.state}，{name}关键位 {fmt_price(level)} 还没有被连续 {FOLLOW_CLOSES} 根收盘确认突破，"
            f"反方向也没有假突破，现在{'做多' if buy else '做空'}没有结构依据")
