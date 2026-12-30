"""用币安现货历史 K 线做模拟盘回放，与实盘共用 EpisodeRunner。不下真实订单。

  python -m sim.paper_replay --decider random --rounds 200    # 免费基准：抛硬币，不调用模型
  python -m sim.paper_replay --decider ai --rounds 12         # 当前设置的模型

开局点从最新行情往回等距取，不挑行情。历史上没有挂单墙/期权数据，所以比实盘少这部分辅助。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from web import binance_feed as F, binance_spot as SPOT
from . import cards as CARDS, config as C, data as D
from .ai_decider import AIDecider
from .engine import BarDecision, Episode, ExecutionCosts, ZonePlan, run_episode

SLIPPAGE_BPS = 1.0
FUTURES_BPS, SPOT_BPS = 5.0, 10.0      # 单边吃单费率（币安普通用户），按账户实际费率调整
COSTS = ExecutionCosts(spread=0.0, slippage=SLIPPAGE_BPS, commission=FUTURES_BPS)
TO_SPOT = (SPOT_BPS + SLIPPAGE_BPS) / (FUTURES_BPS + SLIPPAGE_BPS)


class BudgetReached(RuntimeError):
    pass


class Budget:
    """达到调用次数或 Claude 用量上限后，不再发起新调用。"""

    def __init__(self, max_calls: int, max_week: float, max_5h: float):
        self.max_calls, self.limits = max_calls, {"seven_day": max_week, "five_hour": max_5h}
        self.calls, self.used, self.lock = 0, {}, threading.Lock()

    def claim(self):
        with self.lock:
            over = [k for k, cap in self.limits.items() if self.used.get(k, 0) >= cap]
            if over or self.calls >= self.max_calls:
                raise BudgetReached(f"达到上限：calls={self.calls} used={self.used}")
            self.calls += 1

    def record(self, rate_limit: dict | None):
        with self.lock:
            for name, window in ((rate_limit or {}).get("unifiedWindows") or {}).items():
                self.used[name] = window.get("utilization") or 0


class CappedAI(AIDecider):
    def __init__(self, budget: Budget, framework: str | None = None):
        super().__init__(framework=framework)
        self.budget = budget

    def _chat(self, *args, diagnostics=None, **kwargs):
        self.budget.claim()
        diagnostics = {} if diagnostics is None else diagnostics
        try:
            return super()._chat(*args, diagnostics=diagnostics, **kwargs)
        finally:
            self.budget.record(diagnostics.get("rate_limit"))


class RandomDecider:
    """抛硬币定方向，止损止盈尺寸与 AI 规则一致。撮合公平时，不计费用应接近 0R。"""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def plan(self, warmup):
        recent = warmup.tail(50)
        return ZonePlan("震荡区间", float(recent["high"].max()), float(recent["low"].min()))

    def decide(self, ctx, state):
        if state.position or state.pending:
            return BarDecision("hold")
        atr, close = float(ctx["atr"].iloc[-1]), float(ctx["close"].iloc[-1])
        side, d = self.rng.choice([("buy", 1), ("sell", -1)])
        entry = close + d * 0.25 * atr
        return BarDecision("place_stop", side=side, entry=entry, sl=entry - d * 2.4 * atr,
                           tp1=entry + d * 3 * atr, tp2=entry + d * 5 * atr)


def history(symbol: str, interval: str, start_s: int) -> pd.DataFrame:
    frames, cursor = [], start_s * 1000
    while True:
        raw = SPOT._get(SPOT.API_PREFIX + "/klines", {
            "symbol": symbol, "interval": interval, "startTime": cursor, "limit": SPOT.KLINE_LIMIT})
        if raw:
            frames.append(F.decode_klines(raw, len(raw))[0])
            cursor = int(raw[-1][0]) + 1
        if len(raw) < SPOT.KLINE_LIMIT:
            break
    return F.add_indicators(pd.concat(frames, ignore_index=True), interval)


def closed_h1(h1: pd.DataFrame):
    """只给在该时刻之前已收盘的大周期 K 线。"""
    def provider(close_time_s, n=None):
        closed = h1[h1["close_time"] <= close_time_s]
        return (closed.tail(n) if n else closed).reset_index(drop=True)
    return provider


def minute_path(symbol: str):
    """同根 K 线内先碰哪个价，用 1 分钟线判断；每分钟内按 开-逆向极值-顺向极值-收 近似。"""
    cache, lock = {}, threading.Lock()

    def ticks(bar_time_s):
        bar_seconds = C.BASE_TF_SEC
        with lock:
            if bar_time_s not in cache:
                raw = SPOT._get(SPOT.API_PREFIX + "/klines", {
                    "symbol": symbol, "interval": "1m", "startTime": bar_time_s * 1000,
                    "endTime": (bar_time_s + bar_seconds) * 1000 - 1, "limit": SPOT.KLINE_LIMIT})
                prices = []
                for k in raw:
                    o, h, l, c = map(float, k[1:5])
                    prices += [o, l, h, c] if c >= o else [o, h, l, c]
                cache[bar_time_s] = pd.DataFrame({"bid": prices}) if prices else None
            return cache[bar_time_s]
    return ticks


def start_points(n_bars: int, rounds: int, spacing: int) -> list[int]:
    """从最新往回等距取；末尾留够一局加一次最长跳过。"""
    last = n_bars - C.MAX_BARS - C.SKIP_MAX - 1
    first = C.WARMUP_BARS + C.ATR_PERIOD + 1
    return [i for i in (last - k * spacing for k in range(rounds)) if i >= first][::-1]


def summary(values: list[float]) -> str:
    if not values:
        return "无成交"
    mean = statistics.mean(values)
    text = f"平均 {mean:+.3f}R  合计 {sum(values):+.2f}R  胜率 {sum(v > 0 for v in values) / len(values):.0%}"
    if len(values) > 1:
        half = 1.96 * statistics.stdev(values) / math.sqrt(len(values))
        text += f"  95%区间约 [{mean - half:+.2f}, {mean + half:+.2f}]"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decider", choices=("ai", "random"), required=True)
    ap.add_argument("--framework", choices=("v1", "v2"), default=C.FRAMEWORK, help="决策框架，用同一 --end 各跑一次即可对比")
    ap.add_argument("--symbol", default="XAUTUSDT")
    ap.add_argument("--interval", choices=tuple(C.TF_PAIR), default="15m")
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--spacing", type=int, default=120, help="相邻开局间隔多少根 K 线")
    ap.add_argument("--end", type=int, help="行情截止时间（Unix 秒）；固定后可续跑同一批开局点，已完成的局不重跑")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-calls", type=int, default=300)
    ap.add_argument("--max-week", type=float, default=0.70, help="Claude 每周用量到这个比例就停")
    ap.add_argument("--max-5h", type=float, default=0.50)
    args = ap.parse_args()

    need = args.rounds * args.spacing + C.WARMUP_BARS + C.MAX_BARS + C.SKIP_MAX + 100
    high = C.set_timeframe(args.interval)
    start = (args.end or int(time.time())) - need * C.BASE_TF_SEC
    df = history(args.symbol, args.interval, start)
    if args.end:
        df = df[df["time"] <= args.end].reset_index(drop=True)
    big = history(args.symbol, high, start - 200 * C.HIGH_TF_SEC)
    big["close_time"] = big["time"] + C.HIGH_TF_SEC
    D.H1_PROVIDER = closed_h1(big)
    D.ticks_in_bar = minute_path(args.symbol)
    starts = start_points(len(df), args.rounds, args.spacing)
    if args.decider == "ai":
        C.EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    budget = Budget(args.max_calls, args.max_week, args.max_5h)
    run_id = time.strftime("%m%d%H%M")
    tag = "" if args.framework == "v1" else args.framework

    def one(i0):
        t = int(df["time"].iloc[i0])
        ep_id = f"replay{tag}_{run_id}_{args.symbol}_{args.interval}_{t}"
        if args.decider == "ai":
            finished = sorted(C.EPISODES_DIR.glob(f"replay{tag}_*_{args.symbol}_{args.interval}_{t}.json"))
            if finished:
                saved = json.loads(finished[0].read_text(encoding="utf-8"))
                return Episode(**{f.name: saved[f.name] for f in dataclasses.fields(Episode)})
        decider = CappedAI(budget, args.framework) if args.decider == "ai" else RandomDecider(random.Random(i0))
        try:
            ep = run_episode(df, decider, ep_id, random.Random(i0), start_index=i0, costs=COSTS)
        except Exception as exc:
            print(f"{ep_id} 未完成: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            return None
        if args.decider == "ai":
            d = dataclasses.asdict(ep)
            d["cards"] = CARDS.extract_cards_from_episode(d, df)   # 只存档，不写入实盘卡库
            d["meta"] = {"usage": decider.usage, "symbol": args.symbol, "interval": args.interval}
            (C.EPISODES_DIR / f"{ep_id}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            r = "未成交" if ep.net_R is None else f"毛{ep.gross_R:+.2f}R 净{ep.net_R:+.2f}R"
            print(f"{time.strftime('%m-%d %H:%M', time.gmtime(t))}UTC {ep.cycle} {ep.outcome} {r} "
                  f"调用{decider.usage['calls']}", flush=True)
        return ep

    with ThreadPoolExecutor(args.workers if args.decider == "ai" else 1) as pool:
        eps = list(pool.map(one, starts))
    done = [e for e in eps if e is not None]
    trades = [e for e in done if e.net_R is not None]
    print(f"\n{args.symbol} {args.interval} {args.decider}: 计划{len(starts)}局 完成{len(done)} 成交{len(trades)} "
          f"模型调用{budget.calls} 用量{budget.used}")
    print("不计费用    ", summary([e.gross_R for e in trades]))
    print(f"合约费率{FUTURES_BPS:g}bp", summary([e.net_R for e in trades]))
    print(f"现货费率{SPOT_BPS:g}bp", summary([e.gross_R - e.cost_R * TO_SPOT for e in trades]))


if __name__ == "__main__":
    main()
