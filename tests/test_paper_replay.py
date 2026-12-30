import random

import pandas as pd
import pytest

from sim import config as C, data as D, paper_replay as PR
from sim.dummy_decider import DummyDecider
from sim.engine import run_episode
from web import binance_feed as F


def _bars(n, seed=1):
    rng, price, rows = random.Random(seed), 3500.0, []
    for i in range(n):
        close = price + rng.gauss(0, 5)
        rows.append(dict(time=i * 900, open=price, high=max(price, close) + rng.random() * 3,
                         low=min(price, close) - rng.random() * 3, close=close, tick_volume=1.0))
        price = close
    return F.add_indicators(pd.DataFrame(rows), "15m")


def test_h1_provider_hides_the_unfinished_hour():
    """看到未收盘的大周期等于偷看未来，回放结果会虚高。"""
    h1 = pd.DataFrame({"time": [0, 3600, 7200], "close_time": [3600, 7200, 10800]})
    assert list(PR.closed_h1(h1)(7200 + 900)["time"]) == [0, 3600]


def test_future_bars_cannot_change_a_decision(monkeypatch):
    monkeypatch.setattr(D, "ticks_in_bar", lambda *a, **k: None)
    seen = []

    class Spy(DummyDecider):
        def plan(self, w):
            seen.append(("plan", int(w["time"].iloc[-1])))
            return super().plan(w)

        def decide(self, ctx, st):
            out = super().decide(ctx, st)
            seen.append((int(ctx["time"].iloc[-1]), out.action, out.entry))
            return out

    def run(df):
        seen.clear()
        run_episode(df, Spy(random.Random(0)), "x", random.Random(0), start_index=300, costs=PR.COSTS)
        return list(seen)

    df = _bars(600)
    full = run(df)
    decided = [s for s in full if s[0] != "plan"]
    assert decided
    cut = decided[len(decided) // 2][0]
    changed = df.copy()
    changed.loc[changed["time"] > cut, ["open", "high", "low", "close"]] *= 1.5
    upto = lambda log: [s for s in log if s[0] != "plan" and s[0] <= cut]
    assert upto(run(changed)) == upto(full)


def test_start_points_do_not_overlap_and_leave_room():
    pts = PR.start_points(3000, 12, 120)
    assert len(pts) == 12
    assert all(b - a == 120 > C.MAX_BARS for a, b in zip(pts, pts[1:]))
    assert pts[-1] + C.MAX_BARS < 3000


def test_budget_blocks_calls_once_usage_is_high():
    b = PR.Budget(max_calls=10, max_week=.7, max_5h=.5)
    b.claim()
    b.record({"unifiedWindows": {"seven_day": {"utilization": .71}}})
    with pytest.raises(PR.BudgetReached):
        b.claim()


def test_budget_blocks_calls_after_call_cap():
    b = PR.Budget(max_calls=1, max_week=1, max_5h=1)
    b.claim()
    with pytest.raises(PR.BudgetReached):
        b.claim()


@pytest.mark.parametrize("side, entry, sl, tp1, tp2, accepted", [
    ("buy", 101, 99, 104, 106, True),
    ("buy", 99, 97, 102, 104, False),
    ("sell", 99, 101, 96, 94, True),
    ("sell", 101, 103, 98, 96, False),
])
def test_stop_already_passed_by_market_is_rejected(side, entry, sl, tp1, tp2, accepted):
    """现价 100 时挂 99 的买入突破单，不能按 99 成交白赚 1 点。"""
    from sim import engine as E
    st = E.EpisodeState()
    E._apply_decision(E.BarDecision("place_stop", side=side, entry=entry, sl=sl, tp1=tp1, tp2=tp2), st, 100.0)
    assert (st.pending is not None) is accepted
