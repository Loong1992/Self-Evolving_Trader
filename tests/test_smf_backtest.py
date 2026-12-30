import numpy as np
import pandas as pd

from sim import smf_backtest as S
from sim.setup_backtest import mirror


def frame(close, vol):
    c, vol = np.array(close, float), np.array(vol, float)
    o = np.r_[c[0], c[:-1]]
    f = pd.DataFrame({'time': np.arange(len(c)) * 3600, 'open': o, 'close': c, 'tick_volume': vol,
                      'high': np.maximum(o, c) + 0.05, 'low': np.minimum(o, c) - 0.05,
                      'taker_buy_volume': np.where(c > o, 0.7, 0.3) * vol})
    f['atr'] = (f.high - f.low).rolling(14).mean()
    return f


def scene(trend=1, second=True):
    """之字形单边 → 放量大阴线 → 30 根震荡（后半段收窄并贴近上沿）→ 放量阳线收在上沿之外。"""
    c = [100.0]
    for _ in range(7):
        for _ in range(40):
            c.append(c[-1] + 1.5 * trend)
        for _ in range(24):
            c.append(c[-1] - 1.0 * trend)
    for _ in range(40):
        c.append(c[-1] + 1.5 * trend)
    vol = [100.0] * len(c)
    c.append(c[-1] - 4.5), vol.append(400.0)                       # 第一根信号K
    base = c[-1]
    for n in range(30):
        mid, amp = (1.2, 2.5) if n < 15 else (3.2, 0.15)
        c.append(base + mid + amp * (1 if n % 2 else -1)), vol.append(100.0)
    c.append(base + 4.1 if second else c[-2]), vol.append(400.0 if second else 100.0)
    for _ in range(10):
        c.append(c[-1] + 0.1), vol.append(100.0)
    return frame(c, vol), len(c) - 11, base


def test_full_path_trades_once_at_the_second_signal_k():
    """整条路径都对上才做：止损放在第二根信号K的低点，跌回的界线是区间上沿。"""
    f, j, base = scene()
    got = S.find(f)
    assert [s['j'] for s in got] == [j]
    assert got[0]['sl'] == f.low[j] and abs(got[0]['back'] - (base + 3.75)) < 1e-9
    assert abs(got[0]['tp'] - (base + 3.75 + 5.1)) < 1e-9          # 上沿 + 区间高度


def test_first_signal_k_alone_is_only_an_observation():
    """信号K是观察的起点，不是交易的起点：没有第二根就一直等。"""
    f, _, _ = scene(second=False)
    assert S.find(f) == [] and S.find(mirror(f)) == []


def test_breakout_against_the_trend_is_not_traded():
    """同样的震荡和放量突破，放在下降趋势里就不做多，也不会被当成做空机会。"""
    f, _, _ = scene(trend=-1)
    assert S.find(f) == [] and S.find(mirror(f)) == []


def test_signals_do_not_change_when_future_arrives():
    """有未来函数的回测会虚高：砍掉后面的行情，前面的信号必须一字不差。"""
    for seed in (1, 2, 3):
        f, j, _ = scene()
        noise = np.random.default_rng(seed).normal(0, 0.01, len(f))
        f = frame(f.close + noise, f.tick_volume)
        full = S.find(f)
        assert [s['j'] for s in full] == [j]
        for cut in (400, j - 3, j + 1, j + 2, j + 6):             # 信号刚出现、下一根刚开盘时也要一样
            assert S.find(f.iloc[:cut].reset_index(drop=True)) == [s for s in full if s['j'] < cut - 1]


def test_close_back_inside_the_range_exits_at_that_close():
    """市场否定就立刻离场：没碰止损，但收盘跌回区间，按收盘价走。"""
    O, H, L, C = (np.array(x, float) for x in ([10, 10.2], [10.3, 10.3], [9.6, 9.5], [10.2, 9.7]))
    r, n, why = S.settle(O, H, L, C, 0, 9, 13, 9.9)
    assert (round(r, 6), n, why) == (-0.3, 1, '跌回区间')


def test_poor_reward_to_risk_is_not_traded():
    """盈亏比不到 2 不做。"""
    O = H = L = C = np.array([10.0, 10.0])
    assert S.settle(O, H, L, C, 0, 9, 11.9, 9.5) is None
