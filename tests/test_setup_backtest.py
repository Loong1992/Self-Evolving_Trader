import numpy as np
import pandas as pd

from sim import setup_backtest as B


def walk(n=4000, seed=3):
    rng = np.random.default_rng(seed)
    close = 1000 + np.cumsum(rng.normal(0, 1, n) + 1.0 * np.sin(np.arange(n) / 40))
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.uniform(50, 150, n)
    f = pd.DataFrame({'time': np.arange(n) * 3600, 'open': open_, 'close': close, 'tick_volume': vol,
                      'high': np.maximum(open_, close) + rng.uniform(0, 1, n),
                      'low': np.minimum(open_, close) - rng.uniform(0, 1, n),
                      'taker_buy_volume': vol * rng.uniform(.3, .7, n)})
    f['atr'] = (f.high - f.low).rolling(14).mean()
    return f


def test_signals_do_not_change_when_future_arrives():
    """有未来函数的回测会虚高：砍掉后面的行情，前面的信号必须一字不差。"""
    seen = set()
    for seed in (4, 13):
        f = walk(seed=seed)
        full = B.find(f)
        seen |= {s['setup'] for s in full}
        cuts = [1500, 2611] + [s['j'] + 2 for s in full]      # 信号刚出现、下一根刚开盘时也要一样
        for cut in cuts:
            assert B.find(f.iloc[:cut].reset_index(drop=True)) == [s for s in full if s['j'] < cut - 1]
    assert seen == {'A', 'B'}


def test_mirrored_long_equals_hand_computed_short():
    """空单靠镜像行情计算：100 做空，止损 102，止盈 95，应当赚 2.5R；主动买盘要变成主动卖盘。"""
    f = pd.DataFrame({'open': [100., 99], 'high': [101., 99], 'low': [98., 94], 'close': [99., 95],
                      'tick_volume': [10., 10], 'taker_buy_volume': [3., 4]})
    m = B.mirror(f)
    args = [m[c].to_numpy() for c in ('open', 'high', 'low', 'close')]
    assert B.settle(*args, 0, -102, -95) == (2.5, 1)
    assert list(m.taker_buy_volume) == [7, 6]


def test_same_bar_stop_and_target_counts_as_stop():
    O, H, L, C = (np.array(x, float) for x in ([10, 10], [10, 13], [10, 8], [10, 12]))
    assert B.settle(O, H, L, C, 0, 9, 12) == (-1.0, 1)


def test_gap_through_stop_loses_more_than_one_r():
    O, H, L, C = (np.array(x, float) for x in ([10, 8], [10, 8], [10, 7], [10, 7]))
    assert B.settle(O, H, L, C, 0, 9, 12) == (-2.0, 1)
