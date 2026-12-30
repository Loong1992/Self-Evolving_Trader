import numpy as np
import pandas as pd

from sim import trend_backtest as T


def frame(close, vol):
    c, vol = np.array(close, float), np.array(vol, float)
    o = np.r_[c[0], c[:-1]]
    g = pd.DataFrame({'time': np.arange(len(c)) * T.BAR, 'open': o, 'close': c, 'tick_volume': vol,
                      'high': np.maximum(o, c) + 0.05, 'low': np.minimum(o, c) - 0.05,
                      'taker_buy_volume': vol / 2})
    g['atr'] = (g.high - g.low).rolling(14).mean()
    return g


def scene(trend=1.0, loud=True):
    """一路走高 → 36 根大起大落 → 12 根贴着高位窄幅 → 一根放量阳线收在窄幅之上。"""
    c = list(100 + trend * np.arange(200))
    top = c[-1]
    c += [top + 6 * (1 if n % 2 else -1) for n in range(36)]
    c += [top + 5 + 0.3 * (1 if n % 2 else -1) for n in range(12)]
    vol = [100.0] * len(c)
    c.append(top + 7), vol.append(300.0 if loud else 100.0)
    c += [c[-1] + 0.5 * (n + 1) for n in range(6)]
    vol += [100.0] * 6
    return frame(c, vol), len(c) - 7, top


def test_breakout_from_a_tight_zone_in_an_uptrend_is_bought_with_the_stop_under_the_zone():
    """大波动转小波动、带量过前高才买；止损贴着收敛区低点，所以亏损有限。"""
    g, j, top = scene()
    got = T.find(g)
    assert [s['j'] for s in got][0] == j
    assert abs(got[0]['sl'] - (top + 4.7 - 0.05)) < 1e-9


def test_quiet_breakout_is_not_bought():
    """没有量的突破不算。"""
    g, j, _ = scene(loud=False)
    assert j not in [s['j'] for s in T.find(g)]


def test_same_pattern_in_a_downtrend_is_not_bought():
    """趋势向下时同样的形态不做多。"""
    g, j, _ = scene(trend=-1.0)
    assert j not in [s['j'] for s in T.find(g)]


def test_signals_do_not_change_when_future_arrives():
    """有未来函数的回测会虚高：砍掉后面的行情，前面的信号必须一字不差。"""
    g, j, _ = scene()
    full = T.find(g)
    assert full
    for cut in (220, j - 2, j + 1, j + 2, j + 5):
        assert T.find(g.iloc[:cut].reset_index(drop=True)) == [s for s in full if s['j'] < cut - 1]


def test_no_target_holds_until_the_trend_breaks():
    """不设止盈：涨多少都不走，直到收盘跌破均线才离场。"""
    O = np.array([10., 12, 20, 30, 18]); L = O - 0.5; C = np.array([12., 20, 30, 18, 17])
    slow = np.array([9., 10, 12, 19, 19])
    assert T.settle(O, L, C, slow, 0, 9.0) == (8.0, 3, '趋势坏了')


def test_stop_is_strict_and_a_gap_costs_more_than_one_r():
    """严格止损：碰到就走；跳空低开按开盘价算。"""
    slow = np.zeros(2)
    assert T.settle(np.array([10., 10]), np.array([10., 8.9]), np.array([10., 9.5]), slow, 0, 9.0) == (-1.0, 1, '止损')
    assert T.settle(np.array([10., 8]), np.array([10., 7]), np.array([10., 7.5]), slow, 0, 9.0) == (-2.0, 1, '止损')


def test_daily_candles_pass_through_and_hourly_ones_are_grouped_whole():
    """跨市场回测用日线：日线必须原样进规则；1 小时合成 4 小时时，凑不满的那根要丢掉，否则成交量和高低点是残缺的。"""
    def raw(step, n):
        return pd.DataFrame({'time': np.arange(n) * step, 'open': 1.0, 'high': 2.0, 'low': 0.5, 'close': 1.5,
                             'tick_volume': 10.0, 'taker_buy_volume': 5.0})
    day = T.bars(raw(86400, 30), 86400)
    assert len(day) == 30 and day.tick_volume.eq(10.0).all()
    four = T.bars(raw(3600, 10))
    assert len(four) == 2 and four.tick_volume.eq(40.0).all()


def test_weekly_trend_only_uses_weeks_that_are_finished():
    """周线定方向时，本周还没走完就拿来用等于偷看未来：砍掉后面的日线，前面每天的判断必须不变；涨了几年的行情最后要算向上。"""
    days = 7 * 200
    g = pd.DataFrame({'time': np.arange(days) * 86400, 'close': 100 + np.arange(days) * 0.1})
    full = T.weekly_up(g)
    assert full[-1] and not full[:7 * 119].any()
    for cut in (7 * 130 + 2, 7 * 160 + 5, days - 1):
        assert (T.weekly_up(g.iloc[:cut]) == full[:cut]).all()
    fall = pd.DataFrame({'time': np.arange(days) * 86400, 'close': 500 - np.arange(days) * 0.1})
    assert not T.weekly_up(fall).any()
