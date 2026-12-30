"""低价币（如 1000PEPE ≈ 0.0039）的价格不能被两位小数抹平，否则 AI 看到的每根 K 线都是 0.00。"""
import json
import pandas as pd

from sim import cards, labels, prompt as P
from sim.engine import EpisodeState, Order


def _bars(scale=1.0):
    c = [0.0038721, 0.0038512, 0.0039034, 0.0038890]
    return pd.DataFrame({'time': range(0, 14400, 3600), 'open': [x * scale for x in c],
                         'high': [x * 1.004 * scale for x in c], 'low': [x * 0.996 * scale for x in c],
                         'close': [x * scale for x in c], 'ema20': [x * scale for x in c]})


def test_normal_prices_keep_two_decimals():
    assert [P.fmt_price(x) for x in (46855.291, 134.1, 10, 0, -25.5)] == ['46855.29', '134.10', '10.00', '0.00', '-25.50']


def test_ai_can_tell_small_price_candles_apart():
    for text in (P.bars_to_text(_bars(), 4), cards._bars_text(_bars())):
        assert '0.0038721' in text and '0.0038512' in text and '0.00 ' not in text


def test_formatting_error_is_tiny_compared_with_a_stop():
    for x in (0.0038721, 0.11663, 1.2345, 9.8765, 0.000060123):
        assert abs(float(P.fmt_price(x)) / x - 1) < 1e-4
        assert abs(P.round_price(x) / x - 1) < 1e-4


def test_order_levels_shown_to_ai_stay_distinct():
    state = EpisodeState()
    state.pending = Order(kind='stop', side='buy', entry=0.0039, sl=0.00384, tp1=0.00397, tp2=0.00405)
    text = P.state_to_text(state)
    assert all(s in text for s in ('0.0039000', '0.0038400', '0.0039700', '0.0040500'))
