import json
from types import SimpleNamespace

import pandas as pd
import pytest

from sim import ai_decider, config as C, data as D, prompt as P, rules, structure as S
from sim.engine import BarDecision, EpisodeState, _apply_decision

H = 3600


def big_frame(points, step=5):
    """按给定转折点画大周期折线，每段 step 根。"""
    path = [points[0]]
    for a, b in zip(points, points[1:]):
        path += [a + (b - a) * i / step for i in range(1, step + 1)]
    return pd.DataFrame({'time': [i * 4 * H for i in range(len(path))], 'open': path, 'close': path,
                         'high': [p + .5 for p in path], 'low': [p - .5 for p in path],
                         'tick_volume': 100., 'taker_buy_volume': 60.})


def base_frame(big, closes, lows=None):
    start = int(big.time.iloc[-1]) + 4 * H
    return pd.DataFrame({'time': [start + i * H for i in range(len(closes))], 'open': closes, 'close': closes,
                         'high': [c + .1 for c in closes], 'low': lows or [c - .1 for c in closes], 'atr': 1.})


RISING = big_frame([100, 120, 110, 130, 118, 124])      # 高点、低点都抬高，关键低点 117.5


def analyze(closes, lows=None, big=RISING):
    return S.analyze(big, 4 * H, base_frame(big, closes, lows))


def test_wick_below_key_low_is_not_a_lower_low():
    """PEPE 那单：影线刺破、收盘收回，不能当成跌破去追空；反向做多才有依据。"""
    s = analyze([119, 118, 118.2], lows=[118.5, 117, 118])
    assert (s.state, s.low, s.low_break) == (S.UP, 117.5, '假突破')
    assert '没有结构依据' in S.entry_problem(s, 'sell', 'stop', 117.9)
    assert S.entry_problem(s, 'buy', 'stop', 118.5) == ''


def test_breakdown_needs_follow_through():
    assert analyze([118, 117]).low_break == '收盘越过未跟随'
    s = analyze([118, 117, 116.8])
    assert s.low_break == '确认突破' and s.state == S.MIXED     # 上升结构已被破坏
    assert S.entry_problem(s, 'sell', 'stop', 116) == ''


def test_rules_are_symmetric():
    """镜像行情必须得到镜像结论，否则框架自带多空偏见。"""
    flip = RISING.assign(open=250 - RISING.open, close=250 - RISING.close, high=250 - RISING.low, low=250 - RISING.high)
    up, down = analyze([119, 118.5]), analyze([131, 131.5], big=flip)
    assert (up.state, down.state) == (S.UP, S.DOWN)
    for kind in ('stop', 'limit'):
        assert bool(S.entry_problem(up, 'sell', kind, 118)) == bool(S.entry_problem(down, 'buy', kind, 132)) is True
        assert S.entry_problem(up, 'buy', kind, 119) == S.entry_problem(down, 'sell', kind, 131) == ''


def test_too_little_history_gives_no_opinion():
    assert S.analyze(RISING.head(10), 4 * H, base_frame(RISING, [1])) is None
    assert S.entry_problem(None, 'sell', 'stop', 1) == ''


def order(**kw):
    return dict(dict(action='place_stop', side='sell', entry=117.9, sl=119.9, tp1=114.9, tp2=113, cycle='下跌通道',
                     p_long=.4, p_short=.5, long_case='下沿做多', short_case='跌破做空', reason='偏空'), **kw)


def decide(monkeypatch, *answers, framework='v2'):
    frame = base_frame(RISING, [119, 118, 118.2])
    monkeypatch.setattr(D, 'h1_closed_before', lambda *a: RISING)
    monkeypatch.setattr(C, 'HIGH_TF_SEC', 4 * H)
    monkeypatch.setattr(C, 'BASE_TF_SEC', H)
    ai, seen, left = ai_decider.AIDecider(framework=framework), [], list(answers)

    def chat(system, user, *a, **kw):
        seen.append((system, user))
        return json.dumps(left.pop(0), ensure_ascii=False), {}
    ai._chat = chat
    return ai.decide(frame, EpisodeState()), seen


def test_relabelling_the_cycle_does_not_bypass_structure(monkeypatch):
    """只改周期标签不够：没有结构依据的追空必须被退回重新论证。"""
    dec, seen = decide(monkeypatch, order(), dict(order(), action='hold', reason='没有跌破，观望'))
    assert len(seen) == 2 and '没有结构依据' in seen[1][1]
    assert dec.action == 'hold'


def test_model_may_keep_order_after_answering(monkeypatch):
    """历史检验没有证明硬拦截有优势，所以结构问题只要求论证，不直接否决。"""
    dec, seen = decide(monkeypatch, order(), order(reason='回应：……'))
    assert len(seen) == 2 and dec.action == 'place_stop'
    assert '做多：下沿做多' in dec.reason and '做空：跌破做空' in dec.reason and '多 40% / 空 50%' in dec.reason


@pytest.mark.parametrize('bad', [dict(p_short=.3), dict(p_short=None), dict(p_long=.6), dict(sl=122)])
def test_order_without_positive_expectation_is_dropped(monkeypatch, bad):
    dec, seen = decide(monkeypatch, order(**bad), order(**bad))
    assert len(seen) == 2 and dec.action == 'hold' and '程序核对未通过' in dec.reason


def test_v1_is_unchanged(monkeypatch):
    """实盘仍跑 v1：不看结构、不多问、不加字段，直到明确切换。"""
    assert C.FRAMEWORK == 'v1'
    dec, seen = decide(monkeypatch, order(), framework='v1')
    assert len(seen) == 1 and dec.action == 'place_stop' and dec.reason == '偏空'
    assert '结构（程序' not in seen[0][1] and 'long_case' not in seen[0][0]


def test_v2_prompt_has_one_consistent_set_of_rules(monkeypatch):
    _, seen = decide(monkeypatch, dict(action='hold'))
    system, user = seen[0]
    assert '结构（程序' in user and '下方关键位' in user and 'long_case' in system
    for old in ('尽量多用突破单', '锁在 1.0 到 1.5', '不是规则。可以不用', '可忽略', '你可以不照做'):
        assert old not in system


def test_v2_keeps_structural_stop():
    """v1 会为凑 1.5 盈亏比把止损拉远；v2 的止损不动，盈亏比不够就不下单。"""
    def place(**kw):
        state = EpisodeState()
        _apply_decision(BarDecision('place_limit', side='buy', entry=100, sl=99, **kw), state)
        return state.pending
    assert place(tp1=103, tp2=105).sl == 98
    assert place(tp1=103, tp2=105, framework='v2').sl == 99
    assert place(tp1=100.5, tp2=105, framework='v2') is None
    with pytest.raises(rules.RuleError):
        rules.enforce('buy', 100, 99, 100.5, 101, lock_rr=False)
