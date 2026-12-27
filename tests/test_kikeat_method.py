"""Ki Keat 方案（kk）：和当前方案并行模拟。两者只能差一条规则，否则对比不出这条规则值多少。"""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from sim import config as C
from sim.engine import BarDecision, Episode, EpisodeState, _apply_decision
from web import live, markets

from test_structure_framework import RISING, decide, order


def test_counter_structure_order_is_refused_even_if_model_insists(monkeypatch):
    """PEPE 那单：大周期还是上升结构时追空。kk 的大框架是程序定的事实，模型坚持也不下。"""
    dec, seen = decide(monkeypatch, order(), order(reason='回应：我仍然看空'), framework='kk')
    assert len(seen) == 2 and '坚持原单会被拒绝' in seen[1][1]
    assert dec.action == 'hold' and '没有结构依据' in dec.reason


def test_with_structure_order_is_handled_exactly_like_current_method(monkeypatch):
    """顺结构的单不多问、不改提示词格式、不改出场：否则两套方案差的就不止大框架这一条。"""
    buy = order(side='buy', entry=118.5, sl=117.5, tp1=121.5, tp2=123, reason='顺势')
    dec, seen = decide(monkeypatch, buy, framework='kk')
    system, user = seen[0]
    assert len(seen) == 1 and dec.action == 'place_stop' and dec.reason == '顺势'
    assert 'long_case' not in system and '锁在 1.0 到 1.5' in system
    assert '结构（程序' in user and '程序会直接拒绝' in user

    def stop_after_enforce(framework):
        state = EpisodeState()
        _apply_decision(BarDecision('place_limit', side='buy', entry=100, sl=99, tp1=103, tp2=105,
                                    framework=framework), state)
        return state.pending.sl
    assert stop_after_enforce('kk') == stop_after_enforce('v1') == 98


@pytest.fixture
def dual(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'DUAL_METHOD_ENABLED', True)
    monkeypatch.setattr(live, 'LIVE_EP_DIR', tmp_path / 'episodes')
    monkeypatch.setattr(live, 'LIVE_CARDS_DIR', tmp_path / 'cards')
    monkeypatch.setattr(live.LiveEngine, 'start', Mock())
    monkeypatch.setattr(live.LiveEngine, 'stop', Mock())
    for attr, *_ in markets._RULES.values():
        monkeypatch.setattr(C, attr, getattr(C, attr))
    monkeypatch.setattr(live.SPOT, 'price', Mock(return_value=100))
    single = tmp_path / '.live_settings.json'
    single.write_text(json.dumps(dict(source='binance_spot', symbol='BTCUSDT', interval='1h')), encoding='utf-8')
    return lambda: markets.MarketManager(tmp_path / '.multi_settings.json', single_settings_path=single)


def test_every_market_runs_both_methods_and_the_switch_only_changes_the_view(dual):
    m = dual()
    m.start()
    assert m.add(dict(source='binance_spot', symbols='ETHUSDT', intervals=['1h']))['ok']
    assert list(m.twins) == list(m.engines) == ['m1', 'm2']
    assert live.LiveEngine.start.call_count == 4
    for mid, lead in m.engines.items():
        twin = m.twins[mid]
        assert (lead.framework, twin.framework) == ('v1', 'kk')
        assert markets._current(twin) == markets._current(lead)
        # 两路的存档不能互相覆盖，否则战绩对不上是哪套方案的。
        assert twin._checkpoint_path != lead._checkpoint_path and twin._next_id() != lead._next_id()
    assert m.read('state')['method'] == 'v1' and m.selected()[1] is m.engines['m2']
    listed = m.set_method('kk')
    assert listed['ok'] and listed['method'] == 'kk' and [x['id'] for x in listed['markets']] == ['m1', 'm2']
    assert m.selected()[1] is m.twins['m2'] and m.read('state')['method'] == 'kk'
    assert not m.set_method('v9')['ok']
    assert dual().method == 'kk'                       # 重启后还停在用户选的那一套
    # 暂停、换市场、移除都要两路一起，否则两套方案看的不是同一段行情。
    assert m.toggle()['paused'] and m.twins['m2'].paused
    assert m.set_config({'symbol': 'SOLUSDT'})['ok']
    assert m.twins['m2'].switch_req['symbol'] == m.engines['m2'].switch_req['symbol'] == 'SOLUSDT'
    assert m.remove('m2')['ok'] and list(m.twins) == ['m1'] and live.LiveEngine.stop.call_count == 2


def test_single_method_when_switched_off(dual, monkeypatch):
    monkeypatch.setattr(C, 'DUAL_METHOD_ENABLED', False)
    m = dual()
    assert not m.twins and m.read('state')['methods'] == [] and not m.set_method('kk')['ok']


def test_comparison_run_does_not_touch_shared_cards_or_send_alerts(dual, monkeypatch):
    """两路读同一份经验卡。对比路要是也往里写，当前方案就会学到另一套方案的单，对比被污染。"""
    m = dual()
    saved, sent = Mock(), Mock()
    monkeypatch.setattr(live.CARDS, 'extract_cards_from_episode', lambda d, df: [{}])
    monkeypatch.setattr(live.CARDS, 'save_cards', saved)
    monkeypatch.setattr(live, '_send_feishu_batch', sent)
    monkeypatch.setattr(live.threading, 'Thread', lambda target, args, **kw: SimpleNamespace(start=lambda: target(*args)))
    frame = pd.DataFrame({'time': [0], 'open': [1.], 'high': [1.], 'low': [1.], 'close': [1.], 'atr': [1.]})
    for engine, writes in ((m.engines['m1'], 1), (m.twins['m1'], 1)):
        engine.m15, engine.feishu_webhook_url = frame, 'https://open.feishu.cn/open-apis/bot/v2/hook/x'
        ep = Episode(engine._next_id(), 0, 0, '震荡区间', 2., 1., 1., result_R=1.0, outcome='止盈')
        engine._finalize(SimpleNamespace(ep=ep))
        engine._dispatch_feishu(['msg'])
        assert saved.call_count == sent.call_count == writes
        saved_doc = json.loads((live.LIVE_EP_DIR / f'{ep.episode_id}.json').read_text(encoding='utf-8'))
        assert saved_doc['meta']['framework'] == engine.framework
    assert not m.twins['m1']._heat_feeds and m.engines['m1']._heat_feeds
