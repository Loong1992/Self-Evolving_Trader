"""战绩汇总：口径错了用户会误判策略是否赚钱。"""
import json

import pytest

from web import live, trade_summary as TS


def ep(eid, net, t=0, *, result=None, **meta):
    pos = dict(side='buy', entry=100., sl=90., tp1=120., tp2=140., initial_risk=10.)
    steps = [dict(t=t, decision={'action': 'filled'}, position=pos),
             dict(t=t, decision={'action': 'hold'}, position=dict(pos, tp2=900.))] if net is not None else []
    return dict(episode_id=eid, symbol='BTCUSDT', outcome='x', net_R=net, result_R=result or net, steps=steps,
                meta=dict(source='binance_live', interval='1h', **meta))


def summary(*eps):
    return TS.summarize([TS._row(e) for e in eps])


def test_metrics_use_net_R_and_exclude_unfilled():
    # 毛利为正但扣费后亏损的一笔必须算亏；未成交的局不能稀释胜率
    s = summary(ep('a', 2., 1), ep('b', -.1, 2, result=.1), ep('c', -.9, 3), ep('d', 1., 4), ep('e', None))
    o = s['overall']
    assert (o['count'], o['wins'], o['losses'], s['unfilled']) == (4, 2, 2, 1)
    assert o['win_rate'] == .5
    assert o['payoff'] == pytest.approx(3) and o['profit_factor'] == pytest.approx(3)
    assert o['total_R'] == pytest.approx(2) and o['avg_R'] == pytest.approx(.5)
    assert o['max_drawdown'] == pytest.approx(1)      # 峰值 2R 回落到 1R
    assert [t['id'] for t in s['trades']] == ['d', 'c', 'b', 'a']


def test_drawdown_follows_time_not_file_order():
    # 时间顺序 -1,+3,-1：回撤 1R；若按文件顺序 -1,-1,+3 会误报 2R
    assert summary(ep('a', -1., 1), ep('b', -1., 3), ep('c', 3., 2))['overall']['max_drawdown'] == 1


def test_planned_rr_is_the_plan_at_entry():
    # 半仓 TP1(2R) + 半仓 TP2(4R) = 3R，持仓中延伸 TP2 不能抬高计划值
    assert summary(ep('a', 1.))['overall']['plan_rr'] == 3


def test_ratios_undefined_without_both_sides():
    assert summary()['overall']['win_rate'] is None
    for s in (summary(ep('a', 1.)), summary(ep('a', -1.))):
        assert s['overall']['payoff'] is None and s['overall']['profit_factor'] is None


def test_methods_are_separate_and_old_files_are_v1():
    s = summary(ep('a', 1.), ep('b', -1., framework='v1'), ep('c', -1., framework='kk'))
    assert [(m['method'], m['count']) for m in s['methods']] == [('kk', 1), ('v1', 2)]


def test_broken_files_are_reported_and_changed_files_reread(tmp_path, monkeypatch):
    monkeypatch.setattr(live, 'LIVE_EP_DIR', tmp_path)
    monkeypatch.setattr(TS, '_cache', {})
    assert TS.trade_summary()['overall']['count'] == 0
    good = tmp_path / 'live_m1_0001.json'
    good.write_text(json.dumps(ep('live_m1_0001', 1.)), encoding='utf-8')
    (tmp_path / 'live_m1_0002.json').write_text('{broken', encoding='utf-8')
    data = TS.trade_summary()
    assert data['overall']['count'] == 1 and data['failed'] == 1
    good.write_text(json.dumps(ep('live_m1_0001', -1.25)), encoding='utf-8')
    assert TS.trade_summary()['overall']['total_R'] == -1.25


def test_each_method_report_counts_only_its_own_rounds(tmp_path, monkeypatch):
    # 合并曲线 +2,-1,+1,-1 回撤 1R；kk 自己连亏两笔是 2R，混算会掩盖它的风险
    monkeypatch.setattr(live, 'LIVE_EP_DIR', tmp_path)
    monkeypatch.setattr(TS, '_cache', {})
    eps = [ep('a', 2., 1), ep('b', -1., 2, framework='kk'), ep('c', 1., 3), ep('d', -1., 4, framework='kk'),
           ep('e', None, framework='kk')]
    for e in eps:
        (tmp_path / f"live_{e['episode_id']}.json").write_text(json.dumps(e), encoding='utf-8')
    data = TS.trade_summary()
    kk, v1 = data['by_method']['kk'], data['by_method']['v1']
    assert data['overall']['max_drawdown'] == 1 and kk['overall']['max_drawdown'] == 2
    assert (kk['unfilled'], v1['unfilled'], data['unfilled']) == (1, 0, 1)
    assert [t['id'] for t in kk['trades']] == ['d', 'b'] and v1['overall']['total_R'] == 3
