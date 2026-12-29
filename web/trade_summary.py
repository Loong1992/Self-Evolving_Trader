"""战绩汇总：只读已结束的实盘模拟局（episodes_live），统计胜率、盈亏比等。

一笔 = 成交并已平仓的一局；R 按扣除费用后的净值算，净 R > 0 计为盈利。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import live

_cache: dict[Path, tuple] = {}   # 每局存档约 10MB，按修改时间和大小缓存解析结果


def _row(ep: dict) -> dict:
    meta = ep.get('meta') or {}
    steps = ep.get('steps') or []
    r = ep.get('net_R') if ep.get('net_R') is not None else ep.get('result_R')
    # 成交那一步的持仓快照：后续可能延伸 TP2，计划盈亏比只看入场时的设定。
    pos = next((s['position'] for s in steps
                if (s.get('decision') or {}).get('action') == 'filled' and s.get('position')), None)
    plan_rr = None
    if pos and pos.get('initial_risk'):
        plan_rr = abs((pos['tp1'] + pos['tp2']) / 2 - pos['entry']) / pos['initial_risk']   # TP1、TP2 各平一半
    return {'id': ep['episode_id'], 't': steps[-1]['t'] if steps else ep.get('real_time_start') or 0,
            'symbol': ep.get('symbol') or meta.get('symbol') or '', 'interval': meta.get('interval', '15m'),
            'source': (meta.get('source') or '').removesuffix('_live'),
            'method': meta.get('framework') or 'v1',   # 早期存档没有此字段，当时只有 v1
            'side': pos['side'] if pos else '', 'outcome': ep.get('outcome') or '', 'R': r, 'plan_rr': plan_rr}


def _stats(trades: list[dict]) -> dict:
    rs = [t['R'] for t in trades]
    wins, losses = [r for r in rs if r > 0], [r for r in rs if r <= 0]
    avg = lambda xs: sum(xs) / len(xs) if xs else None
    avg_win, avg_loss = avg(wins), avg(losses)
    peak = total = drawdown = 0.0
    for r in rs:
        total += r
        peak = max(peak, total)
        drawdown = max(drawdown, peak - total)
    return {'count': len(rs), 'wins': len(wins), 'losses': len(losses),
            'win_rate': len(wins) / len(rs) if rs else None,
            'avg_win': avg_win, 'avg_loss': avg_loss,
            # 没有盈利或没有亏损时比值无意义，返回空而不是 0 或无穷大
            'payoff': avg_win / -avg_loss if avg_win and avg_loss else None,
            'profit_factor': sum(wins) / -sum(losses) if avg_win and avg_loss else None,
            'plan_rr': avg([t['plan_rr'] for t in trades if t['plan_rr'] is not None]),
            'avg_R': avg(rs), 'total_R': total, 'max_drawdown': drawdown,
            'best': max(rs, default=None), 'worst': min(rs, default=None)}


def summarize(rows: list[dict]) -> dict:
    trades = sorted((r for r in rows if r['R'] is not None), key=lambda r: r['t'])

    def group(*keys):
        groups = {}
        for t in trades:
            groups.setdefault(tuple(t[k] for k in keys), []).append(t)
        return [dict(zip(keys, key), **_stats(ts)) for key, ts in sorted(groups.items())]

    return {'overall': _stats(trades), 'unfilled': len(rows) - len(trades),
            'methods': group('method'), 'markets': group('source', 'symbol', 'interval'),
            'trades': trades[::-1]}


def trade_summary() -> dict:
    rows, failed = [], 0
    for path in live.LIVE_EP_DIR.glob('live_*.json'):
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
            cached = _cache.get(path)
            if cached is None or cached[0] != stamp:
                cached = _cache[path] = (stamp, _row(json.loads(path.read_text(encoding='utf-8'))))
            rows.append(cached[1])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            failed += 1
    # 每个方案一份完整报告，供页面按标签切换；没有任何一局的方案不出现
    by_method = {m: summarize([r for r in rows if r['method'] == m]) for m in sorted({r['method'] for r in rows})}
    return dict(summarize(rows), failed=failed, by_method=by_method)
