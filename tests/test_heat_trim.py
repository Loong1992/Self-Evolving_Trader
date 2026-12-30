import json
import time

from web.heat import HeatFeed

NOW = 1_800_000_000 // 60 * 60
WALL = 1300        # 离现价 30% 的大单


def row(k=0):
    r = {i: [5.0 + (i + k) % 3, 0.0, 6] for i in range(700, 1000)}
    r.update({i: [0.0, 5.0 + (i + k) % 3, 6] for i in range(1000, 1301)})
    r[WALL] = [0.0, 900.0, 6]
    return r


def feed(monkeypatch, path=None):
    monkeypatch.setattr(time, 'time', lambda: NOW)
    h = HeatFeed(path)
    h.symbol, h.bin = 'X', 1.0
    return h


def test_ai_text_is_unchanged_by_trimming(monkeypatch):
    """远处的大单和中位数都是给 AI 的依据，裁剪旧数据不能动到它。"""
    h = feed(monkeypatch)
    h.minutes = {NOW - 60 * k: row(k) for k in range(180)}
    before = h._wall_text(1000.0, 10.0)
    assert '1300-1301' in before and '40分钟以上' in before
    h._prune()
    assert h._wall_text(1000.0, 10.0) == before
    assert WALL in h.minutes[NOW - 40 * 60]
    old = h.minutes[NOW - 120 * 60]
    assert min(old) >= 949 and max(old) <= 1050 and len(old) > 90


def test_page_only_gets_cells_near_price(monkeypatch):
    h = feed(monkeypatch)
    h.minutes = {NOW: row()}
    cells = h._columns(720, 0)[0]['c']
    assert len(cells) > 90 and all(949 <= i <= 1050 for i, _ in cells)


def test_restart_keeps_recent_minutes_full(monkeypatch, tmp_path):
    """重启后 AI 仍要看到最近 40 分钟的全部挂单，文件里也只能裁旧的。"""
    p = tmp_path / 'c.jsonl'
    h = feed(monkeypatch, p)
    h.minutes = {NOW - 60 * k: row(k) for k in range(1, 180)}
    h._persist_new()
    before, size = h._wall_text(1000.0, 10.0), p.stat().st_size
    h._compact_cache()
    assert p.stat().st_size < size * 0.7
    assert len(p.read_text().splitlines()) == 179
    again = HeatFeed(p)
    again.set_symbol('X', 4000.0)      # nice_bin(4000) = 1，与存盘一致
    assert again.bin == 1.0 and len(again.minutes) == 179
    assert again._wall_text(1000.0, 10.0) == before
    assert max(again.minutes[NOW - 120 * 60]) <= 1050
