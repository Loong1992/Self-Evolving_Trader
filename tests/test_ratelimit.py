"""币安拒绝之后必须真的停下：429 后继续请求会被升级为封 IP，连累本机其他程序。"""
import time

import httpx
import pytest

from microstructure import ratelimit
from web import binance_feed as F


class Clock:
    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    c = Clock(1_800_000_030.0)          # 落在一分钟的第 30 秒
    monkeypatch.setattr(ratelimit.time, 'time', c.time)
    return c


def test_ban_blocks_until_the_time_binance_names(clock):
    gate = ratelimit.Gate()
    end_ms = int((clock.now + 3000) * 1000)
    gate.record(418, {}, f'{{"code":-1003,"msg":"Way too many requests; IP(1.2.3.4) banned until {end_ms}. Please"}}')
    with pytest.raises(ratelimit.Blocked):
        gate.check()
    clock.now += 3000 + ratelimit.BAN_MARGIN - 1
    with pytest.raises(ratelimit.Blocked):   # 封禁刚结束时所有程序一起恢复会再次被封，要多等一会儿
        gate.check()
    clock.now += 2
    gate.check()


def test_refusal_waits_for_the_next_minute(clock):
    gate = ratelimit.Gate()
    gate.record(429, {})
    assert 30 < gate.wait_seconds() <= 31    # 额度按整分钟重置
    gate.record(429, {'Retry-After': '90'})
    assert 90 < gate.wait_seconds() <= 91    # 币安给了更长的等待时间就听它的


def test_short_retry_after_cannot_reopen_inside_the_same_minute(clock):
    gate = ratelimit.Gate()
    gate.record(429, {'Retry-After': '5'})   # 本分钟的计数仍然超限，5 秒后再问还是被拒
    assert 30 < gate.wait_seconds() <= 31


def test_ban_without_details_still_stops(clock):
    gate = ratelimit.Gate()
    gate.record(418, {})
    assert gate.wait_seconds() >= 120


def test_stops_before_the_shared_budget_runs_out(clock):
    gate = ratelimit.Gate(soft_cap=1800)
    gate.record(200, {'X-MBX-USED-WEIGHT-1M': '1799'})
    gate.check()
    gate.record(200, {'X-MBX-USED-WEIGHT-1M': '1800'})
    with pytest.raises(ratelimit.Blocked):   # 余量留给本机的实盘程序
        gate.check()


def test_a_shorter_wait_never_cuts_a_ban_short(clock):
    gate = ratelimit.Gate()
    gate.record(418, {'Retry-After': '600'})
    gate.record(429, {})
    assert gate.wait_seconds() > 590


class FakeClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    def get(self, url, params=None):
        self.calls += 1
        return self.responses.pop(0)


def test_feed_sends_nothing_while_banned(clock, monkeypatch):
    gate = ratelimit.Gate()
    end_ms = int((clock.now + 600) * 1000)
    client = FakeClient([httpx.Response(418, text=f'banned until {end_ms}.'), httpx.Response(200, json=[])])
    monkeypatch.setattr(F, 'GATE', gate)
    monkeypatch.setattr(F, '_client', client)
    with pytest.raises(F.FeedError):
        F._get('/fapi/v1/klines', {})
    for _ in range(5):                       # 轮询线程会不停地再来问
        with pytest.raises(F.FeedError):
            F._get('/fapi/v1/klines', {})
    assert client.calls == 1                 # 封禁期间一个请求都没发出去
    clock.now += 601 + ratelimit.BAN_MARGIN
    assert F._get('/fapi/v1/klines', {}) == []
    assert client.calls == 2


def test_two_methods_on_one_market_share_one_candle_request(monkeypatch):
    calls = []
    monkeypatch.setattr(F, '_kline_cache', {})
    monkeypatch.setattr(F, '_get', lambda path, params: calls.append(params) or [])
    F.klines('BTCUSDT', '1h', 8)             # 方案 A 的轮询
    F.klines('BTCUSDT', '1h', 8)             # 方案 B 的轮询紧随其后
    assert len(calls) == 1
    F.klines('ETHUSDT', '1h', 8)             # 别的市场不能拿到 BTC 的数据
    assert len(calls) == 2
    monkeypatch.setattr(F, '_KLINE_TTL', 0)  # 过期后要重新取，不能一直用旧行情
    F.klines('BTCUSDT', '1h', 8)
    assert len(calls) == 3
