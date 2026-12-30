"""币安请求闸门：被拒绝后先停，等到允许的时刻再发请求。

币安按 IP 计每分钟权重，本机所有程序共用一份额度。收到 429 后继续请求会被升级为
封 IP（418），封禁期间同一台机器上的其他程序也无法访问，所以拒绝之后必须真的停下。
"""
from __future__ import annotations

import re
import threading
import time

_BANNED_UNTIL = re.compile(r'banned until (\d{12,})')
BAN_MARGIN = 30   # 封禁结束后再等这么多秒


def _retry_after(headers) -> float | None:
    try:
        return float(headers.get('Retry-After'))
    except (TypeError, ValueError):
        return None


class Blocked(RuntimeError):
    """闸门关闭期间不发请求。"""


class Gate:
    def __init__(self, soft_cap: int | None = None):
        self.soft_cap = soft_cap          # 本机已用权重达到这个数就停到下一分钟，给其他程序留额度
        self._until = 0.0
        self._lock = threading.Lock()

    def wait_seconds(self) -> float:
        with self._lock:
            return max(0.0, self._until - time.time())

    def check(self) -> None:
        left = self.wait_seconds()
        if left > 0:
            raise Blocked(f'币安限流中，{left:.0f} 秒后再请求')

    def record(self, status: int, headers, text: str = '') -> None:
        """每次收到响应后调用；据此决定接下来要停多久。"""
        now = time.time()
        next_minute = (int(now) // 60 + 1) * 60 + 1
        until = 0.0
        if status == 418:
            banned = _BANNED_UNTIL.search(text or '')
            # 封禁一结束就恢复，会和本机其他程序在同一秒一起请求，马上再被封，所以多等一会儿
            until = (int(banned.group(1)) / 1000 if banned else now + (_retry_after(headers) or 120)) + BAN_MARGIN
        elif status == 429:
            # 建议的等待比本分钟剩余时间短时，本分钟的计数仍然超限，必须等到下一分钟
            until = max(now + (_retry_after(headers) or 0) + 1, next_minute)
        elif self.soft_cap is not None:
            try:
                used = int(headers.get('X-MBX-USED-WEIGHT-1M'))
            except (TypeError, ValueError):
                used = 0
            if used >= self.soft_cap:
                until = next_minute
        if until:
            with self._lock:
                self._until = max(self._until, until)


FUTURES = Gate(soft_cap=1800)   # 合约每分钟 2400；本机合计用到 1800 就停，余量留给实盘程序
SPOT = Gate()
