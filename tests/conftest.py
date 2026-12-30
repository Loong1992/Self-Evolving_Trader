import pytest

from sim import config, llm


@pytest.fixture(autouse=True)
def _ignore_local_settings(monkeypatch):
    """测试不能读用户在设置页保存的模型：否则会真的调用并消耗额度。
    撮合测试按零费用写期望值；要测费用的用例自己传 costs。"""
    for name in ("OVERRIDE_BASE", "OVERRIDE_MODEL", "OVERRIDE_KEY"):
        monkeypatch.setattr(llm, name, "")
    for name in ("SPREAD_BPS", "SLIPPAGE_BPS", "COMMISSION_BPS"):
        monkeypatch.setattr(config, name, 0.0)
    # 多路管理的原有用例按一个市场一路引擎写期望值；双方案对比的用例自己打开。
    monkeypatch.setattr(config, "DUAL_METHOD_ENABLED", False)
