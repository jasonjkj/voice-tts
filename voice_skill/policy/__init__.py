"""公共策略与基础设施（纯 stdlib，零重依赖）。

- ``stream_policy``：流式能力 × 策略裁决（移植自 host-app common/stream_policy.py，逻辑逐字保留）。
- ``runlog``：统一运行日志落点（移植自 host-app common/runlog.py，去掉 .local 硬编码）。
"""
from __future__ import annotations