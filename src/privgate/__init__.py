"""PRIVGATE 新版实现。

本包对应当前最终化后的版本：
1. 保留多轮 ledger，用于累积隐私风险；
2. 删除 session split 与 verification；
3. 5.4 只保留两种结果：冲突 / 不冲突；
4. 不冲突时，仅做一次语义删除式重写。
"""

from .config import Config
from .models import SessionState, TurnResult
from .pipeline.service import PrivGateService

__all__ = ["Config", "PrivGateService", "SessionState", "TurnResult"]
