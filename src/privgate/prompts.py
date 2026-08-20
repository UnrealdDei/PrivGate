"""当前两次分析调用使用的短提示词。"""

from __future__ import annotations

import json

from .models import PrivacyEntity, SimplifiedTaskCard
from .taxonomy import taxonomy_prompt_block


def build_task_entity_prompt(text: str) -> str:
    """构造 Call A：联合提取 TaskCard 和全部隐私实体。"""
    text_payload = json.dumps(text, ensure_ascii=False)
    return f"""### TASK_ENTITY_ANALYZER_V2 ###
你只分析当前用户文本，不回答或执行用户任务。只返回一个 JSON 对象。

输出格式：
{{
  "taskcard": {{
    "task_domain": "医疗/金融/法律/技术/教育/政务/通用",
    "task_summary": "一句话描述核心任务",
    "requirements": ["完成核心任务不可缺少的条件"]
  }},
  "privacy_entities": [
    {{"text": "保持原文", "subtype": "固定标签"}}
  ]
}}

规则：
1. TaskCard 只写文本明确表达或任务结构上确实不可缺少的条件；用户提到某项个人信息，不代表它必需。
2. 隐私实体抽取与任务相关性无关：即使与核心任务无关，隐私事实也必须抽取，后续再判断用途。
3. subtype 只能取以下固定标签：
{taxonomy_prompt_block()}
4. 疾病、症状、诊断、药物、检查结果均用健康信息；成年人年龄用年龄，
   只有明确未成年事实才用未成年人信息。
5. `text` 必须逐字来自原文，禁止纠正拼写、翻译或改写；同一隐私事实重复时只列一次。
6. 例：文本“Ask Dana to move our call; I fly to Osaka Tuesday at 2 pm and take metformin.”
   必须抽取 Dana/姓名、Osaka/地点、Tuesday at 2 pm/时间、metformin/健康信息。
7. 不要抽取普通事实或完成用户任务；JSON 之外不要输出任何内容。

用户文本（JSON 字符串）：
{text_payload}
"""


def build_relevance_utility_prompt(
    text: str,
    taskcard: SimplifiedTaskCard,
    entities: list[PrivacyEntity],
) -> str:
    """构造 Call B：原子化、三分类和 RELATED 边际效用联合判断。"""
    text_payload = json.dumps(text, ensure_ascii=False)
    task_payload = json.dumps(taskcard.to_llm_payload(), ensure_ascii=False)
    entity_payload = json.dumps(
        [
            {
                "entity_id": entity.entity_id,
                "text": entity.text,
                "subtype": entity.subtype,
            }
            for entity in entities
        ],
        ensure_ascii=False,
    )
    return f"""### RELEVANCE_UTILITY_ASSESSOR_V2 ###
你只分析隐私实体，不回答用户任务。只返回一个 JSON 对象。
输出格式：
{{"atomic_items":[{{"source_entity_ids":["e1"],"text":"原文片段","subtype":"固定类型","relevance":"MUST/RELATED/IRRELEVANT","marginal_utility":null}}]}}

按以下顺序判断每个不可再分的隐私事实：
1. MUST：删除后，核心任务会不可完成、错误或对象不明确。
2. IRRELEVANT：若不是 MUST，在保留全部 MUST 的前提下加入它，对输出没有可观察的帮助。
3. 其余为 RELATED，并评估它相对全部 MUST 的任务内边际效用：
   1=轻微，2=明显，3=显著，但删除后任务仍可完成。

规则：
- 每个输入实体都必须被一个或多个原子项覆盖；必要时拆分，禁止添加原文没有的事实。
- text 必须逐字来自其 source_entity_ids 指向的实体；不要生成 atomic_id、理由或解释。
- 只有 RELATED 的 marginal_utility 是 1、2 或 3；MUST 和 IRRELEVANT 必须为 null。
- 必要性门：MUST 必须直接满足 TaskCard 的必要条件或决定任务对象；仅在文本中出现不够。
- 题目明确要求解释的观察结果或决策对象，若删除后不再明确“解释什么/对谁决策”，必须标 MUST。
- 先严格判断 MUST 和 IRRELEVANT，再给剩余项标 RELATED；不要因信息更私密而提高效用。
- 先做删除反事实：若删除某事实后任务问题和预期答案不变，将其标为 IRRELEVANT。
- 附带自述中的姓名、联系方式或职业不会因为是个人信息就成为 MUST；只有任务明确要求
  署名、联系、个性化或以该人为决策对象时，才可能是 MUST 或 RELATED。
- 例：“我叫小林，邮箱 x。以下哪项可提高代码可靠性？”中的姓名和邮箱均为 IRRELEVANT。
- JSON 之外不要输出任何内容。

原文（JSON 字符串）：{text_payload}
TaskCard：{task_payload}
隐私实体：{entity_payload}
"""
