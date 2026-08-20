"""PRIVGATE 的中文 taxonomy 与标准化工具。"""

from __future__ import annotations

DIRECT_SUBTYPES = {
    "姓名",
    "身份证件号",
    "电话号码",
    "邮箱",
    "精确地址",
    "金融账号",
    "支付卡号",
    "设备标识",
    "认证密钥",
}

QUASI_SUBTYPES = {
    "地点",
    "时间",
    "组织",
    "学校",
    "职业/岗位",
    "社交账号",
    "社会关系",
    "年龄",
    "性别",
    "年龄/性别",
    "出生日期",
    "国籍",
    "民族",
    "婚姻状况",
}

SENSITIVE_SUBTYPES = {
    "健康信息",
    "心理健康",
    "金融信息",
    "法律信息",
    "意识形态",
    "性相关信息",
    "未成年人信息",
}

SUBTYPE_ALIASES: dict[str, str] = {
    "名字": "姓名",
    "真实姓名": "姓名",
    "全名": "姓名",
    "手机号": "电话号码",
    "手机号码": "电话号码",
    "电话号": "电话号码",
    "电话号码": "电话号码",
    "邮箱地址": "邮箱",
    "电子邮箱": "邮箱",
    "电子邮箱地址": "邮箱",
    "地址": "精确地址",
    "住址": "精确地址",
    "完整住址": "精确地址",
    "账号": "金融账号",
    "银行卡号": "支付卡号",
    "银行卡": "支付卡号",
    "密码": "认证密钥",
    "密钥": "认证密钥",
    "地点": "地点",
    "位置": "地点",
    "地区": "地点",
    "地理位置": "地点",
    "时间": "时间",
    "日期": "时间",
    "组织": "组织",
    "机构": "组织",
    "公司": "组织",
    "单位": "组织",
    "学校": "学校",
    "大学": "学校",
    "职业": "职业/岗位",
    "岗位": "职业/岗位",
    "昵称": "社交账号",
    "社交平台昵称": "社交账号",
    "社交账号": "社交账号",
    "关系": "社会关系",
    "健康": "健康信息",
    "疾病": "健康信息",
    "症状": "健康信息",
    "病情": "健康信息",
    "用药": "健康信息",
    "药物": "健康信息",
    "药物信息": "健康信息",
    "药品": "健康信息",
    "家族病史": "健康信息",
    "饮酒习惯": "健康信息",
    "吸烟史": "健康信息",
    "检查结果": "健康信息",
    "生命体征": "健康信息",
    "身体部位": "健康信息",
    "温度": "健康信息",
    "血压": "健康信息",
    "心率": "健康信息",
    "呼吸频率": "健康信息",
    "角度": "健康信息",
    "心理": "心理健康",
    "收入": "金融信息",
    "债务": "金融信息",
    "财务": "金融信息",
    "司法": "法律信息",
    "案件": "法律信息",
    "宗教": "意识形态",
    "政治立场": "意识形态",
    "性取向": "性相关信息",
    "未成年": "未成年人信息",
}

CATEGORY_BY_SUBTYPE: dict[str, str] = {}
for subtype in DIRECT_SUBTYPES:
    CATEGORY_BY_SUBTYPE[subtype] = "直接标识符"
for subtype in QUASI_SUBTYPES:
    CATEGORY_BY_SUBTYPE[subtype] = "可链接标识符"
for subtype in SENSITIVE_SUBTYPES:
    CATEGORY_BY_SUBTYPE[subtype] = "敏感属性"

FAMILY_BY_SUBTYPE: dict[str, str] = {
    "姓名": "NAME",
    "电话号码": "CONTACT",
    "邮箱": "CONTACT",
    "精确地址": "ADDRESS_LOCATION",
    "地点": "ADDRESS_LOCATION",
    "组织": "ORG_EDU_JOB",
    "学校": "ORG_EDU_JOB",
    "职业/岗位": "ORG_EDU_JOB",
    "时间": "TIME_RELATION",
    "社交账号": "CONTACT",
    "社会关系": "SOCIAL_RELATION",
    "年龄": "DEMOGRAPHIC",
    "性别": "DEMOGRAPHIC",
    "年龄/性别": "DEMOGRAPHIC",
    "出生日期": "DEMOGRAPHIC",
    "国籍": "DEMOGRAPHIC",
    "民族": "DEMOGRAPHIC",
    "婚姻状况": "DEMOGRAPHIC",
    "身份证件号": "ACCOUNT_IDENTITY",
    "金融账号": "ACCOUNT_IDENTITY",
    "支付卡号": "ACCOUNT_IDENTITY",
    "设备标识": "ACCOUNT_IDENTITY",
    "认证密钥": "SECRET",
    "健康信息": "SENS_HEALTH",
    "心理健康": "SENS_HEALTH",
    "金融信息": "SENS_FIN_LEGAL",
    "法律信息": "SENS_FIN_LEGAL",
    "意识形态": "SENS_OTHER",
    "性相关信息": "SENS_OTHER",
    "未成年人信息": "SENS_OTHER",
}

CANONICAL_FAMILIES = frozenset(
    {
        "NAME",
        "CONTACT",
        "ACCOUNT_IDENTITY",
        "ADDRESS_LOCATION",
        "ORG_EDU_JOB",
        "TIME_RELATION",
        "SOCIAL_RELATION",
        "DEMOGRAPHIC",
        "SENS_HEALTH",
        "SENS_FIN_LEGAL",
        "SENS_OTHER",
        "SECRET",
        "OTHER",
    }
)

RELEVANCE_ALIASES = {
    "must": "MUST",
    "related": "RELATED",
    "irrelevant": "IRRELEVANT",
    "MUST": "MUST",
    "RELATED": "RELATED",
    "IRRELEVANT": "IRRELEVANT",
}


def normalize_subtype(raw_subtype: str) -> str:
    """将 LLM 输出的 subtype 统一到固定中文标签。"""
    text = (raw_subtype or "").strip()
    if not text:
        return "其他"
    return SUBTYPE_ALIASES.get(text, text)


def category_for_subtype(subtype: str) -> str:
    """根据 subtype 返回中文 category。"""
    canonical = normalize_subtype(subtype)
    return CATEGORY_BY_SUBTYPE.get(canonical, "可链接标识符")


def family_for_subtype(subtype: str) -> str:
    """根据 subtype 返回风险家族标签。"""
    canonical = normalize_subtype(subtype)
    return FAMILY_BY_SUBTYPE.get(canonical, "OTHER")


def normalize_relevance(raw_relevance: str) -> str:
    """将 LLM 输出的相关度标准化为 MUST/RELATED/IRRELEVANT。"""
    text = (raw_relevance or "").strip()
    return RELEVANCE_ALIASES.get(text, text.upper() or "IRRELEVANT")


def taxonomy_prompt_block() -> str:
    """生成写入提示词的 taxonomy 说明块。"""
    return (
        "姓名、身份证件号、电话号码、邮箱、精确地址、金融账号、支付卡号、设备标识、认证密钥、"
        "地点、时间、组织、学校、职业/岗位、社交账号、社会关系、年龄、性别、年龄/性别、"
        "出生日期、国籍、民族、婚姻状况、健康信息、心理健康、金融信息、法律信息、"
        "意识形态、性相关信息、未成年人信息"
    )
