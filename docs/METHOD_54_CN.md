# 5.4 RELATED 子集选择（当前代码对应版）

本节是代码接口摘要；完整、唯一的方法规范见第三次修改目录中的
《PrivGate_系统方法最小修改方案_已批准基线.md》。

## 输入与冲突

历史 ledger 和当前 MUST 构成基线 (B)。若

\[
I(B)>\tau_I \quad\text{or}\quad H(B)>\tau_H,
\]

系统直接 fail-close，不执行 RELATED 搜索或 rewrite。IRRELEVANT 不进入搜索；每个
RELATED 必须具有 Call B 给出的整数边际效用 (u_i\in\{1,2,3\})。

## 剩余预算感知目标

基线在两轴上的剩余预算为

\[
s_I=\max(0,\tau_I-I(B)),\qquad
s_H=\max(0,\tau_H-H(B)).
\]

对 RELATED 子集 (Q)，必须用完整风险公式计算 (B\cup Q)，并令

\[
C(Q)=\min\left(1,\max\left\{
\frac{\Delta I(Q)}{s_I},
\frac{\Delta H(Q)}{s_H}
\right\}\right),
\]

其中零剩余预算轴只允许零增量。保留效用比例和最终目标为

\[
\bar U(Q)=\frac{\sum_{e_i\in Q}u_i}{\sum_{e_i\in R}u_i},\qquad
J(Q)=\bar U(Q)[1-C(Q)].
\]

该目标把当前任务效用与最紧张隐私轴的剩余预算比例相乘；它是未知未来任务预算机会
成本的在线 proxy，不是整个会话的全局最优保证。

## 求解器与并列规则

- (n\le18)：精确 branch-and-bound。只使用单调预算剪枝和可证明安全的目标上界
  剪枝，结果必须与独立枚举全部 (2^n) 个子集一致；最坏情况仍为指数级。
- (n>18)：使用同一 (J) 的固定 forward greedy，仅作为部署 fallback。
- 并列时依次比较：更大 (J)、更小 (C)、更大原始效用、更少候选、排序后 ID
  tuple 的字典序。

日志记录 `search_mode`、候选数、评估子集数、剪枝计数、(U,\bar U,\Delta I,
\Delta H,C,J) 和并列键。

## 重写

最终保留集合为 MUST 加已选 RELATED；删除集合为未选 RELATED 加 IRRELEVANT。只有
删除集合非空时，宿主按待删原子事实的原文字符串全局屏蔽全部大小写等价命中，并合并
重叠区间。`mask` 模式直接输出 `[PRIVATE]` 屏蔽稿，不调用模型；默认 `llm` 模式只把
预屏蔽草稿交给一次 rewrite 调用做必要的流畅化，不向模型提供待删原值。

rewrite 只是落实已经完成的 keep/delete 决策，不再成为 conflict 条件。模型异常、空输出、
保留内部标记或重新引入待删事实时，系统返回确定性屏蔽稿并照常更新 ledger；不做新增词、
词序或保留事实校验，也不增加验证或重试调用。I/H 和选择器仍为确定性本地计算，不增加
SLM 调用。
