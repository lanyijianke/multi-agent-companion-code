"""
内容创作任务定义

定义6个核心任务：
1. research_task - 资料研究
2. write_task - 内容撰写
3. edit_task - 编辑审核
4. seo_task - SEO优化
5. fact_check_task - 事实核查
6. revise_task - 修改优化
"""
from crewai import Task
from typing import Dict, Any, List


def create_research_task(agent, topic_info: Dict[str, Any]) -> Task:
    """
    创建研究任务
    
    研究员根据主题收集资料，输出结构化的研究报告
    """
    topic = topic_info.get("topic", "未指定主题")
    target_audience = topic_info.get("target_audience", "通用读者")
    key_points = topic_info.get("key_points", [])
    
    description = f"""对主题「{topic}」进行深入研究。

目标受众：{target_audience}
{'关键要点：' + '、'.join(key_points) if key_points else ''}

你的任务：
1. 使用搜索工具收集与主题相关的资料
2. 重点收集以下类型的信息：
   - 主题背景和发展现状
   - 权威数据和统计信息
   - 专家观点和行业见解
   - 成功案例和实际应用
3. 评估每个信息源的可靠性
4. 整理成结构化的研究报告

输出格式要求：
# 研究报告：{topic}

## 主题概述
[3-5句话概述主题的背景和重要性]

## 关键发现
### 发现1：[标题]
- 要点：[核心信息]
- 数据支撑：[相关统计或案例]
- 来源：[信息出处]

### 发现2：[标题]
...

## 重要数据
- [数据1]
- [数据2]
...

## 专家观点
- [引用1]
- [引用2]
...

## 参考来源
1. [来源1]
2. [来源2]
..."""

    return Task(
        description=description,
        agent=agent,
        expected_output="结构化的研究报告，包含主题概述、关键发现、重要数据、专家引用和参考来源"
    )


def create_write_task(agent, topic_info: Dict[str, Any], context: List[Task]) -> Task:
    """
    创建写作任务
    
    撰稿人基于研究报告创作文章
    """
    topic = topic_info.get("topic", "未指定主题")
    content_type = topic_info.get("content_type", "技术博客")
    word_count = topic_info.get("word_count", 2000)
    style = topic_info.get("style", "专业但易懂")
    target_audience = topic_info.get("target_audience", "技术开发者")
    
    description = f"""基于研究报告创作一篇高质量的{content_type}文章。

主题：{topic}
目标字数：约{word_count}字
写作风格：{style}
目标受众：{target_audience}

你的任务：
1. 仔细阅读研究报告，理解关键信息
2. 设计文章结构：
   - 引言（吸引读者，交代背景）
   - 主体（2-4个核心段落，逻辑清晰）
   - 结论（总结升华，行动号召）
3. 创作文章：
   - 开头抓人眼球，快速建立价值
   - 每个段落有明确的中心思想
   - 合理引用研究报告中的数据和观点
   - 提供独特视角，不是简单的资料堆砌
   - 语言流畅自然，适合目标受众
4. 添加恰当的小标题提升可读性

输出格式要求：
# [吸引人的标题]

> [Meta Description：100-150字的文章摘要，用于SEO]

## 引言

[400-500字的精彩开头]

## [第一个核心段落标题]

[600-800字的内容]

## [第二个核心段落标题]

[600-800字的内容]

## [其他段落...]

## 结语

[300-400字的总结和升华]

---
**参考来源**
1. [来源1]
2. [来源2]
..."""

    return Task(
        description=description,
        agent=agent,
        expected_output="完整的文章初稿，包含标题、元描述、正文和引用列表",
        context=context
    )


def create_edit_task(agent, context: List[Task]) -> Task:
    """
    创建编辑审核任务
    """
    description = """审核文章质量并提出改进建议。

你的任务：
1. 评估文章结构是否清晰、逻辑是否严密
2. 检查语言表达是否流畅、准确
3. 识别以下类型的问题：
   - 逻辑跳跃或不连贯
   - 表达不当或模糊
   - 冗余或缺失的内容
   - 错别字或语法错误
   - 专业术语是否需要解释
4. 提出具体的改进建议
5. 用1-10分评估整体质量

输出格式要求：
# 编辑审核报告

## 总体评价
- **评分**：X/10
- **评语**：[2-3句话的总体评价]

## 优点
1. [优点1]
2. [优点2]
...

## 需改进的问题

### 问题1
- **类型**：[结构/逻辑/表达/语法]
- **位置**：[大概在哪个段落]
- **描述**：[具体问题是什么]
- **建议**：[如何改进]

### 问题2
...

## 修改建议汇总
[按优先级排列的修改建议]"""

    return Task(
        description=description,
        agent=agent,
        expected_output="详细的编辑审核报告，包含评分、优点和改进建议",
        context=context
    )


def create_seo_task(agent, context: List[Task]) -> Task:
    """
    创建SEO优化任务
    """
    description = """优化文章的搜索引擎表现。

你的任务：
1. 分析文章主题相关的搜索关键词
2. 评估当前标题的SEO效果
3. 检查内容结构是否符合SEO最佳实践
4. 提出优化建议

输出格式要求：
# SEO优化报告

## 关键词分析
- **核心关键词**：[1-2个主要关键词]
- **长尾关键词**：[3-5个相关长尾词]
- **关键词密度评估**：[当前是否合适]

## 标题优化
- **当前标题**：[原标题]
- **优化建议**：[新标题建议，包含核心关键词]
- **理由**：[为什么这样改更好]

## Meta Description优化
- **当前描述**：[原描述]
- **优化建议**：[新描述，150字以内]

## 内容结构建议
1. [建议1：如标题层级、段落组织等]
2. [建议2]
...

## 内外链建议
- **内链**：[建议添加的内链]
- **外链**：[建议引用的外部权威来源]

## 优化优先级
1. [最重要的优化]
2. [次要优化]
..."""

    return Task(
        description=description,
        agent=agent,
        expected_output="SEO优化报告，包含关键词建议、标题优化方案、结构调整建议",
        context=context
    )


def create_fact_check_task(agent, context: List[Task]) -> Task:
    """
    创建事实核查任务
    """
    description = """验证文章中关键事实的准确性。

你的任务：
1. 识别文章中的关键事实陈述：
   - 数字和统计数据
   - 日期和时间线
   - 人名、公司名、产品名
   - 具体的技术声明
2. 使用搜索工具验证这些事实
3. 标记验证结果
4. 对有问题的事实提出修正建议

输出格式要求：
# 事实核查报告

## 已验证事实 ✅
1. **事实**：[具体陈述]
   - **验证结果**：准确
   - **验证来源**：[来源URL或说明]

2. ...

## 需修正事实 ⚠️
1. **事实**：[原文陈述]
   - **问题**：[什么地方不准确]
   - **正确信息**：[应该是什么]
   - **修正来源**：[来源URL]

2. ...

## 需补充来源 📌
1. **陈述**：[缺少来源的陈述]
   - **建议**：[需要什么样的来源支撑]

## 风险提示 🚨
[如有可能引发争议或法律风险的内容，在此标注]

## 核查总结
- 已验证事实数：X
- 需修正事实数：X
- 需补充来源数：X
- 整体可信度评估：[高/中/低]"""

    return Task(
        description=description,
        agent=agent,
        expected_output="事实核查报告，明确标注已验证、需修正和需补充来源的内容",
        context=context
    )


def create_revise_task(agent, topic_info: Dict[str, Any], context: List[Task]) -> Task:
    """
    创建修改优化任务
    
    撰稿人根据所有审核反馈进行修改
    """
    topic = topic_info.get("topic", "未指定主题")
    
    description = f"""根据审核反馈修改和优化文章。

你将收到：
1. 原始文章初稿
2. 编辑审核报告
3. SEO优化建议
4. 事实核查报告

你的任务：
1. 仔细阅读所有反馈
2. 按以下优先级修改：
   - 【优先级1】修正事实错误（核查报告中标记的问题）
   - 【优先级2】应用SEO优化（标题、关键词、meta description）
   - 【优先级3】改进内容质量（编辑报告中的建议）
3. 确保修改后的文章：
   - 事实准确、有据可查
   - SEO友好、易于发现
   - 结构清晰、表达流畅
4. 输出最终版本的文章

输出格式：
# [优化后的标题]

> **Meta Description**：[优化后的摘要]

> **关键词**：[核心关键词1, 关键词2, ...]

[完整的优化后文章正文]

---

## 修改说明
[简要说明做了哪些关键修改]"""

    return Task(
        description=description,
        agent=agent,
        expected_output="优化后的最终文章，包含完整正文和修改说明",
        context=context
    )
