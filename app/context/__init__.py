"""上下文管理包。

本包负责“把候选历史、摘要、召回原文和长期记忆组装成模型可用上下文”的全部策略，
不直接访问数据库或模型 HTTP；存储与模型适配仍由 orchestrator / provider 提供。

模块分工：
- assembler.py：预算组装主流程（裁剪、去重、历史原文扩展、来源提示入口）
- attribution.py：请求内来源归属（本人原话 / 转述 / 第三方引文 / 未决方案等）
- corrections.py：跨来源显式更正与旧值清理
- protection.py：跨轮决策证据保护、重建前后对比与预算平局约束
- recall.py：会话内早期轮次召回、排序、过滤与截断原文扩展
- summary.py：会话摘要的解析、合并、存储与后台生成

调用关系：orchestrator 收集候选并创建 ModelRequest；
Exp029Provider.generate 委托 ContextAssembler.fit；
assembler 通过 provider 提供的分词与渲染能力执行确定性决策。
各模块被显式导入，不在本文件集中 re-export，以避免循环依赖。
"""
