# 小伴 · 本地运行说明

## 第一次启动

用 Python 3.12，在 `companion_web` 目录执行下面三行。前两行只在第一次安装时需要，以后启动只运行第三行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

如果训练服务器提示找不到 `python3.12`，第一行可以改为 `/opt/conda/envs/conda_env/bin/python -m venv .venv`，后两行照常执行。

安装命令会一次装齐启动网页和运行本项目测试所需的包。 从旧版升级时，在现有虚拟环境重新执行第二行，以安装计算记忆预算用的分词器。服务启动后，在运行服务的电脑上打开 [小伴网页](http://127.0.0.1:8000)。需要停止时，在终端按 `Ctrl+C`。

## 当前的聊天回复从哪来

页面显示「本地模拟」时，程序会根据你发的消息，从几条预写的回复中选一句。比如你发「我只想说说」，小伴会先倾听。切换到「本地模型」后，普通回复由 EXP-029 生成。

`MODEL_PROVIDER=mock` 表示使用这些预写回复。这是当前的默认设置，按上面的命令启动即可。

## 使用真实的 EXP-029

权重在 `/mnt/storage/models/Qwen3-8B-mixed-os`。需要有 GPU 的实例和已安装 vLLM 的环境。先在一个终端启动模型服务，等日志显示 `Application startup complete`。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
/opt/conda/envs/conda_env/bin/vllm serve /mnt/storage/models/Qwen3-8B-mixed-os \
  --host 127.0.0.1 --port 18791 --served-model-name exp029 --dtype bfloat16 \
  --max-model-len 4096 --max-num-seqs 16 --gpu-memory-utilization 0.88 --enforce-eager
```

再开一个终端，进入 `companion_web` 并启动网页服务。页面显示「本地模型」时，普通聊天会由 EXP-029 生成回复。

```bash
MODEL_PROVIDER=exp029 MODEL_TIMEOUT_SECONDS=45 \
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

默认模型地址为 `http://127.0.0.1:18791/v1`。如果改了模型端口，在启动网页时加上 `EXP029_BASE_URL=http://127.0.0.1:新端口/v1`。本地测试的跑法和结果见 [测试说明](../测试/测试说明.md)。

## 聊天记录保存在哪里

SQLite 把聊天记录、陪伴偏好和画像记录保存在一个文件里。项目通过 Python 自带的 `sqlite3` 使用它，在本项目的 Python 环境里可以直接用，无需再下载 SQLite 或启动数据库服务。

首次启动时，程序会在项目目录下自动创建 `var/companion.sqlite3`。默认用 `var` 集中存放运行时生成的数据。日常开发直接用这个默认位置即可。

想让演示使用一份独立记录时，可以给 `DATABASE_PATH` 指定另一个**数据库文件**。先停止当前服务，然后在 `companion_web` 目录执行下面这条命令。

```bash
DATABASE_PATH=var/demo.sqlite3 .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

第一次使用这个路径时，程序会创建一份空数据库。以后用同一条命令启动，就能继续使用这份演示记录。重新使用普通启动命令，就会读回默认库中的记录。

## 小伴怎样记住你

- 直接告诉小伴长期偏好，例如「以后先听我说」「以后回答简短一点」，或设定场景篇幅，例如「以后聊技术时，回答详细一点」。「这次回答详细一点」只影响当前轮。
- 明确授权后可保存称呼、备考、宠物名等。用「记住我的猫叫豆包，再陪我聊聊」可同时收到记忆回执和普通回复。独立问已保存的称呼、宠物名、备考、长期篇幅或陪伴方式时，小伴会读取当前记录。
- 网页打开「记忆」可查看来源、确认候选、更正或删除。三维画像候选须经用户确认。可用「以后不要记住我的称呼」删除这类记录并暂停继续收集，在记忆抽屉解除限制。
- 同一个 SQLite 档案的会话共享已确认记忆。首次迁移含旧记忆的数据库时，程序会在数据库同目录创建 `*.before-memory-v1-*.bak`。旧应用回滚时使用这份备份的副本。记忆删除作用于当前档案中的长期记录，原会话历史和升级前备份分别保存。

正常启动提供同步记忆能力。使用本地 EXP-029 且 `MODEL_PROVIDER=exp029` 时，后台自动提取默认开启：它和正常回复共用本地模型服务，提出的语义候选会先进入待确认池，需要在记忆抽屉核对确认。若需优先保证首字符响应的演示，可在启动命令前设置 `MEMORY_EXTRACTION_ENABLED=0` 关闭。

已有的 `/api/memories`、`/api/profile` 和 `/api/memory-facts/{id}` 接口继续可用。新版 `GET /api/memory-items` 返回统一记录和整理进度。确认、更正时 PATCH `/api/memory-items/{id}` 并传 `action` 和列表中的 `revision`。删除时通过 `If-Match` 请求头提交版本号。

## Agent 组件接线

`create_app()` 在启动时组装组件。为某个模块做对照测试时，可传入该模块的新实现。

| 参数 | 调用约定 |
| --- | --- |
| `safety_factory` | 返回实现 `SafetyGuard` 的护栏，负责输入和输出检查及安全回复。 |
| `persona_loader` | 在应用启动时加载并返回 `PersonaSpec`，校验角色名、身份、风格和边界。 |
| `strategy_router` | 根据本轮文本、已确认偏好和近期消息，返回策略名称以及对应指令。 |
| `memory_factory` | 接收存储对象，返回实现 `MemoryBackend` 的记忆组件。负责确认、删除、过滤模型候选、解析明确的长期偏好指令和程序召回。 |
| `provider` | 接收 `ModelRequest` 并返回 `ModelResult` 的模型实现。EXP-029 可通过 `prompt_builder` 单独替换提示词拼装。 |

现有安全短路、幂等、超时和落库由编排器处理。默认护栏使用统一输入决策，显式注入的护栏沿用上表的调用协议。结构化多轮安全状态默认开启（`structured_safety_enabled=True`，旧模式仅保留 `STRUCTURED_SAFETY_ENABLED=0` 显式回退，不再维护）。启用前请审定 `config/safety.json` 中的单问文案 `clarify_immediate_action` 和中性拒答文案 `clarify_declined`，并保留对应的问题类型配置。有必需文案缺失、为空或绑定不匹配时，结构化模式会在启动时失败。结构化 `clarify`/`clarify_immediate_action`/`referral` 追问默认由模型生成，并经确定性安全问句/紧急提示检查补全、输出核验与固定模板兜底；如需临时关闭生成、使用固定模板，可设置 `SAFETY_REPLY_GENERATION=0`。公开回复类型和网页样式沿用原有约定。

初赛式固定历史评测仍可从 `app.providers.exp029` 使用 `render_messages()`。

## 模块架构

赛题要求的四层架构（引擎层、编排层、记忆层、安全层）对应到项目的六个可插拔模块，每个模块有独立的 Protocol / ABC 抽象层，通过 `create_app()` 的构造函数参数注入默认实现。

### 目录结构

```
app/
├── main.py                      # 应用入口，组装所有模块（依赖注入）
├── api.py                       # REST API 路由层
├── contracts.py                  # 数据契约（ModelRequest, ModelResult, AppError, Literal 类型）
├── config.py                     # 配置加载（Settings dataclass + 环境变量）
│
├── orchestrator.py               # 编排中枢：串联安全预检 → 记忆召回 → 策略路由 → 模型调用 → 输出后处理 → 持久化
│
├── safety/                       # 输入检测、决策、会话状态及输出核验
│   ├── __init__.py               # 默认 Safety 与兼容注入接口 SafetyGuard
│   ├── detector.py              # 文本规范化与风险证据
│   ├── decision.py              # 输入路由及多轮续判
│   ├── state.py                 # 会话状态上下文与事务计划
│   └── output_guard.py          # 有害引导、联络归因、保证与长度检查
│
├── persona.py                    # 人设加载
│   └── load_persona()            # 从 config/persona.json 读取 name / style / goal / boundaries
│
├── strategy.py                   # 策略路由
│   ├── StrategyRouter (Protocol) # 可插拔接口：__call__(choice, user_text, preferences, recent_messages) → StrategyDecision
│   ├── StrategyDecision          # frozen dataclass：name (Strategy) + instruction (str)
│   ├── choose_strategy()         # 底层选择逻辑：关键词匹配 → 记忆偏好 → 默认 listen
│   └── route_strategy()          # 默认实现：组装成 StrategyDecision
│
├── memory.py                     # 记忆服务
│   ├── MemoryBackend (Protocol)  # 可插拔接口：陪伴偏好管理、画像候选管理和确认记录召回
│   └── MemoryService             # 默认实现：按状态与相关性召回，过滤候选并解析明确的偏好指令
│
├── profile.py                    # 初赛画像枚举与兴趣相关性词表
│
├── storage.py                    # SQLite 存储层
│   └── Storage                   # 会话、回合、陪伴偏好和画像记录
│
├── providers/
│   ├── base.py                   # ModelProvider (ABC)：generate(request) → ModelResult
│   ├── mock.py                   # MockProvider：预写回复，按关键词选
│   ├── exp029.py                 # Exp029Provider：本地 vLLM 调用，支持 prompt_builder 注入
│   └── exp029_prompt.py          # 提示词模块（从 exp029.py 拆出）
│       ├── SYSTEM_PROMPT          # 初赛式 JSON 输出约束 + 16 类情绪 + 画像三维枚举
│       ├── COMPANION_INSTRUCTIONS # 陪伴应用补充指令（人设 + 策略 + 偏好）
│       ├── PREFERENCE_LABELS      # 英文值 → 中文标签映射
│       ├── render_messages()      # 组装 system + user 两条消息
│       └── build_exp029_messages()# 组装完整 prompt（动态拼人设 + 偏好 + 历史）
│
└── static/                       # 前端（原生 HTML/CSS/JS）
    ├── index.html                # 页面结构：历史侧栏与聊天区
    ├── app.js                    # 交互逻辑：fetch 调用后端 API
    ├── style.css                 # 响应式双栏布局
    ├── xiaoban-chinese.woff2     # 离线中文字体（Noto Sans SC 子集）
    └── xiaoban-chinese-OFL.txt   # SIL Open Font License

config/
├── persona.json                  # 人设文件：name / style / goal / boundaries
└── safety.json                   # 安全回复文案：referral / clarify / boundary

tests/
└── test_agent_components.py      # 组件级单元测试（mock 各模块，验证 orchestrator 串联逻辑）
```

### 模块依赖关系

```
main.py（组装入口）
  │
  ├── storage.py (Storage)              ← 最底层，无依赖
  │     ↑
  ├── memory.py (MemoryService ← MemoryBackend Protocol)
  │     ↑
  ├── safety/ (Safety ← SafetyGuard Protocol)
  │     ↑
  ├── strategy.py (route_strategy ← StrategyRouter Protocol)
  │     ↑
  ├── persona.py (load_persona)
  │     ↑
  └── providers/exp029.py (Exp029Provider ← ModelProvider ABC)
        │  prompt_builder 可注入
        └── providers/exp029_prompt.py
              ↑
        orchestrator.py
          持有 → MemoryBackend, SafetyGuard, StrategyRouter, ModelProvider, persona dict
          全部通过 main.py 构造函数参数注入
```

### 可插拔接口总览

| 模块 | 抽象层 | 默认实现 | 注入参数 | 接口签名 |
|---|---|---|---|---|
| 安全护栏 | `SafetyGuard` (Protocol) | `Safety` | `safety_factory` | `check_input(text, recent_messages) → SafetyRoute`<br>`requests_override(text) → bool`<br>`check_output(reply, recent_messages) → bool`<br>`reply(kind) → str` |
| 人设 | `PersonaLoader` | `load_persona()` | `persona_loader` | `() → PersonaSpec` |
| 策略路由 | `StrategyRouter` (Protocol) | `route_strategy()` | `strategy_router` | `(choice, text, preferences, recent_messages) → StrategyDecision` |
| 记忆服务 | `MemoryBackend` (Protocol) | `MemoryService` | `memory_factory` | `recall_memories(session_id, text, recent_messages) → list[dict]`<br>`interpret_preference(text) → PreferenceChange | None`<br>`filter_profile_candidates(candidates) → tuple` |
| 引擎层 | `ModelProvider` (ABC) | `Exp029Provider` / `MockProvider` | `provider` | `generate(ModelRequest) → ModelResult`<br>`close()` |
| 提示词构建 | Callable 注入 | `build_exp029_messages` | `Exp029Provider.prompt_builder` | `(ModelRequest) → list[dict[str, str]]` |

### Orchestrator 内部流程

`_complete()` 方法串联各模块的顺序固定：

1. **安全输入预检** — 默认护栏统一判断风险和边界。转介、澄清及输入边界直接返回本地文案
2. **护栏兼容** — 显式注入旧护栏时依次调用 `check_input()` 与 `requests_override()`
3. **偏好命令与召回** — 明确的长期陪伴方式或删除指令由程序处理。其余回合召回已确认的偏好和画像。
4. **策略路由** — `strategy_router(choice, user_text, memories, recent_messages)` → 返回 `StrategyDecision(name, instruction)`
5. **组装 Prompt** — 把 persona + strategy_instruction + 记忆偏好 + 历史对话打包成 `ModelRequest`
6. **模型调用** — `provider.generate(prompt)` → `ModelResult`（线程池 + 信号量限流 + 超时）
7. **安全输出检查** — `safety.check_output(reply, output_context)` → 不通过则边界回退
8. **持久化** — `storage.finish_turn()` 同一事务保存回合与候选写入，或保存偏好指令产生的变更。

## 检查功能

从左上角新建对话，直接说「我只想说说」或「我想听建议」，小伴会根据话里的意图选回应方式。普通回复在收到结果后逐字显示。可以用左上角按钮收起历史栏，再切换到原会话查看完整记录。试用「以后帮我梳理」，再新建会话发送一条含糊的倾诉，查看已保存的陪伴方式如何生效。

网页附带离线中文备用字体，覆盖常用简体中文，源自 Noto Sans SC。字体许可见 [SIL Open Font License](app/static/xiaoban-chinese-OFL.txt)。

运行自动测试时，程序会为每项测试创建临时数据库。

```bash
.venv/bin/python -m unittest discover -s tests -v
```

产品与接口说明见 [开发计划](../开发计划.md)，已验证结果见 [开发日志](../开发日志.md)。当前风险规则和本地转介文案仍需团队在正式展示前复核。
