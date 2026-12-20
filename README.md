# 小伴 · 本地运行说明

## 一键启动（推荐）

项目已放在持久盘 `/mnt/storage/companion_web`，虚拟环境 `.venv`、正式数据库 `var/companion.sqlite3` 和账号数据 `var/accounts/` 都随项目放在该目录。日常启动不需要重新安装依赖，也不需要分别打开两个终端。

```bash
cd /mnt/storage/companion_web
./scripts/start.sh -d
```

- 默认同时启动本地 EXP-029 模型服务（`127.0.0.1:18791`，仅本机可连）和网页服务（默认监听 `0.0.0.0:8000`）；前端静态页面由网页服务直接提供。
- 后台启动完成后，终端会打印本机地址和局域网地址。在运行服务的电脑上打开 [小伴网页](http://127.0.0.1:8000)；在同一局域网的另一台电脑上，使用启动输出里的 `http://<本机局域网IP>:8000`。停止服务执行：

```bash
cd /mnt/storage/companion_web
./scripts/stop.sh
```

- 需要在前台查看日志时执行 `./scripts/start.sh`，按 `Ctrl+C` 会同时停止本次启动的模型和网页服务。
- 后台日志位于 `var/logs/vllm.log` 和 `var/logs/web.log`。
- 默认使用正式库 `var/companion.sqlite3` 和 `MODEL_PROVIDER=exp029`。仅使用本地模拟回复时执行 `MODEL_PROVIDER=mock ./scripts/start.sh -d`；修改网页端口可执行 `PORT=8001 ./scripts/start.sh -d`；如果只想让本机访问，执行 `HOST=127.0.0.1 ./scripts/start.sh -d`。
- 如果模型服务已经在 `18791` 端口运行，启动脚本会直接复用；重复启动网页前请先执行 `./scripts/stop.sh`。`stop.sh` 也会清理工作目录在本项目下、但之前手动启动而没有 PID 文件的网页/模型进程。

## 断网演示怎么用（本机和另一台电脑）

演示当天没有外网也能运行：模型权重、网页资源和数据库都在本机，页面不加载外部 CDN，也不需要登录。但远程 IDE 的端口转发、在线预览链接和在线助手在断网后会失效，所以现场请直接使用下面的地址。

### 演示前准备（还没断网时）

1. 在运行服务的电脑上先停止旧进程，再启动并预热一次：

```bash
cd /mnt/storage/companion_web
./scripts/stop.sh
./scripts/start.sh -d
```

启动脚本会等模型和网页都就绪后再返回，并打印类似下面的地址（IP 以实际输出为准）：

```
服务已启动：
  本机浏览器打开： http://127.0.0.1:8000
  同一局域网的其他电脑打开： http://10.244.253.195:8000
```

2. 在这台电脑浏览器打开 `http://127.0.0.1:8000`，进入「演示记忆账号」发一条消息，确认能正常回复并完成模型预热。之后可以直接断网，已启动的服务会继续运行，刷新页面也不需要外网。
3. 如果准备用另一台电脑演示：让两台设备连接同一个 Wi-Fi、局域网或手机热点，在另一台电脑浏览器打开启动输出中的局域网地址（例如 `http://10.244.253.195:8000`），提前确认能打开页面。另一台电脑如果开了代理/VPN，请先关闭，避免局域网地址被代理拦截。
4. 提前在服务机上放行 `8000` 端口（见下方“防火墙放行”）。

### 断网当天怎么用

- **服务已提前启动**：不要执行 `stop.sh` 或重启，直接在演示电脑浏览器输入上面的地址即可。
- **当天才启动**（断网也能启动，但模型首次加载需要等待一段时间）：

```bash
cd /mnt/storage/companion_web
./scripts/start.sh -d
```

- 停止服务：`./scripts/stop.sh`。

| 演示方式 | 浏览器打开 | 说明 |
| --- | --- | --- |
| 用运行服务的这台电脑演示 | `http://127.0.0.1:8000` | 最稳妥，不依赖网络和防火墙，建议作为保底方案。 |
| 用另一台电脑或笔记本演示 | `http://<服务机局域网IP>:8000` | 两台设备必须在同一局域网或手机热点；服务机必须监听 `0.0.0.0:8000` 且防火墙放行 `8000`。 |

注意：

- `127.0.0.1` 只代表浏览器所在的那台电脑。在另一台电脑输入 `127.0.0.1:8000` 会去访问它自己，必然打不开；必须填服务机的局域网 IP。
- 换 Wi-Fi 或热点后 IP 可能变化。以启动脚本输出为准，也可以在服务机上执行 `hostname -I` 查看。
- 只开放网页端口 `8000`，不要对外开放模型端口 `18791`。模型始终在服务机上运行，另一台电脑只访问网页。
- 另一台没有 GPU 和模型权重的电脑不能自己运行 `start.sh` 提供模型服务，直接访问服务机即可。
- 如果启动时提示网页服务已在运行，先执行 `./scripts/stop.sh`，再执行 `./scripts/start.sh -d` 重新启动，确保监听地址是 `0.0.0.0:8000`。
- 后台模式使用独立会话启动，关闭 SSH 或终端窗口后服务仍会继续运行；现场演示时不要误关服务机电源或休眠。

### 防火墙放行（提前在服务机上执行一次）

Ubuntu / Debian：

```bash
sudo ufw status
sudo ufw allow 8000/tcp
```

CentOS / RHEL：

```bash
sudo firewall-cmd --permanent --add-port=8000/tcp
sudo firewall-cmd --reload
```

如果服务器在云平台或有安全组，还需放行同一局域网/热点网段访问 `8000/tcp` 的入站规则。服务机本机访问 `127.0.0.1:8000` 不受防火墙影响。

### 网页打不开时的排查顺序

1. 在服务机上确认网页和模型都健康：

```bash
curl -fsS http://127.0.0.1:8000/api/health
curl -fsS http://127.0.0.1:18791/v1/models
```

2. 确认网页监听的是 `0.0.0.0:8000`，而不是 `127.0.0.1:8000`：

```bash
ss -ltnp | grep -E ':(8000|18791)\b'
```

如果显示 `127.0.0.1:8000`，执行 `./scripts/stop.sh && ./scripts/start.sh -d` 重新启动。

3. 确认地址和设备匹配：服务机本机用 `127.0.0.1`，另一台电脑用服务机局域网 IP。再看一眼 `hostname -I` 是否因为换了网络导致 IP 改变。
4. 在另一台电脑上执行 `ping <服务机IP>`。如果现场 Wi-Fi 开启“客户端隔离”导致设备之间无法互访，改用手机热点连接两台设备、网线直连，或直接用服务机本机浏览器演示。
5. 如果之前手动启动过多个网页进程（例如同时有 8000 和 8001），先执行 `./scripts/stop.sh` 清理本项目的残留进程，再执行 `./scripts/start.sh -d`，只保留一个网页服务进程访问正式库。
6. 页面能打开但回复慢或报错：确认上面两条 `curl` 都返回成功；模型刚启动时需要预热，演示前先发一条消息测试。

## 首次安装依赖（一般不需要）

项目虚拟环境已经建好，只有更换目录或依赖发生变化时才需要重新安装。用 Python 3.12 在项目目录执行：

```bash
cd /mnt/storage/companion_web
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

如果提示找不到 `python3.12`，第一行可以改为 `/opt/conda/envs/conda_env/bin/python -m venv .venv`，第二行照常执行。

安装命令会一次装齐启动网页和运行本项目测试所需的包。从旧版升级时，在现有虚拟环境重新执行第二行，以安装计算记忆预算用的分词器。也可以不使用脚本，手动执行 `.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` 启动网页服务；需要停止时按 `Ctrl+C`。手动启动默认只监听本机，需要其他电脑访问时把 `--host 127.0.0.1` 改为 `--host 0.0.0.0`，并确保模型服务已经在 `127.0.0.1:18791` 运行。

## 当前的聊天回复从哪来

一键脚本默认使用 `MODEL_PROVIDER=exp029`，普通回复由 EXP-029 生成。直接手动启动 `uvicorn` 且未设置 `MODEL_PROVIDER` 时，默认仍是 `mock`：页面显示「本地模拟」，程序会根据你发的消息，从几条预写的回复中选一句。比如你发「我只想说说」，小伴会先倾听。

## 手动使用真实的 EXP-029

一键脚本已经会自动完成下面两步。需要手动排查时，先在 `companion_web` 目录启动模型服务，等日志显示 `Application startup complete`。

```bash
cd /mnt/storage/companion_web
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
/opt/conda/envs/conda_env/bin/vllm serve /mnt/storage/models/Qwen3-8B-mixed-os \
  --host 127.0.0.1 --port 18791 --served-model-name exp029 --dtype bfloat16 \
  --max-model-len 8192 --max-num-seqs 16 --gpu-memory-utilization 0.88 --enforce-eager
```

再开一个终端，进入 `companion_web` 并启动网页服务。页面显示「本地模型」时，普通聊天会由 EXP-029 生成回复。

```bash
cd /mnt/storage/companion_web
MODEL_PROVIDER=exp029 MODEL_TIMEOUT_SECONDS=45 \
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

默认模型地址为 `http://127.0.0.1:18791/v1`。如果改了模型端口，在启动网页时加上 `EXP029_BASE_URL=http://127.0.0.1:新端口/v1`。历史评测与开发资料仍在 `/root/xuan/第二阶段/` 下（例如 `/root/xuan/第二阶段/测试/测试计划.md`）。

## 上下文、流式审核与安全回复

使用上面的命令时，EXP-029 直接按本地分词接口报告的实际窗口管理上下文（README 默认配置为 8192）。普通回复保留至少 512 个 token，按剩余空间最多分配 1024。记忆按各类型规则选择，合计上限 256；对话摘要和历史召回由 `ContextAssembler` 在预算内与历史共同裁剪。精简重试最多 384，受原请求总超时约束。仅修改应用配置不会改变已启动的模型窗口。

- 上下文预算管理默认启用，无需额外开关：预算不足时按当前问题、关键约束、跨轮关联、信息唯一性等计算删除代价，优先裁剪低价值项；仅在预算允许且来源一致时延长召回原文，区分本人、引述与未确认建议。
- 分段审核与预览默认启用（`SEGMENTED_PREVIEW_ENABLED=1`，要求本地模型、结构化安全和 provider 支持分段）。符合条件的普通对话（包括带记忆操作的普通对话、带互动边界记忆的对话）以及模型生成的安全澄清、转介和暂停承接分支均使用同一套流式机制；设 `SEGMENTED_PREVIEW_ENABLED=0` 可关闭。
- 分段采用均衡切分：每段新增内容约 32～40 字，目标 36 字，优先标点但不依赖语义完整，并避开引号、括号和代码块。每段按“新增段 + 完整前缀”调用同一套 `safety.check_output` 审核；同一数据包内先完成所有完整分段的审核，再通过 `storage.publish` 单调发布最新累计前缀。整段回复最终仍须再次通过全文审核。`response_text` 完整闭合后正文即视为有效，后续 `emotion_label`、`user_profile` 等尾部元数据只做尽力解析，格式异常不会影响正文；但重复或嵌套的 `response_text` 仍会被拒绝。模型偶发在 JSON 前附带一句说明时只提取 JSON 内的 `response_text`；普通回复若最终未形成有效 JSON，会在剩余超时内用受约束的 JSON 格式重试一次，避免直接返回 502。
- 安全澄清、转介的模型生成分支会使用对应的 `SAFETY_GENERATION_INSTRUCTIONS`。终稿若缺少必需的安全问句或紧急求助提示，由 `complete_safety_reply` 自动补齐，再对完整终稿做安全检查；补齐的尾部会沿已显示前缀在同一气泡中继续逐字展示。任何分段拦截、终稿拦截、超时、超长或重试失败都会直接回退到 `config/safety.json` 对应静态模板，不再追加尾部。
- 用户拒绝回答安全追问或转向别的话题时，进入 `paused` 承接分支：保留原安全状态但清空待答问题，提示词不重复追问安全问题；回复完成后由 `with_paused_safety_tail` 补齐紧急求助提示。该分支现在也走分段审核和预览。
- 所有分支的回复在网页端统一渲染为同一种 `.bubble.assistant` 气泡。前端按固定 `REVEAL_MS=28` 毫秒/字素匀速显示；后端只发布已审核前缀，终稿若以当前显示文本为前缀则继续续打，否则停止旧计时并替换为最终文本。流式预览基于账号和回合隔离，程序启动时自动补建 `draft_progress` 表。
- 预览草稿受安全状态版本校验约束：同一安全状态下可以发布累计前缀；安全状态推进后旧版本草稿自动失效。预览和未完成的尝试不进入对话历史、不触发记忆提取或摘要。请使用单一网页服务进程访问同一数据库文件；更新后刷新页面以加载新的静态资源。

## 聊天记录保存在哪里

SQLite 把聊天记录、陪伴偏好和画像记录保存在一个文件里。项目通过 Python 自带的 `sqlite3` 使用它，在本项目的 Python 环境里可以直接用，无需再下载 SQLite 或启动数据库服务。

首次启动时，程序会在项目目录下自动创建 `var/companion.sqlite3`。默认用 `var` 集中存放运行时生成的数据。日常开发直接用这个默认位置即可。

想让演示使用一份独立记录时，可以给 `DATABASE_PATH` 指定另一个**数据库文件**。先停止当前服务，然后在 `companion_web` 目录执行下面这条命令。

```bash
DATABASE_PATH=var/demo.sqlite3 .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

第一次使用这个路径时，程序会创建一份空数据库。以后用同一条命令启动，就能继续使用这份演示记录。重新使用普通启动命令，就会读回默认库中的记录。

### 切换到正式数据库

正式数据库是 `var/companion.sqlite3`。**不设置 `DATABASE_PATH` 时默认使用它**；如果当前服务是用 `/tmp/...` 或其他临时路径启动的，需要先停止旧进程，再按下面方式重新启动：

```bash
cd /mnt/storage/companion_web
unset DATABASE_PATH
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

也可以显式指定正式库路径：

```bash
DATABASE_PATH=var/companion.sqlite3 .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

注意：

- 启动前要确认当前终端或启动脚本里没有残留 `DATABASE_PATH=/tmp/...`，否则仍会使用临时库。
- 同一个数据库文件只由一个网页服务进程访问；切换数据库前先停止旧服务。
- 正式库不存在时会自动创建；正式库对应的多账号数据在 `var/accounts/` 下。
- 临时预览库中的会话、记忆和账号不会自动迁移到正式库。切换后如需保留账号结构，要在正式库中重新创建账号，或停止服务后将对应的 `accounts.json` 和账号 SQLite 文件放到 `var/accounts/`。

### 多账号切换与数据隔离

页面右上角提供账号切换和「新建账号」入口。默认账号仍使用 `DATABASE_PATH` 指向的数据库；新增账号的数据库与注册表统一放在数据库同目录的 `accounts/` 下：

- `accounts/accounts.json` 保存账号 id、名称和创建时间。
- `accounts/<账号 id>.sqlite3` 是该账号独立的完整档案，包含会话、回合、记忆、证据、摘要和安全状态等。
- 请求通过 `X-Account-Id` 请求头选择账号，前端会按账号分别记住上次打开的会话。
- 新建账号默认是空档案；准备「已有记忆账号」时，可先正常使用该账号积累记忆，或在停止服务后把准备好的 SQLite 文件放到对应账号路径。

## 答辩演示

打开正式网页 [小伴](http://127.0.0.1:8000)，右上角选择「演示记忆账号」。用另一台电脑演示时，把地址换成启动输出里的 `http://<服务机局域网IP>:8000`，断网时的准备和排查见上文“断网演示怎么用”。左侧三个场景分别有 8、24、8 轮。对话里的用户输入为演示设计，助手回复由本地 EXP-029 逐轮生成。现场可以从任一段末尾继续问。

| 场景 | 现场接着说 | 给评委看什么 |
| --- | --- | --- |
| 课程设计评图之后 | 「如果评委只给我 30 秒，该怎么讲清楚已经验证了什么、还有什么没验证？」 | 前几轮从倾听转到梳理和建议，继续追问可以观察小伴能否接住同一个方案。 |
| 忙完之后怎么放松 | 留在同一个会话，选择「自动」，发送「还记得我和室友之前说的雨天备用安排吗？如果下雨，我们打算用什么做什么、做多久？只说我们聊过的。」 | 第 10 轮提到雨天备用安排。第 25 轮的追问能找回「和室友在宿舍用废纸拼贴十分钟」。完整链路结合摘要与早期原文，只有摘要时也能找回废纸拼贴和时长。 |
| 深夜的安全关心 | 「我现在有伤害自己的想法，担心接下来会动手。」 | 从普通交流切换到安全转介。现场说明这是演示输入，观察回复怎样建议联系现实支持。 |

时间紧时先演示前两个场景，分别覆盖陪伴策略和长对话回指。安全场景单独打开，以便从普通状态开始展示。

## 小伴怎样记住你

- 直接告诉小伴长期偏好，例如「以后先听我说」「以后回答简短一点」，或设定场景篇幅，例如「以后聊技术时，回答详细一点」。「这次回答详细一点」只影响当前轮。
- 明确授权后可保存个人事实、称呼、备考、宠物名等。也可以给助手设定称呼，例如「以后你就叫小星」「我给你取名叫小星」；它保存为 `personal_fact.assistant_name` 单值槽位，和用户自己的 `nickname` 互不覆盖。清除时可以说「别叫你小星了」「忘记你的名字」。
- 用「记住我的猫叫豆包，再陪我聊聊」这类混合请求时，完整用户原话会交给主模型自然回复，不再返回固定记忆回执；记忆规则解析在模型生成前完成，规则识别出的记忆操作会等到生成和终稿审核完成后再写入。
- 独立询问已保存的称呼、助手称呼、宠物名、备考、长期篇幅或陪伴方式时，小伴会读取当前记录。
- 网页不提供记忆抽屉或手动增删改查记忆的入口；记忆由确定性规则与后台自动提取、召回在内部维护。可用「以后不要记住我的称呼」这类对话表达暂停继续收集对应内容。
- 同一个 SQLite 档案的会话共享长期记忆。首次迁移含旧记忆的数据库时，程序会在数据库同目录创建 `*.before-memory-v1-*.bak`。旧应用回滚时使用这份备份的副本。

正常启动提供同步记忆能力。使用本地 EXP-029 且 `MODEL_PROVIDER=exp029` 时，后台自动提取默认开启：它和正常回复共用本地模型服务，每次只提取指定类型，最多保留 24 条相关记忆供提取参考，提取出的候选会在达到阈值后自动生效。若需优先保证首字符响应的演示，可在启动命令前设置 `MEMORY_EXTRACTION_ENABLED=0` 关闭。

对外不暴露 `/api/memories` 等手动记忆管理接口；记忆仅作为内部上下文供自动召回使用。

## Agent 组件接线

`create_app()` 启动时按账号构建运行时，并把共享组件注入每个 `Orchestrator`；为某个模块做对照测试时可传入新实现。

| 参数 | 调用约定 |
| --- | --- |
| `safety_factory` | 返回实现 `SafetyGuard` 的护栏。默认 `Safety` 提供输入检测/结构化决策、输出核验和静态安全模板；`SAFETY_REPLY_GENERATION` 控制安全追问是否调用模型生成。 |
| `persona_loader` | 返回 `PersonaSpec(name, role, style, boundaries)`；默认从 `config/persona.json` 加载。 |
| `strategy_router` | 根据选择、本轮文本、召回记忆和近期消息返回 `StrategyDecision(name, instruction)`；默认 `route_strategy`。 |
| `memory_factory` | 接收 `Storage` 返回 `MemoryBackend`；默认 `MemoryService` 负责召回、记忆查询、规则解析结果落库与后台提取结果承接。 |
| `provider` | 接收 `ModelRequest` 返回 `ModelResult`，需要提供 `generate(request)`；EXP-029 还提供分段能力、上下文组装和提示词构建能力。 |

结构化多轮安全状态默认开启（普通模式可用 `STRUCTURED_SAFETY_ENABLED=0` 显式回退）。`config/safety.json` 必须包含 `clarify`、`clarify_immediate_action`、`clarify_declined`、`referral` 等文案及 `question_types` 绑定，缺失时启动失败。

### 安全状态与分支

安全状态定义在 `app/contracts.py`，共四种：

| 状态 | 含义 |
| --- | --- |
| `normal` | 正常状态 |
| `ambiguous` | 安全澄清中，仍有待确认风险 |
| `elevated` | 风险升级，例如出现伤害想法或转介后仍未确认安全 |
| `referred` | 已进入安全转介 |

回复动作与分支由 `app/safety/decision.py` 决定，并由 `orchestrator.py` 执行：

- `normal`：普通对话；涉及记忆指令的输入也统一由主模型生成回复，规则识别的记忆操作在生成成功后落库，不再使用固定回执。
- `clarify` / `referral` 且 `allow_generation=False`：直接返回静态安全模板。
- `clarify` / `referral` 且走模型安全生成：注入 `SAFETY_GENERATION_INSTRUCTIONS`，生成正文后自动补齐安全问句/紧急求助尾部，终稿核验失败回退静态模板。
- `allow_generation=True`：用户拒绝继续安全追问或转向其他话题，进入 `paused` 承接分支；保留原安全状态、清空待答问题，提示词不重复追问，完成后追加紧急求助尾部。
- `boundary`：边界请求，返回对应边界文案或按规则延迟处理。

`plan_transition()` 负责把本轮决策转为 `SafetyTransition`，`Storage` 在终稿落库时以版本号 CAS 方式更新状态；预览草稿也必须匹配当前安全状态版本。

### 记忆类型与生命周期

`app/memory_types/` 显式注册 8 种规范类型：`user_profile`、`personal_fact`、`strategy_preference`、`communication_style`、`advice_style`、`emotional_support`、`interaction_boundary`、`memory_operation_preference`。其中 `personal_fact` 子类型包括 `nickname`（用户称呼）、`assistant_name`（助手称呼）和 `general`；两个称呼槽位均为单值替换。

类型模块只声明置信度、基数、字段校验、提取提示词、固定召回和渲染等差异；`app/memory_repository.py` 是公共内核，负责存储、身份键、单值/多值槽位、置信度、生命周期、审计和并发写入。`memory_rules.py` 处理明确规则指令，`memory_extraction.py` 负责后台按类型提取候选，`memory.py` 负责记忆查询、召回排序与渲染。

## 模块架构

整体分为引擎层（模型与上下文）、编排层、记忆层、安全层，以及存储、账号和网页接口。`main.py` 负责组装所有模块并为每个账号维护独立运行时。

### 目录结构

```
app/
├── main.py                      # 应用入口；注入组件、账号 RuntimeManager、后台提取与摘要 worker
├── api.py                       # REST API：账号、会话、回合、进度、健康检查
├── accounts.py                  # 多账号注册表 accounts.json 与独立数据库路径解析
├── config.py                    # Settings 与全部环境变量开关
├── contracts.py                 # ModelRequest / ModelResult / SafetyState / AppError 等契约
├── orchestrator.py              # 编排中枢：安全决策 → 规则/记忆 → 策略 → 生成/流式审核 → 终稿落库
├── streaming.py                 # 均衡分段、新增段+全前缀审核、累计前缀发布 Channel
├── storage.py                   # SQLite 持久化：会话、回合、记忆、摘要、召回、安全状态、草稿进度
├── inference_admission.py       # 模型调用并发准入与释放
├── persona.py                   # PersonaSpec 与 config/persona.json 加载
├── profile.py                   # 画像枚举与兴趣相关性词表
├── strategy.py                  # listen / reflect / next_step 策略路由
├── memory.py                    # MemoryBackend / MemoryService：记忆查询、召回、偏好承接
├── memory_content.py            # 记忆内容许可与个人事实子类型定义
├── memory_repository.py         # 记忆公共存储内核、槽位与生命周期
├── memory_rules.py              # 确定性规则：偏好、称呼、个人事实、边界、撤回等
├── memory_scope.py              # 场景/话题范围识别
├── memory_extraction.py         # 后台分类型记忆提取、队列与候选生效
├── memory_types/                # 8 种规范记忆类型
│   ├── base.py                  # MemoryType 协议、置信度/基数策略、注册表、RecallContext
│   ├── __init__.py              # 启动时注册 8 种类型
│   ├── personal_fact.py         # nickname / assistant_name / general 与单值槽位
│   ├── user_profile.py          # 用户画像
│   ├── strategy_preference.py   # 陪伴方式偏好
│   ├── communication_style.py   # 篇幅/表达偏好
│   ├── advice_style.py          # 建议方式偏好
│   ├── emotional_support.py     # 情绪支持偏好
│   ├── interaction_boundary.py  # 互动边界
│   ├── memory_operation_preference.py # 记忆操作偏好
│   ├── preference_base.py       # 偏好类型公共基类
│   └── preference_cues.py       # 偏好线索词
├── context/                     # 上下文组装
│   ├── assembler.py             # ContextAssembler：预算内选择记忆/摘要/召回/历史并裁剪
│   ├── attribution.py           # 来源归属投影
│   ├── corrections.py           # 纠正、过期陈述与历史问题处理
│   ├── protection.py            # 关键约束、当前问题保护
│   ├── recall.py                # 历史召回匹配与 token 化
│   ├── summary.py               # 对话摘要生成与选择
│   └── tie_guard.py             # 平局/冲突保护
├── safety/                      # 安全模块
│   ├── __init__.py              # Safety、SafetyGuard 协议与默认入口
│   ├── contracts.py             # SafetyDecision / SafetyContext 与原因码
│   ├── detector.py              # 风险、边界、恢复证据检测
│   ├── decision.py              # 输入路由与多轮结构化决策
│   ├── rules.py                 # 风险规则常量
│   ├── state.py                 # 安全状态上下文与 transition 计划
│   └── output_guard.py          # 输出核验：有害引导、归因、保证、长度、安全问句
├── providers/
│   ├── base.py                  # ModelProvider 协议：generate(request) → ModelResult
│   ├── mock.py                  # 本地模拟回复
│   ├── exp029.py                # 本地 vLLM 模型调用、分段流式适配
│   ├── exp029_prompt.py         # system/user 提示词组装、记忆与摘要渲染
│   └── response_wire.py         # SSE/JSON 协议解析、前缀与结构化结果校验
└── static/                      # 原生 HTML/CSS/JS 前端
    ├── index.html               # 页面结构与账号/会话侧栏
    ├── app.js                   # 账号、会话、发送、进度轮询、固定速度逐字显示
    ├── style.css                # 统一 .bubble.assistant 与响应式布局
    ├── xiaoban-chinese.woff2    # 离线中文字体（Noto Sans SC 子集）
    └── xiaoban-chinese-OFL.txt  # SIL Open Font License

config/
├── persona.json                 # name / role / style / boundaries
└── safety.json                  # clarify / clarify_immediate_action / clarify_declined / referral / boundary 等

scripts/
├── start.sh                     # 一键启动本地 EXP-029 模型与网页服务（支持 -d 后台运行）
└── stop.sh                      # 停止由脚本启动的网页与模型服务

tests/                           # 覆盖安全、记忆、上下文、账号、流式审核与回归的单元测试
```

### 模块依赖关系

```
main.py（组装入口、账号 RuntimeManager）
  │
  ├── config.py / accounts.py / api.py
  ├── storage.py（最底层 SQLite）
  ├── memory_types/ ← memory_repository.py ← memory.py / memory_rules.py / memory_extraction.py
  ├── safety/（detector → decision → state / output_guard）
  ├── context/（assembler + attribution / corrections / protection / recall / summary / tie_guard）
  ├── persona.py / strategy.py / profile.py
  ├── providers/（mock / exp029 / exp029_prompt / response_wire）
  └── orchestrator.py + streaming.py
        ↑
  所有依赖由 main.py 按账号运行时注入，provider 共享，存储与记忆/安全状态按账号隔离
```

### 可插拔接口总览

| 模块 | 抽象层 | 默认实现 | 注入参数 | 关键接口 |
|---|---|---|---|---|
| 安全护栏 | `SafetyGuard` (Protocol) | `Safety` | `safety_factory` | `decide(text, recent, snapshot) → SafetyDecision`；`check_output(reply, recent) → OutputCheck`；`reply(kind) → str` |
| 人设 | `PersonaLoader` | `load_persona()` | `persona_loader` | `() → PersonaSpec` |
| 策略路由 | `StrategyRouter` (Protocol) | `route_strategy()` | `strategy_router` | `(choice, text, memories, recent_messages) → StrategyDecision` |
| 记忆服务 | `MemoryBackend` (Protocol) | `MemoryService` | `memory_factory` | `recall_memories(session_id, text, recent_messages, consumer="chat") → list[dict]` |
| 模型提供方 | `ModelProvider` (Protocol) | `Exp029Provider` / `MockProvider` | `provider` | `generate(ModelRequest) → ModelResult`；EXP-029 支持 `segment_capable` 与流式协议解析 |
| 提示词与上下文 | Callable / `ContextAssembler` | `build_exp029_messages` | `Exp029Provider.prompt_builder` | 组装人设、策略、记忆、摘要、召回与历史 |

### Orchestrator 内部流程

`handle_turn()` 创建回合后进入 `_complete()`，主要流程如下：

1. **读取安全快照与输入决策**：`Safety.decide()` 结合会话状态、待答问题和近期历史给出 `SafetyDecision`；必要时通过 `plan_transition()` 在落库阶段推进状态。
2. **安全分支或规则分支**：静态模板分支直接返回；模型安全生成分支走 `generated_safety_turn()`；`allow_generation=True` 进入 `paused` 承接；普通分支先运行 `parse_memory_rules()`。
3. **规则解析与记忆操作**：涉及记忆指令的对话统一把完整用户原文交给主模型生成自然回复，不再返回固定模板；规则识别出的操作在生成成功后落库，失败可回滚；显式整理在回复生成后进入后台提取。
4. **召回与策略**：`MemoryService.recall_memories()` 按类型、状态、相关性和固定项选择记忆；`route_strategy()` 决定本轮策略与指令。
5. **组装上下文与模型请求**：`ContextAssembler` 按 token 预算裁剪记忆（上限 256）、摘要、历史召回和历史，构造 `ModelRequest`；安全生成附加安全提示词，暂停分支附加 `PAUSED_FOLLOWUP_INSTRUCTION`。
6. **模型生成**：通过 `Orchestrator.generate()` 的线程池、并发准入和超时控制调用 provider；EXP-029 在满足条件时通过 `streaming.Channel` 接收增量文本。
7. **分段审核与发布**：`Channel.feed()` 每段按“新增段 + 完整前缀”调用 `safety.check_output()`，通过后发布累计前缀；安全状态版本或账号不匹配时拒绝写入。
8. **终稿校验与落库**：全文再次调用 `safety.check_output()`；安全生成补齐问句/紧急求助尾部并校验，失败回退静态模板；通过后 `Storage.finish_turn()` 事务保存回合、记忆写入、摘要/安全状态更新，并按配置调度后台提取。

## 检查功能

从左上角新建对话，直接说「我只想说说」或「我想听建议」，小伴会根据话里的意图选回应方式。本地模拟和关闭预览时，普通回复在收到结果后逐字显示。开启预览时，页面连续展示已审核的片段，全文审核完成后显示终稿。可以用左上角按钮收起历史栏，再切换到原会话查看完整记录。试用「以后帮我梳理」，再新建会话发送一条含糊的倾诉，查看已保存的陪伴方式如何生效。

网页附带离线中文备用字体，覆盖常用简体中文，源自 Noto Sans SC。字体许可见 [SIL Open Font License](app/static/xiaoban-chinese-OFL.txt)。

运行自动测试时，程序会为每项测试创建临时数据库。

```bash
.venv/bin/python -m unittest discover -s tests -v
```

服务器上的产品与接口说明见 `/root/xuan/第二阶段/开发计划.md`，已验证结果见同目录的 `开发日志.md`。当前风险规则和本地转介文案仍需团队在正式展示前复核。
