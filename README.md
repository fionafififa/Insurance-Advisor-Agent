# 安心保智能保险顾问

- `agent-service/` 是 FastAPI 后端，包含会话管理、Agent 工作流和条款检索。
- `frontend/` 是 React 前端。
- `deploy/` 包含本地依赖服务和 PostgreSQL 初始化脚本。

运行前端的说明见 [frontend/README.md](frontend/README.md)。后端的环境变量定义在 [app/core/config.py](agent-service/app/core/config.py)，实际值放在本地的 `agent-service/.env`。

启动 Docker Compose 前，把 `deploy/milvus/user.example.yaml` 复制为 `deploy/milvus/user.yaml`，并在使用条款重排功能时填入自己的 DashScope API key。在本地的 `deploy/.env` 设置 `POSTGRES_PASSWORD`，并把相同的密码配置为后端的 `DB_PASSWORD`。

## 条款版本发布与回滚

### 背景

保险问答的依据来自两处。Milvus 用较短的**子块**做混合召回，PostgreSQL 用 `parent_id` 提供包含适用条件、例外和上下文的**父块**。原来的更新脚本先删除旧子块、写入新子块，再用另一个事务替换父块。更新期间如果子块先可见，查询可能找不到它指向的新父块。中断后也可能失去原本可查的条款。

改进目标是让同一产品可以同时保留多个完整版本。当前版继续服务问答，候选版独立构建并验收。发布时只有通过校验的数据才进入默认读路径，回滚时切回已发布过且复核通过的版本。

### 方案设计

```mermaid
---
config:
  htmlLabels: false
  flowchart:
    wrappingWidth: 260
---
flowchart TD
    A["准备材料<br/>原 PDF 与已审阅的 Markdown"]
    B["MinIO 归档材料<br/>记录 SHA-256"]
    C["构建同一版本的父子块<br/>PostgreSQL 父块 · Milvus 子块"]
    D["验收候选<br/>回读归档 · 核对块清单 · 试查条款"]
    E["PostgreSQL 事务发布<br/>切换生效指针并写审计"]
    F["问答按产品与版本取证<br/>召回子块并回查父块"]
    A --> B --> C --> D --> E --> F
```

1. **准备和发布分开。** `build` 按 `product_id`、`version_id` 归档 PDF 与 Markdown。父子块采用可重算的 ID，同一候选重试时复用已有归档和块 ID。`verify` 独立回读归档核对哈希和父子块清单，用带原文页码和章节的题集检查实际召回，通过后才标记 `ready`。 [候选构建](agent-service/app/rag/versioned_build.py) · [验收逻辑](agent-service/app/rag/versioned_verify.py)
2. **把可见性切换收进一个数据库事务。** PostgreSQL 存每个产品的生效指针和递增发布序号。发布和回滚先复核目标数据，再在同一事务内核对预期序号、更新指针及写审计。两个操作者基于同一序号提交时只有一个成功。经历 `V1 → V2 → V1` 后，指针虽然再次指向 V1，早先读到的序号仍会被拒绝。 [发布事务](agent-service/app/rag/clause_release.py)
3. **同一轮只用一份版本快照。** 一轮问答读取一次生效映射，Milvus 召回与 PostgreSQL 回查都按产品和版本约束。下一轮会重新读取指针，旧回答仍保留当时的引用。新版检索异常会给出暂时无法核对的提示。未迁移产品和明确撤回首次切换的产品使用旧索引。 [问答读路径](agent-service/app/rag/effective.py)
4. **按产品逐步推广。** 用目录和 PDF 哈希盘点可发布范围。即使两个产品共用 PDF，它们也各自拥有版本和指针。批次里资料不足或验收失败的产品保留原读路径，其他产品可以继续验证和发布。 [目录盘点](agent-service/scripts/plan_clause_rollout.py)

### 验收结果

以下为本地隔离环境的演练数据，覆盖当前目录的 12 个在售产品。 [验收摘要](agent-service/evaluation/clause-version-validation.json)

| 场景 | 实测结果 |
| --- | --- |
| 构建中断与恢复 | 模拟在写完首批 32 个子块后中断，验收发现缺少 190 个子块，旧索引仍可查询。复用同一版本重试，补齐到 222 个子块，原有块 ID 保留。 |
| 版本切换和回滚 | 通过真实聊天入口演练 `V1 → 合成 V2 → V1`，同一犹豫期问题的引用依次为 `15 → 20 → 15 日`。同一轮跨发布点仍使用原版本，重启后读取已提交的版本。 |
| 存量推广 | 生效覆盖从 1/12 提升到 12/12。11 个新增候选的 24 道验收题、12 个产品的生效读路径和 6 道聊天接口抽测全部通过。 |

### 简历写法与面试展开

**简历条目示例**

> 实现保险条款 RAG 的版本发布与回滚。使用 MinIO 归档源 PDF 和 Markdown，以稳定 ID 绑定 PostgreSQL 父块与 Milvus 子块，验收通过后通过 PostgreSQL 事务切换生效指针并记录审计。验证了构建中断可重试、并发发布互斥和同轮问答版本一致，在本地隔离环境完成 12 款产品的版本化演练。

**面试可以从一次失败讲起。** 我先把新版向量写入停在第 32 个子块，确认旧版咨询仍可用。然后用同一版本 ID 重试，逐个检查父子块 ID 和关联关系。最后用同一道问题演示 `15 → 20 → 15 日`。这能解释为什么要拆开构建和发布、为什么用 PostgreSQL 指针控制线上可见性，以及发布序号如何防止过期的操作覆盖后来发布的版本。

### 存储初始化

全新 PostgreSQL 数据库先通过 Docker Compose 执行现有初始化 SQL。已有数据库卷直接运行增量迁移。先停止使用旧代码的条款入库任务，再到 `agent-service` 目录运行以下命令。

```powershell
uv sync --locked
uv run --locked alembic upgrade head
uv run --locked python -m scripts.init_clause_collection --database default
```

Alembic 使用后端的 `DB_*` 环境配置，也可用 `ALEMBIC_DATABASE_URL` 指定迁移连接。Milvus 初始化命令需要显式指定目标数据库，`default` 是当前部署使用的 Milvus 数据库。该命令创建或检查 `insurance_clause_versions` 集合。

兼容环境可用 `uv run --locked python -m scripts.ingest_rag` 重建旧索引。把有权使用的条款 PDF 放在 `agent-service/data/raw/kb/`，该目录用于本地材料。旧入口只写旧 Milvus 集合，只替换 `version_id` 为空的 PostgreSQL 父块。新集合初始化后即可构建候选。

### 构建和验证候选条款

先选择已经迁移的 PostgreSQL 数据库、版本化 Milvus 数据库和已创建的 MinIO bucket。归档连接使用 `CLAUSE_MINIO_ENDPOINT_URL`、`CLAUSE_MINIO_ACCESS_KEY` 和 `CLAUSE_MINIO_SECRET_KEY`。可以通过本地环境变量或后端 `.env` 提供这些配置。构建前准备对应的 PDF 和审阅过的 UTF-8 Markdown。

以下命令在 `agent-service` 目录执行。`$version` 是此次候选的 UUID，重试同一候选时复用该值和原输入文件。

```powershell
uv run --locked python -m scripts.build_clause_version --product-id 6 --version-id $version --pdf $pdf --markdown $markdown --milvus-database $milvusDatabase --minio-bucket $bucket
uv run --locked python -m scripts.verify_clause_version --product-id 6 --version-id $version --milvus-database $milvusDatabase --minio-bucket $bucket --cases $cases --output $report
```

`build` 保存 PDF、Markdown 和校验值，再写父子块。`verify` 独立回读归档，对比完整块清单和父子关系，并用验收题实测混合检索。验收题包含原 PDF 页码、章节和预期原文。成功时版本变为 `ready`，失败报告记录阻断位置。两条命令都只操作候选版本。

### 发布、回滚和撤回首次切换

在启用版本化检索的服务环境中，将 `CLAUSE_VERSION_MILVUS_DATABASE` 设为保存候选子块的 Milvus 数据库。服务和管理命令使用同一个 PostgreSQL 目标。未配置此变量的旧环境继续使用旧索引。已启用时，无生效版本的产品也走旧索引。

先用 `status` 查看当前发布序号和候选状态。每次写操作都要提交查到的 `--expected-revision` 和变更原因。第一次发布前的序号为 `0`。在 `agent-service` 目录执行以下命令，写命令只执行当前需要的一条。

```powershell
uv run --locked python -m scripts.manage_clause_versions status --product-id 6
uv run --locked python -m scripts.manage_clause_versions publish --product-id 6 --version-id $version --expected-revision $revision --reason "候选条款验收通过" --milvus-database $milvusDatabase --minio-bucket $bucket
uv run --locked python -m scripts.manage_clause_versions rollback --product-id 6 --version-id $previousVersion --expected-revision $revision --reason "恢复上一版条款" --milvus-database $milvusDatabase --minio-bucket $bucket
uv run --locked python -m scripts.manage_clause_versions restore-legacy --product-id 6 --expected-revision $revision --reason "撤回首次切换"
uv run --locked python -m scripts.manage_clause_versions history --product-id 6
```

发布目标须为 `ready`，回滚目标还须有该产品曾生效的记录。操作前复核归档及父子块，指针和审计同事务提交。本机运行账号写入审计。已发布版本按轮次固定，后续轮次读新的指针。版本化检索发生故障时，问答会提示暂时无法核对条款。

### 按批推广到产品目录

在 `agent-service` 目录用只读命令盘点在售产品、源 PDF、候选和生效指针。报告按 PDF 哈希识别共用来源，并列出需要补材料、构建或发布的产品。

```powershell
uv run --locked python -m scripts.plan_clause_rollout --pdf-dir data/raw/kb --output evaluation/catalog-rollout.json
```

批次脚本使用显式指定的 PostgreSQL、Milvus 和 MinIO 目标，先配置好连接再运行。示例中的 `$postgresDatabase`、`$milvusDatabase` 和 `$bucket` 分别是三个目标名称。选定产品后可以先构建和验证，核对报告后用发布命令按产品提交。连续演练可传 `--publish` 和原因，脚本会逐产品验证候选并提交发布。验收题中的 PDF 哈希须与本地材料对应，换用其他条款时需要按实际原文更新验收题。

```powershell
$env:DB_NAME = $postgresDatabase
$env:CLAUSE_VERSION_MILVUS_DATABASE = $milvusDatabase
uv run --locked python evaluation/clause-version-stage4/prepare_catalog_materials.py
uv run --locked python evaluation/clause-version-stage4/run_catalog_batch.py --products 4 5 --postgres-database $postgresDatabase --milvus-database $milvusDatabase --minio-bucket $bucket --output evaluation/clause-version-stage4/batch-results.json
```

批次报告记录每个产品的验收结果和阻塞步骤。关闭旧读兼容和清理旧数据由运维分别决定，可先用发布记录和新旧读路径的实测结果核对覆盖范围。

## 相对初始源码的完善

以下以本仓库首次导入的源码提交 `6313d12` 为对照，方便学习和参考。

| 部分 | 初始源码 | 当前实现 |
| --- | --- | --- |
| 用户登录 | 前端使用固定的模拟登录信息 | 新增登录接口，使用 PostgreSQL 用户表和 Argon2 密码哈希验证用户名或邮箱及密码，成功后签发限时 JWT |
| 用户身份 | 会话和聊天接口从请求头 `x-user-id` 接收用户 ID | 前端发送 `Authorization: Bearer <access_token>`，后端校验令牌及账号状态后取得用户 ID |
| 会话授权 | 业务代码检查会话归属，聊天接口在 SSE 生成过程中检查 | 会话的发送消息、历史查询、改名和删除统一检查归属。不存在和不属于当前用户的会话返回相同的 `404`，聊天接口在 SSE 响应开始前完成校验 |
| 前端会话 | 使用模拟账号 | 登录表单连接后端，令牌保存在当前标签页的 `sessionStorage` 中，过期或无效时清除登录状态 |
| 本地账号 | 初始化脚本中的演示账号密码为占位值 | 增加命令行脚本创建账号或为已有账号设置密码 |
| 数据库配置 | 数据库连接地址未使用配置的 `DB_NAME` | 业务数据库连接和检查点数据库连接均使用 `DB_NAME` |
| 验证 | 没有此项会话授权的自动化回归测试 | 增加登录、双账号会话隔离、失效凭证、SSE 和会话操作的集成测试 |
| 条款更新 | 逐产品覆盖向量子块和正文父块 | 版本化构建与验收、事务发布指针、历史回滚和目录批次推广 |

当前账号通过本地命令行脚本管理。令牌默认有效期为 30 分钟，浏览器遇到 `401` 时需要重新登录。

## 条款问答的产品定位与证据校验

- **发现问题。** 固定正确产品 ID 时，`K=5` 的完整证据覆盖率为 95.7%。实际对话中，23 道可答题有 14 道至少一次传错 ID，另有 2 道漏查。RAG-007 问星相守 2 号个人版，却用另一款产品的条款回答了等待期。
- **修复流程。** 新增条款问答分支。后端用正式名称和别名查产品目录，唯一匹配时直接用目录 ID 检索，有歧义时请用户确认版本。回答前校验父块归属、原文引文和适用范围。推荐涉及具体条款时复用同一取证流程。
- **复测结果。** 23 道可答题全部执行检索且全程使用正确 ID，20 道完整引用参考证据。4 道证据不足题均暂缓给出结论。复跑使用 [题集](agent-service/evaluation/gold_cases.json)、[独立检索脚本](agent-service/evaluation/run_baseline.py)和[端到端脚本](agent-service/evaluation/run_answer_baseline.py)。

### 面试讲法

> 我先固定正确产品 ID 测检索，再用同一批问题回放真实对话。两组结果的差距，帮我把问题定位到 Agent 的产品识别和工具调用。我把「确认产品 → 按目录 ID 检索 → 校验证据后输出」改成后端固定流程。复测中，至少一次传错 ID 的可答题从 14 道降到 0 道。我们还单独核对了引用覆盖，因为即使找对产品，条款缺句也会影响回答。

## 登录与会话

后端通过 PostgreSQL 的 `users` 表验证用户名或邮箱和密码。登录成功后，浏览器在当前标签页保存访问令牌，刷新页面可继续对话。令牌默认 30 分钟有效，可通过 `AUTH_ACCESS_TOKEN_TTL_MINUTES` 调整。

1. 在 `agent-service` 目录执行 `uv sync --locked`。新环境首次配置时，在同一目录执行下列命令，为本地 `.env` 追加随机签名密钥。已有 `AUTH_JWT_SECRET` 的环境沿用原值。同一部署的后端实例使用相同密钥。

   ```powershell
   uv run python -c "import secrets; print('\nAUTH_JWT_SECRET=' + secrets.token_urlsafe(48))" | Add-Content -Encoding utf8 .env
   ```

2. 启动并初始化 PostgreSQL 后，在 `agent-service` 目录创建一个登录账号。按终端提示输入两次密码，长度为 6 至 1024 个字符。

   ```powershell
   uv run python -m scripts.provision_user --username student --email student@example.com
   ```

   若要沿用初始化脚本中的演示用户及其会话，可执行 `uv run python -m scripts.provision_user --username demo --reset-password` 为它设置密码。

3. 确认项目依赖服务已启动，在 `agent-service` 目录执行 `uv run python -m app.main`。启动前端后，在商城点“登录”，再进入智能顾问。会话列表、发送消息、历史、改名和删除都使用登录账号的身份。

回归测试位于 [test_session_authorization.py](agent-service/tests/test_session_authorization.py)。将 `TEST_POSTGRES_DSN` 设置为有创建 schema 权限的 PostgreSQL **测试库**连接串后，在 `agent-service` 目录执行 `uv run python -m unittest discover -s tests -v`。每个测试建立并清理独立 schema。
