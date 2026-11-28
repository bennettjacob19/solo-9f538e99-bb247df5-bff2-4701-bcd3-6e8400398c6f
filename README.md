# 商品图查重 API

入库前用 FastAPI + SQLite 做近重复检测：提交图号与 64 维有符号 16 位整数特征
向量，系统先以每图 16 字节的摘要排除不可能命中的图，只对疑似图回读原向量做精确
欧氏距离判定。额度用尽而仍有疑似图时不会盲目收录，而是返回**复核号**暂缓入库。

## 快速开始

### Docker Compose

```bash
docker compose up --build
# 打开 http://127.0.0.1:8000/docs
```

数据持久化在命名卷 `dedup-data`（`/data/dedup.db`）。容器重建后复核号和库都还在。

### 本地运行

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### 测试

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## 核心规则

| 规则 | 实现 |
| --- | --- |
| 建库时固定欧氏距离阈值 | `meta.distance_threshold` 只在数据库首次创建时写入，之后任何启动参数都被忽略 |
| 每图至多 16 字节摘要 | `images.digest` 为 16 字节；筛查只读该列 |
| 摘要只排除"距离必定大于阈值"的图 | 摘要给出真实距离的**严格下界**，下界 > 阈值才排除 |
| 回读证实 `distance <= 阈值` 即判重 | 以整数平方距离比较，阈值边界含等号 |
| 排除全部库图后才收录 | 只有当疑似图清零且无重复时才 `INSERT` |
| 额度用尽且有疑似图 → 复核号 | `outcome == "pending"`，返回 `review_token`，不写库 |
| 已排除的原向量不得重读 | `review_exclusions` 按 `(token, image_id)` 记录，续核时跳过 |
| 期间新入库的图也要查 | 每轮都重新扫描 `images` 全表，仅跳过已排除项 |
| 每轮报告实际回读条数 | `readbacks_this_round` / `total_readbacks`，并逐轮持久化 |
| 并发近重复最多收录一张 | 整个提交在 `BEGIN IMMEDIATE` 写事务中完成 |
| 重启后可凭原复核号续核 | 复核会话、排除记录、轮次日志全部落库 |

### 16 字节摘要为什么是安全的

把 64 维分成 7 段（10 + 9×6）。对每段求和 `S`，由 Cauchy-Schwarz：

```
||u-v||_seg >= |S(u) - S(v)| / sqrt(n)
```

再叠加反向三角不等式 `||u-v|| >= | ||u|| - ||v|| |`。每段和在入库时被量化到已知
的 uint16 区间，因此两个摘要可以算出一个**下界**，绝不高于真实距离。下界失败时
（≤ 阈值）就回读原向量，所以摘要只可能多读，不可能漏判。

摘要布局（小端）：

| 字节 | 内容 |
| --- | --- |
| 0–13 | 7 个分组的量化和 |
| 14–15 | 量化的 L2 范数 |

`tests/test_dedup.py::test_digest_never_undercuts_true_distance` 用 5000 组随机
向量验证下界永不超过真实距离。

## API

交互式文档：`/docs`（Swagger UI）。

### `POST /submissions` — 提交并执行一轮查重

```json
{
  "image_no": "IMG-2026-0001",
  "vector": [0, 0, "…共 64 个 -32768..32767 的整数"],
  "max_readbacks": 2
}
```

状态码：`201` 已收录；`200` 判重 / 暂缓 / 图号已存在；`409` 图号冲突；`422` 参数非法。

响应（`RoundReport`）：

```json
{
  "outcome": "pending",
  "image_no": "IMG-2026-0001",
  "duplicate_image_no": null,
  "review_token": "71e4893c856f44aa8925ad877baf1867",
  "round_no": 1,
  "readback_budget": 2,
  "readbacks_this_round": 2,
  "total_readbacks": 2,
  "digest_excluded_this_round": 1200,
  "previously_excluded": 0,
  "candidates_checked": 1500,
  "suspects_found": 3,
  "suspects_remaining": 1,
  "library_size": 1500,
  "threshold": 1000.0
}
```

`outcome` 取值：`stored`（已收录）、`duplicate`（库内重复，附
`duplicate_image_no` 与 `duplicate_distance`）、`pending`（暂缓，凭
`review_token` 续核）、`already_exists`（极端竞态下图号已被同批写入）。

### `POST /reviews/{token}/continue` — 凭复核号与新的回读额度继续

```json
{ "max_readbacks": 3 }
```

规则同上：已排除的图不会重读，续核期间新入库的图会参与筛查。复核已结束时返回
`already_completed: true`，且不产生任何新的回读或写入。未知 token 返回 `404`。

### `GET /reviews/{token}` — 复核进度

返回状态、累计回读数、排除统计（`digest` / `readback`）、剩余疑似数，以及逐轮
日志 `rounds[]`（每轮的额度、实际回读、摘要排除数、疑似数、结论）。

### `GET /library` — 库概况

返回固定阈值、摘要算法、摘要字节数、向量维度、图片数、待复核数。

### `GET /health`

## 样例演示

`examples/demo.py` 对运行中的服务演示两个要求场景，图号带随机前缀，可重复运行。

```bash
docker compose up -d
python examples/demo.py http://127.0.0.1:8000
```

实测输出（`DEDUP_THRESHOLD=1000`，与 compose 默认值一致）：

```text
API: http://127.0.0.1:8141
threshold=1000.0 images=0 run=197006

Scenario 1: far image into a non-empty library (budget 0)
  outcome                stored
  image_no               demo-197006-FAR
  duplicate_image_no     None
  readbacks_this_round   0
  digest_excluded_this_round 4
  previously_excluded    0
  suspects_remaining     0
  review_token           None

Scenario 2a: budget exhausted -> deferred
  outcome                pending
  image_no               demo-197006-Q
  duplicate_image_no     None
  readbacks_this_round   1
  digest_excluded_this_round 2
  previously_excluded    0
  suspects_remaining     2
  review_token           434fe06488f94ef59ed7c7d2d83b9803

Scenario 2b: new duplicate ingested while paused
  outcome                stored
  image_no               demo-197006-LATE
  duplicate_image_no     None
  readbacks_this_round   3
  digest_excluded_this_round 2
  previously_excluded    0
  suspects_remaining     0
  review_token           None

Scenario 2c: resume original review token
  outcome                duplicate
  image_no               demo-197006-Q
  duplicate_image_no     demo-197006-LATE
  readbacks_this_round   3
  digest_excluded_this_round 0
  previously_excluded    3
  suspects_remaining     0
  review_token           None

Per-round readback log:
  round 1: budget=1 readbacks=1 digest_excluded=2 previously_excluded=0 suspects_remaining=2 verdict=pending
  round 2: budget=20 readbacks=3 digest_excluded=0 previously_excluded=3 suspects_remaining=0 verdict=duplicate
  exclusions: {'digest': 2, 'readback': 4}
```

要点：

- **非空库零回读收录**：场景 1 中 4 张库图全部被摘要排除，`readbacks_this_round` 为 0。
- **续核发现新入库的重复图**：场景 2 暂缓后新写入 `LATE`，续核时第 2 轮把它查出来。
  第 2 轮 `previously_excluded=3`，正是第 1 轮已排除的图，说明它们没有被重读。

## 数据结构

- `images`：`image_no` 唯一，`vector`（128 字节）、`digest`（16 字节）。
- `review_sessions`：复核号、原向量、状态（`pending`/`stored`/`duplicate`）、轮数、累计回读。
- `review_exclusions`：`(token, image_id)` 主键，记录被排除的原因（`digest`/`readback`）与距离。
- `review_rounds`：每轮审计日志，含实际回读条数。
- `meta`：`distance_threshold`、`digest_algorithm`、`schema_version`。

SQLite 以 WAL 模式运行；每次请求使用独立连接，提交与续核用 `BEGIN IMMEDIATE`
串行化写入，保证并发近重复最多收录一张。

## 配置

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `DEDUP_DB_PATH` | `./data/dedup.db` | SQLite 文件路径 |
| `DEDUP_THRESHOLD` | `1000` | 欧氏距离阈值，**仅首次建库生效** |
| `DEDUP_PORT`（compose） | `8000` | 宿主机端口 |

## 目录

```
app/
  main.py      FastAPI 应用与请求/响应模型
  service.py   查重轮次、复核会话、原子入库
  vector.py    向量打包、16 字节摘要及下界、精确距离
  db.py        SQLite schema 与固定阈值
tests/         27 个测试（含摘要可靠性、续核、重启、并发）
examples/      demo.py 端到端演示
```
