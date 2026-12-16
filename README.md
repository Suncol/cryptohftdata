# HFT Data Downloader (`cryptohftdata`)

基于 [`cryptohftdata`](https://pypi.org/project/cryptohftdata/) 与 `uv` 构建的加密货币高频数据日级/批量下载工具，一并下载指定标的单日或多日的 5 类核心衍生品数据：

- `trades`（逐笔成交）
- `orderbook`（L2 订单簿快照与增量更新）
- `mark_price`（标记价格与资金费率）
- `open_interest`（持仓量）
- `liquidations`（强平事件）

## 1. 环境初始化（uv）

项目已通过 `uv` 创建虚拟环境 `.venv` 并安装 `cryptohftdata`（含 `pandas`、`pyarrow`、`zstandard` 等依赖）。在新机器或重建环境时运行：

```bash
uv sync
```

API Key 默认从环境变量 `CRYPTOHFTDATA_API_KEY` 或项目根目录的 `.env`（已加入 `.gitignore`）自动加载：

```bash
cp .env.example .env
# 编辑 .env 填入 CRYPTOHFTDATA_API_KEY=...
```

## 2. 为什么默认采用 `mode="bulk"`？

实测 `BINANCE_FUTURES` 上 `BTCUSDT` 在 `2026-11-26` 的单日数据量：

| 数据集 | 磁盘占用（压缩 Parquet） | 单日行数 | 直接加载进 pandas 内存估算 |
| --- | ---: | ---: | ---: |
| `trades` | 36.61 MiB | 3,571,204 | ~310 MiB |
| `orderbook` | 555.80 MiB | 151,299,786 | **~19 GiB（拼接峰值 >30 GiB，易 OOM）** |
| `mark_price` | 2.30 MiB | 86,400 | ~10 MiB |
| `open_interest` | 51.78 KiB | 289 | <1 MiB |
| `liquidations` | 127.09 KiB | 927 | <1 MiB |

因此下载模块默认使用 **`mode="bulk"`**：
- 直接通过 R2 S3 并发流式落盘小时级 Parquet，**内存占用恒定极低**，不会因为 `orderbook` 导致 OOM；
- 内置 `_chd_bulk_manifest.jsonl` 断点续传与 `.part` 原子写入；
- 如需单日单文件，可开启 `merge_daily=True`，内部使用 `pyarrow.parquet.ParquetWriter` 逐 row-group 低内存流式合并，并对 `open_interest` 按 `timestamp` 自动去重（与 `get_open_interest()` 一致）；
- 如确实需要调用 SDK 的 `get_trades` / `get_orderbook` / `get_mark_price` / `get_open_interest` / `get_liquidations` 直接返回或保存 DataFrame，也提供 `mode="dataframe"` 及 `fetch_symbol_day_dataframes()`。

## 3. 快速运行：BTCUSDT 单日下载示例

```bash
uv run python examples/download_btcusdt.py
```

默认下载 `BINANCE_FUTURES` 上 `BTCUSDT` 在 `2026-11-26` 的全部 5 类数据到 `./data`，并打印每个数据集的文件数、总行数、磁盘大小及前 3 行安全预览（仅读取首批次，不加载全表）。

## 4. 轻松扩展为批量运行脚本

### 方式 A：直接修改 `examples/download_btcusdt.py` 顶部配置区

```python
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
START_DATE = "2026-11-24"
END_DATE = "2026-11-26"
```

### 方式 B：通过命令行参数直接批量调度（无需改代码）

```bash
# 多标的 + 日期区间
uv run python examples/download_btcusdt.py \
  --symbols BTCUSDT ETHUSDT SOLUSDT \
  --start-date 2026-11-24 \
  --end-date 2026-11-26 \
  --workers 24 \
  --summary-json data/batch_summary.json

# 或使用内置 CLI 命令，从文件读取标的列表
uv run hft-download \
  --symbols-file symbols.txt \
  --start-date 2026-11-20 \
  --end-date 2026-11-26 \
  --merge-daily
```

## 5. 作为 Python 模块调用

```python
import cryptohftdata as chd
from hft_data_downloader import DailyHFTDownloader, download_symbol_day, download_batch

# 1) 单标的、单日下载（推荐）
result = download_symbol_day(
    symbol="BTCUSDT",
    day="2026-11-26",
    exchange=chd.exchanges.BINANCE_FUTURES,
    output_dir="data",
)
print(result.summary_table())

# 2) 批量下载（复用同一个客户端连接池与凭证）
with DailyHFTDownloader() as dl:
    batch = dl.download_batch(
        symbols=["BTCUSDT", "ETHUSDT"],
        start_date="2026-11-24",
        end_date="2026-11-26",
        exchange=chd.exchanges.BINANCE_FUTURES,
        output_dir="data",
        merge_daily=False,  # 设为 True 可流式合并为单日单文件
    )
    batch.save_summary("data/summary.json")

# 3) 小数据集（如不含 orderbook）直接获取内存 DataFrame（对应 get_* 接口）
with DailyHFTDownloader() as dl:
    dfs = dl.fetch_symbol_day_dataframes(
        symbol="BTCUSDT",
        day="2026-11-26",
        datasets=("trades", "mark_price", "open_interest", "liquidations"),
    )
    print(len(dfs["trades"]), dfs["mark_price"].head())
```

## 6. 读取已下载的 Parquet 数据

Hive 分区布局（默认）可直接由 `pyarrow.dataset` / `pandas` / `polars` / `duckdb` 读取：

```python
import pyarrow.parquet as pq

# 读取某小时或全天（注意：orderbook 全天体积大，建议按小时或按列流式读取）
table = pq.read_table(
    "data/exchange=binance_futures/data_type=trades/date=2026-11-26",
    columns=["event_time", "price", "quantity", "is_buyer_maker"],
)
df = table.to_pandas()
```

## 7. 增量盘口转全量 Top-20（100ms）盘口快照（`hft-build-book`）

针对已下载的 Hive 小时级 `orderbook` 增量 Parquet，项目提供独立、可断点续传的盘口重建工具 `hft-build-book`（内置 C++17 原生加速核 + 等价纯 Python 参考核）：

- 自动兼容早期 3 路采集器去重（取最早 `received_time`）、跨时期 Schema 演变（如可选 `order_count`）、`noop` 帧以及 Binance Futures `U <= last_update_id <= u` 快照精确跨立锚定；
- 支持 `2025-07-01` 起无周期性快照的纯增量流跨小时/跨日连续递推，内置分级断档容错（短断档 `≤10s` 保留盘口并按档位新鲜度 `last_touched_u` 自动清理交叉档；长断档/缺小时清空重暖）与显式质量列 `book_status` / `seconds_since_gap`；
- 自动前瞻读取次日 `hour=00` 开头约 200ms 的 `event_time` 跨日溢出更新，按日输出单文件 Hive 分区 Parquet（86 列、`float64` 精度、Zstd 压缩）与日终状态 Checkpoint（`.ckpt.npz`）。

### 命令行用法

```bash
# 1) 预检可安全转换的完整日期（自动跳过含 .part 写入中的日期）
uv run hft-build-book \
  --input-dir /content/drive/MyDrive/data/cryptodata \
  --output-dir /content/drive/MyDrive/data/cryptodata_book_top20_100ms \
  --symbols BTCUSDT ETHUSDT \
  --dry-run

# 2) 执行批量/增量转换（默认 Top-20、100ms、C++17 加速、磁盘低于 10 GiB 自动暂停）
uv run hft-build-book \
  --input-dir /content/drive/MyDrive/data/cryptodata \
  --output-dir /content/drive/MyDrive/data/cryptodata_book_top20_100ms \
  --symbols BTCUSDT ETHUSDT \
  --depth 20 \
  --freq-ms 100 \
  --verbose
```

Colab 环境可直接运行预置的增量追跑脚本：

```bash
uv run python examples/build_orderbook_colab.py --max-days 5 --verbose
```

### 断点续跑与故障恢复

默认续跑和 `--dry-run` 共用同一套跳过检查。构建时先验证暂存 Parquet 的行数，覆盖旧文件前撤销旧的成功记录，写完日文件并回读验证 checkpoint 后，最后原子发布 `_audit` 下的 JSON。请为每套盘口深度、频率和回放参数使用独立的输出目录，同一标的、日期只允许一个写入进程。

- 跳过时读取审计 JSON 和压缩 checkpoint，核对交易所、标的、日期、回放参数、行数、状态计数和 checkpoint 的 SHA-256。日文件只做文件系统 `stat` 检查大小及修改时间，不打开 Parquet，也不扫描当天的小时目录。文件大小和修改时间都未变的内容损坏无法通过此检查识别。
- 缺文件、写入中断、校验不符或前一日 checkpoint 变化时，程序重新检查原始输入。输入就绪后重建，遇到 `.part` 则暂缓。使用 `--allow-trailing-day` 构建的尾日会在次日零点数据到达后重新计算。
- 自动修复时，如果目录读取失败，或现有审计表明曾使用的小时数据、次日零点数据已经缺失，程序会保留原文件，等待输入恢复。只有确定要用减少后的输入重新生成时才使用 `--overwrite`。
- 如果只从次日开始跑，而前一日的结果不完整，程序会报告失败并停止该标的。把起始日期提前到需要修复的日期再运行即可。没有任何前日产物时仍允许冷启动。原始小时数据发生更正时，请从更正日开始使用 `--overwrite`，若更正涉及跨日溢出，请再提前一天。
- 旧版成功审计缺少摘要。使用默认回放参数时会解码并核对旧 checkpoint，以文件时间判断上游是否更新。旧版结果无法核对日文件的原始修改时间。缺少审计或无法验证非默认回放参数时需要重建。

### 下游读取与质量过滤示例

`book_status` 枚举：`0 = OK_ANCHORED`、`1 = OK_CONTINUOUS`、`2 = SOFT_GAP_RECOVERING`、`3 = WARMING_UP`、`4 = STALE_NO_UPDATE`。

```python
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

table = pq.read_table(
    "data_book_top20_100ms/exchange=binance_futures/symbol=BTCUSDT/date=2025-07-01/book_top20_100ms.parquet"
)
# 仅保留高置信连续盘口行
clean = table.filter(pc.is_in(table["book_status"], value_set=pa.array([0, 1], type=pa.int8())))
```
