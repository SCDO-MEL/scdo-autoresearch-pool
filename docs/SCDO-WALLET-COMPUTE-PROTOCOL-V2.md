# SCDO Wallet ↔ Compute Pool Protocol v2.0–v2.2

本文档是实现级协议说明。JSON 字段名、签名原文和合约摘要必须与
`coordinator/federation.py`、`coordinator/vouchers.py`、
`contracts/SCDOComputeEscrow.sol` 以及 JS Wallet 保持逐字节一致。

协调器继续使用 Python 标准库，并只绑定 loopback
（生产模板为 `127.0.0.1:8788`）。M1 推理、DiLoCo、TRAIN/VERIFY
与钱包注册路由保持不变。

## 1. 多节点联邦路由网格

每个协调器是一个 router，拥有稳定的 `router_id` 与
`router_address`（EIP-191 签名地址）。节点之间没有中心目录：
对等节点通过签名注册和 gossip 交换能力，任意健康 router 都可以
接收钱包调用并转发，因此不存在单点故障。

### 1.1 SQLite `federation_peers`

| 列 | 类型 | 含义 |
|---|---|---|
| `router_id` | TEXT PK | 对端 router 标识 |
| `base_url` | TEXT | `http`/`https` 根 URL，不含 path |
| `router_address` | TEXT | 对端签名地址（小写 0x） |
| `models_json` | TEXT | 广告模型 JSON 数组 |
| `price_per_1k_wei` | TEXT | 每 1k token 报价（wei） |
| `online_workers` | INTEGER | 在线推理 worker 数 |
| `avg_latency_ms` | INTEGER | 平均延迟 |
| `last_seen_at` | REAL | 最近一次签名心跳 |
| `status` | TEXT | `healthy` / `unhealthy` / `offline` |

### 1.2 签名原文

注册与 gossip 使用同一描述符，仅 `kind` 不同：

```
SCDO Federation Register
Router ID: {router_id}
Base URL: {base_url}
Router Address: {router_address}
Models: {compact JSON array}
Price Per 1k Wei: {price_per_1k_wei}
Online Workers: {online_workers}
Avg Latency Ms: {avg_latency_ms}
Timestamp: {unix_seconds}
```

Gossip 将第一行换成 `SCDO Federation Gossip`。签名是对该 UTF-8
原文的 EIP-191 `personal_sign`，恢复地址必须等于 `router_address`。
`timestamp` 与服务器时间相差不得超过 300 秒。

### 1.3 HTTP

| 方法 | 路径 | 认证 | 作用 |
|---|---|---|---|
| `POST` | `/api/v1/federation/peers/register` | 描述符内 EIP-191 签名 | 注册对端 |
| `GET` | `/api/v1/federation/peers` | 无 | 返回未过期的健康 router |
| `POST` | `/api/v1/federation/gossip` | 描述符内 EIP-191 签名 | 能力与健康心跳 |

`base_url` 必须是 `http` 或 `https`，hostname 非空，禁止 userinfo。
默认拒绝 loopback、私网、link-local 与无法解析的主机，防止 SSRF。
测试模式设置 `COORD_FEDERATION_ALLOW_LOOPBACK=1` 或 `COORD_TEST_MODE=1`
后才允许 `127.0.0.1`。所有出站请求在 `urlopen` 前再次校验 scheme。

健康判定：`status=healthy` 且 `last_seen_at` 在 120 秒内。

## 2. 钱包到钱包 `A → B → C` 无状态调用

`POST /api/v1/inference/invoke`（Worker / Wallet Bearer）请求：

```json
{
  "model_id": "mock-w4a16",
  "lora_id": null,
  "openai_payload": {"messages": [{"role": "user", "content": "hi"}]},
  "max_tokens": 256,
  "trace_id": "tr_abc",
  "hop_count": 0,
  "max_hops": 3,
  "visited_routers": [],
  "budget_cap_wei": 0,
  "voucher": null
}
```

硬限制：若 `hop_count >= min(max_hops, 5)`，或当前 `router_id` 已在
`visited_routers` 中，返回 **HTTP 400**。

路由顺序：

1. 若本机存在未禁用、心跳未过期、且广告 `model_id` 的推理设备，
   则本地入队，记录 `trace_id`、`caller_wallet`、`hop_count`。
2. 否则选择广告该模型、不在 `visited_routers` 中、报价最低且延迟
   最低的健康对端，转发时设置 `hop_count+1`，并把自身
   `router_id` 追加到 `visited_routers`。对端超时或 5xx 时自动
   尝试下一个对端。

成功响应：

```json
{
  "job_id": "inf_...",
  "routed_via": "router-c",
  "trace_id": "tr_abc",
  "hop_count": 2,
  "status": "completed",
  "result": {"output_text": "..."}
}
```

`budget_cap_wei > 0` 时，跳过 `price_per_1k_wei` 超过预算的对端。

本地 GPU agent 通过同一 IPC 通道提供 `invoke`，钱包 A 无需直接
访问远端 HTTP。

## 3. 链下 EIP-191 累计微支付凭证

域分隔字符串：`SCDO_COMPUTE_VOUCHER_V2`（23 字节，无长度前缀）。

Solidity / Python / JS 必须计算同一 packed 摘要：

```
structHash = keccak256(abi.encodePacked(
  "SCDO_COMPUTE_VOUCHER_V2",
  uint256 chainId,
  address escrowContract,
  bytes32 channelId,
  address payer,
  address payee,
  uint64 nonce,
  uint256 cumulativeAmountWei,
  uint64 expiresAt
))
digest = keccak256("\x19Ethereum Signed Message:\n32" || structHash)
```

`abi.encodePacked` 宽度：`chainId` 32 字节，地址 20 字节，
`channelId` 32 字节，`nonce`/`expiresAt` 各 8 字节，金额 32 字节。
签名为 65 字节 `r||s||v`，`s` 必须是规范低半阶，恢复地址必须等于
`payer`。

协调器 `POST /api/v1/vouchers/submit` 校验：签名、`expires_at > now`、
`nonce` 与 `cumulative_amount_wei` 相对该 `channel_id` 严格递增
（禁止回滚）。若 `escrow_balances` 记录了付款人存款，则累计金额
不得超过该上限。

`GET /api/v1/vouchers/balance?address=0x...` 返回该地址作为
payer/payee 的通道与应收/应付合计。

### 3.1 Golden test vectors

测试密钥是公开的 secp256k1 标量 `1`（payer）与 `2`（payee），
仅用于固定向量，不是生产密钥。

公共字段：

- `chain_id`: `5680`
- `escrow_contract`: `0x0000000000000000000000000000000000005680`
- `payer`: `0x7e5f4552091a69125d5dfcb7b8c2659029395bdf`
- `payee`: `0x2b5ad5c4795c026514f8317c7a215e218dccd6cf`

**Vector 1**

- `channel_id`: `0x1111...11`（32 字节 `0x11`）
- `nonce`: `1`
- `cumulative_amount_wei`: `1000`
- `expires_at`: `2000000000`
- `struct_hash`: `0x44dda5e7a322bdca56f1251dd188ad5a7ebff4e930eddfbbe37daefb076c669d`
- `digest`: `0x93819d0492b292f1cb87dbc174ec885514334f179f924b0f852c3da80ccf1665`
- `signature`: `0x546bc0591eff9515b3a70eb25b6267f5fa43909c3e5e574665891019407eeed4409a83f152689660a0d652608b8e2922a9d50d26dfe919106f755af2dded3f1b1c`

**Vector 2**

- `channel_id`: `0x2222...22`（32 字节 `0x22`）
- `nonce`: `2`
- `cumulative_amount_wei`: `2500`
- `expires_at`: `2000003600`
- `struct_hash`: `0x423fe4c02e1b14c31bfd23628defb6fa3e24378fc8c9552f8be0addd1010b510`
- `digest`: `0xcc163041429ab301ab7ffe386ce86b84a2d23fac6057709cb4f9f3e3e204eb19`
- `signature`: `0xaaf1f628e632eb5ec9ab41bdae61314d4e8455af0d2cbffcd90ba9607acd0ca80edb8001eba4155aee906704c05efc3e1b7d80fff4e907e66617221d3208e2b11c`

Python 测试与 `contracts/test/test_compute_escrow.py` 都断言上述
摘要与签名。

## 4. 多边净额与链上托管

`POST /api/v1/vouchers/net-settlement` 读取未过期通道的最新累计
金额，计算每个地址的净头寸。例如 `A → B 100` 且 `B → C 60` 时：

- A: `-100`
- B: `+40`
- C: `+60`

然后输出最少转账集合（债务人对债权人贪心匹配）以及可提交
`claimVoucher` 的最新签名凭证。

### 4.1 `SCDOComputeEscrow.sol` 生命周期

1. `deposit()`：`balances[msg.sender] += msg.value`，发出 `Deposited`。
2. `requestWithdraw(amount)`：把余额转入 `pendingWithdrawals`，解锁
   时间为 `now + withdrawDelay`（默认 1 小时）。付款人不能立刻抽走
   仍需支付在途凭证的资金。
3. `executeWithdraw()`：仅在时间锁到期后把 pending 金额转回付款人。
4. `claimVoucher(...)`：
   - `block.timestamp <= expiresAt`
   - `nonce > highestNonce[channelId]`
   - `cumulativeAmount > claimedAmount[channelId]`
   - 调用者为 `payee`、`payer` 或授权 settler
   - 重算上述 EIP-191 摘要，`ecrecover` 拒绝零地址与可锻 `s`
   - `delta = cumulativeAmount - claimedAmount`
   - 先更新 nonce / claimed / balance（CEI + `nonReentrant`），把
     `delta` 记入 `pendingPayouts[payee]`，发出 `VoucherClaimed`
   - `payee` 再调用 `withdrawPayout()` 提取，收款地址固定为
     `msg.sender`

链 ID 固定为 SCDO Shard0 `5680`，编译器 `solc 0.8.24`，
`evm_version paris`。

## 5. v2.1 链上读数、领取 calldata 与联邦引导

Shard0 部署记录见 `contracts/deployments/shard0-5680-compute-escrow.json`：
合约 `0x5eEAACF0Fe11aB50343dCC5EEAf1C8cF9eD44123`，`withdrawDelay = 3600`。

`coordinator/escrow_settle.py` 只用标准库访问 JSON-RPC。RPC 必须是
`https://`，测试模式才允许 `http://127.0.0.1`。RPC 不可达时返回
`rpc_ok: false`，协调器不得崩溃。只读 getter 与 Solidity 一致：
`balances(address)`、`claimedAmount(bytes32)`、`withdrawDelay()`、
`SCDO_SHARD0_CHAIN_ID()`。

| 方法 | 路径 | 认证 | 作用 |
|---|---|---|---|
| `GET` | `/api/v1/escrow/status` | 无 | 链上 TVL / 延迟 / 块高（缓存 15s）与 SQLite 凭证摘要 |
| `POST` | `/api/v1/vouchers/prepare-claim` | Worker / Wallet Bearer | 返回可广播的 `claimVoucher` calldata |
| `GET` | `/api/v1/inference/status` | 无 | 在线推理 GPU、模型报价与联邦 peer |

`COORD_FEDERATION_BOOTSTRAP_PEERS` 为逗号分隔的 router 根 URL。配置后，
后台线程用 `COORD_ROUTER_KEY_FILE` 签署 Register / Gossip 描述符，并按
`COORD_FEDERATION_GOSSIP_INTERVAL_SEC`（默认 45s）向引导节点公告本机模型
与在线 worker 数。私钥只从磁盘读取，不得写入日志。

## 6. v2.2 OpenAI-Compatible API

`GET /v1/models` 为公开只读接口，聚合本机在线且心跳未过期的推理设备，
以及 `federation_peers` 中健康对端广告的模型。
`POST /v1/chat/completions` 需要 Worker / Wallet Bearer token，请求走
既有 v2.0 `invoke` 联邦路由（本机 GPU 与 `A → B → C` 多跳均可）。
`model` 支持 `<model_id>` 或 `<model_id>:<lora_id>`。`stream: true` 时
返回 `text/event-stream` 的 OpenAI `chat.completion.chunk` SSE。

公开入口把 `/autoresearch-pool` 前缀剥掉后转到 loopback 协调器：

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://scdo.com.au/autoresearch-pool/v1",
    api_key="<worker-or-wallet-token>",
)
print(client.models.list())
print(client.chat.completions.create(
    model="mock-w4a16",
    messages=[{"role": "user", "content": "hi"}],
))
```
