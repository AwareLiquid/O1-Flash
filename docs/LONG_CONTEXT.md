# 千萬級時序上下文：液態狀態 + 流式讀出

> 結論先講：O1-Flash 的千萬級能力來自**液態循環狀態通道**，不是 ring
> attention。純 O 系列沒有 attention、沒有 KV cache；狀態大小從第一個
> token 到第一千萬個 token 完全一樣。真正需要補的不是「更大的狀態」，
> 而是**讀出（readout）也要 streaming**，否則 `y (B,T,D)` 會先把記憶體
> 撐爆。

## 1. 兩個不同的 O(1)

| 部分 | 传统做法 | O1-Flash v2 |
|---|---|---|
| 攜帶狀態 | KV cache O(T) | `h_last (B,P,S,d)`，O(1) |
| 讀出緩衝 | 整條 `y (B,T,D)` | 在線 mean / online-softmax 累加器，O(1) |
| 當前 chunk | — | `(B, chunk, D)`，只保留這一段 |
| 總推理記憶體 | O(T) | **O(chunk + questions·rd)**，與總 token 數無關 |

`mt_flash/liquid_core_v2.py` 的 chunked associative scan 回傳完整
`H_t (B,T,P,S,d)`；`mt_flash/streaming.py` 的 `StreamingSession` 把每個
chunk 的 `y` 吃掉，只留下：

- 均值池化：`Σy` 與 `count`；
- attention 池化：每個問題一組 online-softmax 的 `(m, l, acc)`；
- 每個 block 的 `h_last`。

所以總 token 數增加時，狀態與累加器的 shape 不變。

## 2. ring attention 的真實角色

| 路線 | 長程記憶 | 近程精確語義 | ring attention |
|---|---|---|---|
| Transformer | KV cache，O(T) | 全注意力 | 超長上下文的必需品 |
| M 系列（混合） | 液態狀態通道 | 局部滑動注意力窗口 | 只把局部窗口從 128K 扩到 512K/1M，**不影響千萬級長程** |
| **O 系列（本倉）** | 液態狀態通道 | 無注意力 | **無處可用**；純 O 系列根本沒有 attention |

因此「O1-Flash 能不能跑 10M」與 ring attention 無關。O1-Flash 是純
O 系列決策模型：`liquid_core_v2` 的 token mixer 只有多時間尺度 gated
linear recurrence，沒有任何 cross-token attention。

## 3. 流式 API

```python
from mt_flash.config import FlashConfig
from mt_flash.model import O1Flash
from mt_flash.schema import ChoiceQuestion

model = O1Flash(FlashConfig(bidirectional=False))   # 流式必須 causal
q = ChoiceQuestion("route", ("billing", "infra", "other"))
session = model.stream([q])

for chunk_ids in chunks:          # 每個 chunk 是 (B, T_chunk) byte ids
    session.feed(chunk_ids)

resp = session.finish()           # typed decision
print(resp.answers["route"].to_dict())
```

- `feed()` 只保留當前 chunk；回傳值為 `None`。
- `session.state_bytes` 是固定大小的状态 + 累加器 footprint。
- `session.tokens_seen` 是已消耗的真實 token 數。
- `bidirectional=False` 是硬性要求：causal stream 看不到未來 token。
  需要雙向的離線模型請用 `O1Flash.forward`（T 有界）或訓練一個
  streaming checkpoint。

## 4. 基準

```bash
# 100K smoke（約 4 秒，CPU）
python -m benchmarks.long_context --tokens 100000 --chunk 4096 \
    --d-model 32 --n-layers 1 --no-hybrid

# 10M（小模型；CPU 約數分鐘）
python -m benchmarks.long_context --tokens 10000000 --chunk 4096 \
    --d-model 32 --n-layers 1 --no-hybrid --report-every 1000000 \
    --out results/long_context_10m.json
```

固定狀態大小（batch 1）：

| 配置 | `h_last` 總量 | 說明 |
|---|---:|---|
| `d=32, 1 layer`（基準用） | 4,292 B | 含 readout 累加器 |
| **default `d=256, 4 layers`** | **33,280 B ≈ 33 KB** | 4 × 13 × 5 × 32 × 4 bytes；與 T 無關 |

實測（2026-12，CPU，`d=32, 1 layer, chunk=4096, hybrid=False`）：

| tokens | state bytes | RSS | tokens/s | 備註 |
|---:|---:|---:|---:|---|
| 25,600 | 4,292 | 544.7 MB | 25,885 | state 平坦 |
| 50,176 | 4,292 | 544.7 MB | 23,100 | |
| 75,776 | 4,292 | 544.7 MB | 23,799 | |
| 100,000 | 4,292 | 545.1 MB | 24,263 | `state_flat=true` |
| 1,003,520 | 4,292 | 636.6 MB | 16,519 | |
| 2,002,944 | 4,292 | 638.0 MB | 20,838 | |
| 3,002,368 | 4,292 | 626.1 MB | 22,116 | |
| 4,001,792 | 4,292 | 637.3 MB | 22,158 | |
| 5,001,216 | 4,292 | 637.8 MB | 22,719 | |
| 6,000,640 | 4,292 | 638.0 MB | 23,005 | |
| 7,000,064 | 4,292 | 436.1 MB | 29,990 | |
| 8,003,584 | 4,292 | 362.4 MB | 29,844 | |
| 9,003,008 | 4,292 | 158.0 MB | 29,162 | |
| **10,000,000** | **4,292** | **146.1 MB** | **28,752** | **`state_flat=true`，347.9 s** |

**10M 完成。** `state_bytes` 從 25.6K 到 10M 都是 **4,292 B**，
`state_flat=true`；RSS 後段下降是 Python allocator 回收，不是狀態增長。
完整 JSON：`results/long_context_10m.json`。這個基準刻意用最小模型，
讓 CPU 在數分鐘內跑到千萬級；真實 4.5M 模型的 state 常數是 ~33 KB，
時間成本按 tokens/s 線性放大。

10M 的完整 JSON 會寫入 `results/long_context_10m.json`（若本次執行完成）。
這個基準證明的是**記憶體與狀態的平坦性**，不是決策準確率；準確率由
`benchmarks/train_o1flash.py` + `benchmarks/eval_o1flash.py` 另行量測。

## 5. 為什麼不是「無腦加大狀態」

- 把 `h` 加上 T 維度會直接違反 `test_state_size_flat_across_context_lengths`
  的紅線；
- 把整條 `y` 留著做 readout 會讓記憶體回到 O(T)，即使 recurrence 本身是
  O(1)；
- 千萬級的正確做法是：**O(1) recurrence + O(1) streaming readout**，
  而不是更大的 cache 或 ring attention。

## 6. 已知邊界

1. **計算是 O(T)**：記憶體平坦不等於時間平坦；10M token 仍要跑 10M 步
   的 recurrence。基準中的 tokens/s 是這個模型在該硬體上的實際吞吐。
2. **hybrid readout 是 chunk-local**：每個 chunk 的 raw byte embedding
   只用於當前 chunk 的讀出，不會跨 chunk 保存；跨 chunk 的長程信息由
   液態狀態承載。這是 O(1) 記憶體的交換條件。
3. **雙向模型不能 streaming**：`bidirectional=True` 需要反向掃描；請用
   `bidirectional=False` 訓練 streaming checkpoint。
4. **校準與決策品質分開**：streaming 只保證記憶體與數值路徑；準確率、
   ECE、conformal coverage 由評測腳本量測。
