# O1-Flash 设计文档 — JEV 并行理念映射

## 1. 为什么是 O 系列

M1 仓库三条产品线的成熟度盘点（2026-09-18）：

| 线 | 实测资产 | Flash 适配度 |
|---|---|---|
| M 系列（混合注意力+液态） | 跨窗回忆 0.56、EWC 抗遗忘 | 认知/Pro 线，不该做 Flash |
| **O 系列（ARR 无注意力）** | **O(1) 0.381MB 状态、8063×@1M、5MB ONNX 唤醒词、CPU 推理、电池流** | **唯一产品级实测，唯一候选** |
| M2（实验仓） | DPO/GRPO 参考、架构实验 | 不是模型 |

O 系列的短板（2.15× teacher PPL 的研究预览）恰好被 System One 定位绕开：
不做文本生成，PPL 不再是核心指标——核心指标变成决策准确率与置信度校准，
这两者恰好是 O(1) 状态 + 并行读出的主场。

## 2. JEV 并行理念 → O1-Flash 的映射

Jev（TypeSafe, 2026-09-15，Diogo Almeida）的四个核心理念与本仓库的落点：

| Jev 理念 | Jev 实现 | O1-Flash 落点 | 差异 |
|---|---|---|---|
| **共享状态编码一次** | KV cache（O(T)）| 液态递归携带状态 **O(1)** | 我们更强：状态大小与长度无关 |
| **问题独立并行读出** | 决策头一次前向，无跨问题注意力 | `decision_heads.py`，结构上无跨问题通路 | 等价（有测试锁定） |
| **类型化输出，schema 内不可能出错** | Choice/Score/Probability | `schema.py` 同名三类型，输出只可能是概率向量 | 等价 |
| **校准置信度（RLCD）** | 未公开方法 | `calibration.py`：Brier+CE 训练、ECE 报告（参考实现，诚实声明非 RLCD） | 我们是公开参考配方 |
| **级联快慢** | 快模型 + 慢 LLM 按置信度路由 | 设计对齐 M1 的 DualSpeedSentry/salience 点火管线（未在本仓实现） | 复用而非重造 |

## 3. 液态递归核（`liquid_core.py`）

M1 `mt_lnn/mt_lnn_v2.py` MTLNNLayerV2 的独立移植（逐行对照数学，非复制）：

1. 因式分解投影：D → r → P·d
2. 每原丝混合 W_mix (P,d,d)，跨尺度共享
3. 每 (proto, scale) 对角 sigmoid 调制 A_ps
4. τ 阶梯（softplus 参数化，几何扩展）+ 可选选择性衰减
5. 扫描：h_ps,t = decay·h_ps,t-1 + (1-decay)·A_ps,t —— **顺序循环（O(T) 算力，O(1) 状态）**
6. κ 门控 softmax 尺度混合（内容依赖）
7. 每维 SiLU 输出门（Mamba 式）

**已知差异**：M1 有 Blelloch 并行扫描/chunkwise（SSD 式）路径，本仓用顺序
循环——数学等价、状态契约相同，作为后续优化记录在案（见 HANDOFF 待办）。

**init 纪律**（与 M1 一致，测试锁定）：
- `selective_decay` 开启时 w_dt 零初始化、b_dt=softplus⁻¹(1) → dt≡1，
  与静态路径逐位一致（`test_selective_decay_inits_to_static_path`）
- κ 门零初始化 → 尺度混合从均匀开始
- 残差恒等：所有投影无偏置

## 4. 并行决策头（`decision_heads.py`）

```
state (B, D) ── choice_proj ──> key (B, D)
                                   │  bilinear: key · option_embedding
option text ── 共享字节嵌入 ──> opts (1, N, D) ──> logits (B, N) ── softmax
```

- **Choice**：选项经同一冻结嵌入层（无递归，便宜）→ 双线性打分 → 分布
- **Score**：state → 线性 → levels 分布（有序语义由标签序承载）
- **Probability**：state → sigmoid → p
- **置信度 = 分布峰值度**（Jev 定义）：扁平分布=低置信，无论谁赢
- **并行性由结构保证**：任何问题头只读共享 state，无跨问题注意力 →
  "加不加问题 B，A 的答案逐位一致"是可测试的属性，不是承诺

## 5. 校准（`calibration.py`）

RLCD 的公开参考配方（诚实：TypeSafe 方法未公开，我们给的是同名目标的
开源实现，不声称等价）：
- 损失 = Brier（proper scoring rule）+ 决策 CE
- 报告指标 = 决策 ECE（置信度=峰值度，正确性=argmax）
- 不做 RL——纯监督配方，README 已注明差异

## 6. 诚实边界

1. 本仓无训练权重：是架构+训练参考，与 M2 的 DPO/GRPO 参考同级
2. 无决策质量数字：不宣称与 Jev 的 67.8% 可比
3. 顺序扫描未优化：长输入的吞吐优化待做
4. 级联（快→慢路由）只做了设计对齐，未实现——M1 的 pipeline.py 是现成蓝本

## 7. 实测发现：联合多问题训练 → 混合读出解决（2026-09-18）

训练参考的实测矩阵（合成票分类，600 步，同一批 heads/loss）：

| 实验 | dept acc | sev acc | urgent acc |
|---|---|---|---|
| 单问题训练（各自） | **1.00** | — | — |
| 联合 3 问题（纯液态读出） | 0.19-0.31 | 0.5-0.68 | ~1.0 |
| 联合 3 问题（纯 MLP 基线替换液态核） | 0.69 | 0.75 | 1.0 |
| **联合 3 问题（混合读出：液态 + 原始嵌入）** | **0.73** | **0.81** | **1.0** |

**结论链**：
1. **padding 污染**（已修）：可变长 pad token 污染扫描状态 →
   屏蔽扫描（masked scan）后单问题信号任意位置学满
2. **时间衰减偏置**（结构属性）：末位读出对早期 token 衰减 → 双向扫描缓解
3. **联合训练干扰的根因**：液态扫描把位置内容在时间上混合（这是 O(1)
   压缩记忆的代价）——纯位置读出无法再分离多信号。位置注意力在联合
   训练中无法锐化（实测权重 ~均匀）
4. **解法：混合读出**（`hybrid_readout=True`，默认开）——把**原始字节
   嵌入**并接在液态输出后面，决策头获得直接的 token 级精确访问。
   这正是 M1 仓库 HOLA 式设计族验证过的"压缩状态 + 精确召回"混合：
   液态状态管记忆（O(1)、跨窗），原始嵌入管内容匹配

**注意**：混合读出的原始嵌入并接只用于**读出**（prefill 时在显存中），
O(1) 携带状态仍是纯液态——流式/端侧的内存主张不变。

## 8. 读出机制定型：mean-pool 选项匹配（2026-09-20）

A100 诊断（HANDOFF §2b）锁定：信号损失在读出对齐，线性头天花板
1.0/1.0/1.0。本仓的变体对比（联合合成基准，600 步 tiny）：

| 读出变体 | dept | sev | urgent |
|---|---|---|---|
| 每类线性头（共享 score_proj 基线） | 0.547 | 0.742 | 1.0 |
| logsumexp 选项匹配（旧） | 0.730 | 0.922 | 1.0 |
| max-pool 选项匹配 | 0.453 | 0.609 | 1.0 |
| **mean-pool 选项匹配（现用）** | **0.977** | **0.973** | **1.0** |

**机制解释**：峰选择（logsumexp/max）被干扰短语制造的伪峰欺骗；
均匀 mean-pool 与线性头天花板的"均匀位置混合"同构，同时保留
选项式（schema 有界）打分。概率头同样从 logsumexp 改为 mean-pool
（default 配置下 urgent 从塌缩到基础率 0.54 → 0.992）。

**default 配置（d256/4L，4.53M）联合训练 600 步实测**：
dept 1.000 / sev 1.000 / urgent 0.992，loss 3.5→1.9。

## 9. v1.1 核心修正（2026-12）

### 9.1 旧 port 的问题

`liquid_core.py`（v1）的 `_scan_static_chunked` 只回传 `h_last`，然后在
`h_blend` 里把 `h_last (B,P,S,d)` 广播到所有位置。也就是说，`y_t` 不是
第 t 步的液态状态，而是「最终状态 + 每 token 的门控」。M1 的
`MTLNNLayerV2` 保留的是完整的 `H (B,T,P,S,d)`；v1 port 在这一点上偏离了
参考实现，会直接削弱读出的表徵能力（也是 banking77 上液态核远低于 GRU
的一个候选原因）。

### 9.2 v2 的 scan

`mt_flash/liquid_core_v2.py` 回传完整轨迹：

```
H_j = exp(cl_j) * h_in + Σ_{k≤j} exp(cl_j - cl_k) * (1-d_k) * A_k
cl_j = Σ_{i≤j} log(d_i)
```

其中 `cl_j - cl_k ≤ 0`（当 k≤j），所以指数项不会溢出；即使 decay 的
连乘下溢，这个形式仍然稳定。`scan_mode="chunked"` 是默认值，
`scan_mode="sequential"` 保留为参考实现，两者的测试锁定等价性。

- 支持任意 `pad_mask`：pad 位置 `decay=1`、`input=0`，状态原样穿过；
- 支持 `selective_decay=True`：`d_t` 逐 token 变化，同一个 chunked scan
  不需要单独的慢路径；
- `h_prev` 可跨 chunk 传递，因此 `encode_stream` 的流式语义与 full
  forward 在相同前缀上逐位一致（float32 容差内）。

### 9.3 现代 trunk

- 每个 block 外接 pre-norm residual：`x = x + blk(norm(x))`；
- `RMSNorm`（可切回 LayerNorm）；
- 可选 SwiGLU FFN（逐 token，不做序列混合）；
- block 输出门改成 M1 的 per-proto `W_gate`（从 `u` 计算），而不是单个
  共享线性门；
- scale blend 改成 M1 的 `softmax(blend) * sigmoid(kappa(u))` 后归一化。

这些都不引入 cross-token attention；O(1) 状态契约不变。

### 9.4 流式读出

`mt_flash/streaming.py` 的 `StreamingSession` 把每个 chunk 的 `y` 吃掉：

- `mean`：维护 `Σy` 与 `count`；
- `attention`：每个问题维护 online-softmax 的 `(m, l, acc)`；
- `h_prev`：每个 block 的固定形状状态。

因此总推理记忆体是 `O(chunk + questions·rd + Σ h)`，与总 token 数无关。
`bidirectional=True` 不能流式（需要未来 token）；流式 checkpoint 用
`bidirectional=False`。

### 9.5 ring attention 的边界

纯 O 系列没有 attention，ring attention 无处可用。M 系列的局部滑动
注意力可以用 ring attention 扩大局部窗口（例如 128K→512K/1M），但它
只影响近程符号召回精度，不影响「千万级长程」——长程由液态状态通道
承载。详见 `docs/LONG_CONTEXT.md`。

### 9.6 测试契约

- `test_per_token_output_is_causal`：改最后一个 token 不影响前面位置；
- `test_chunked_scan_matches_full_forward`：chunked streaming == full；
- `test_streaming_mean_matches_full_decide`：流式均值 == 全量决策；
- `test_streaming_attention_matches_full_decide`：online-softmax == 全量；
- `test_streaming_state_size_is_flat`：state_bytes 不随 chunk 数增长；
- `test_checkpoint_roundtrip`：self-describing checkpoint 可重载。
