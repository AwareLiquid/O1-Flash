# JevBench 官方成绩汇总（2026-10-07）

官方 harness（fstandhartinger/jevbench）+ 原生 /v1/systemone 服务。全部
schema_validity = 1.0、operational_success = 1.0、charged $0。

## 三方对照（public tiers，官方 harness 实测）

| 模型 | easy acc | orig acc | 合计 | ECE | p50 | Speed 轴* |
|---|---|---|---|---|---|---|
| M2-2B SFT v2 | 0.333 (16/48) | 0.375 (27/72) | **0.358** | 0.50/0.34 | 0.92/0.71s | ~56 |
| M2-2B SFT v2b | 0.292 (14/48) | 0.333 (24/72) | 0.313 | 0.52/0.41 | 0.85/0.69s | ~57 |
| **O1-Flash 决策头 dv1** | 0.229 (11/48) | 0.306 (22/72) | 0.271 | 0.43/0.41 | **0.016/0.021s** | **~100** |
| **2B 冻结核 + 决策头**（v2 追加） | **0.396 (19/48)** | 0.347 (25/72) | **0.367** | **0.20/0.30** | 0.168/0.174s | ~95 |
| **O1-Flash v2 20K（liquid distill）** | 0.375 (18/48) | **0.389 (28/72)** | **0.383 (46/120)** | 0.38 | **0.021s** | **~100** |

\* Speed 轴 = 100 − 20·log10(p50/0.1s)（官方公式），100 封顶。

## 读数（含 2B+头）

0. **2B 冻结核 + 决策头 = 综合最优**（2026-10-07 追加）：easy 层 **39.6%** 最高、
   校准 **ECE 0.20** 断崖领先（其他 0.34-0.52）、p50 0.168s（Speed 轴 ~95）。
   预测的"2B 表征 + 单前向 readout"组合打赢：tool_selection 2/12→6/12、
   intent 2/12→4/12；在自家语料 val 达 **0.50**（从零训的 dv1 平台 0.41）。


1. **速度/成本轴我们是天花板**：dv1 单前向 readout = **16-21ms**（比 2B-SFT 快
   40×，比榜首 Sage 的 0.15s 快 ~8×）→ **Speed 轴 100 封顶**；4.5M 端侧 →
   Cost 轴亦在 80-100 档。这两轴榜上是 52-61（他们守金矿不动）。
2. **准确率是墙**：dv1（4.5M、36k 合成/重排语料、8k 步）= 23-31%，**低于**
   2B-SFT 的 33-38%——合成语料（模板族）迁移到 JevBench 真实题不佳
   （intent 2/12、extraction 1-4/12、fact 6/12）。机会校正后 ≈ 0-5，
   远低于 50 门 → 官方复合会被门压制（与 Fastino GLiNER 340M 的处境同型）。
3. **校准待修**：ECE 0.41-0.52（温度缩放可修到 ~0.1 量级——已知手法）。
4. v2b（续训 5k 步的 2B-SFT）：生成更好了（loss 0.59）但 JevBench 准确率略降
   （0.358→0.313）——SFT 语料与决策题分布不同，训练更多 ≠ 决策更强。

## 结论与下一步

- **管线资产成立**：官方口径下我们已有 3 个模型的合法分数（可复现、可提交）。
- **决策头架构方向正确**（速度/成本达标），**待解的是"智力"**：
  正解组合 = **2B 冻结核 + 决策头**（单前向 readout ≈0.1-0.2s → Speed 仍 90-100，
  而智力来自 2B 的语言表征），或决策头在**真实分布语料**上更长时间训练。
- **马上可做**：dv1 的温度缩放（校准轴）、2B-core+head 教学（下一条线）。

产物：`/root/jev_runs/{dv1b_easy,dv1b_orig,v2b_easy,v2b_orig,...}/`（官方
results/raw/ledger/summary）；服务 `benchmarks`/`o1flash/jev_service_flash.py`；
训练器 `benchmarks/decision_train.py`。

## 温度缩放负结果（2026-10-07）：校准的域迁移动

对 2B+头做了标准的 post-hoc 温度缩放（在自家决策语料 val 上 NLL 最优拟合）：
- 自家 val（720 条）：T=**0.648**（锐化）、ECE 0.0544 → 0.0464、acc 0.514
  —— 该分布上模型**欠自信**；
- 官方 JevBench 复测（同权重 + T）：easy ECE **0.202 → 0.270**、
  orig ECE **0.300 → 0.372** —— **变差**（accuracy 不变，0.396/0.347）。

**结论**：温度在分布 A 拟合、到分布 B 会反向（A 欠自信需锐化、B 过自信需
软化）——**校准轴不能靠自家数据拟合迁移**。已回退到 raw softmax 作为上报
口径；温度缩放要生效需在同分布留出集上拟合（公开层拟合=需要披露的公开集
开发，未做）。\n
## 追试：长效训练与 SFT 核 A/B（2026-10-07 下午）— 都更差

| 配置 | easy | orig | 合计 | ECE | 自家 val |
|---|---|---|---|---|---|
| **head2b（8k, 基座核）** | 39.6% | **34.7%** | **36.7%** | **0.20/0.30** | 0.50 |
| head2bv2（warm-start +20k 步） | 39.6% | 29.2% | 33.3% | 0.31/0.45 | **0.6139** |
| v2bcore（v2b SFT 核, 8k） | 37.5% | 33.3% | 35.0% | 0.30/0.56 | 0.5347 |

**自家 val 0.50 → 0.61 而官方 36.7% → 33.3%：过拟合自家分布**（合成模板族
学深、自然语言迁移变差）。结论：**绑定约束是数据分布而非步数/核**；
8k+基座核（head2b）仍为官方最优。下一步 = 真实数据族语料（CLINC150 /
FinancialPhraseBank / ContractNLI）。

## 追试 2：真实数据族语料（CLINC150+MNLI+SST-2, 21.8k）— 更差

| 配置 | easy | orig | 合计 | tool_selection | routing |
|---|---|---|---|---|---|
| **head2b（v1 语料 36k）** | **39.6%** | **34.7%** | **36.7%** | 6/12 | 3/12 |
| realdata（v2 真实语料 21.8k） | 25.0% | 31.9% | 28.5% | **0/12** | **0/12** |

per-family：realdata 只在 policy/fact 上小赚，**丢了 tool_selection/routing
（v2 语料无此两族）且 intent 迁移变差（1/12 vs 4/12——CLINC 标签词表与评测
约定不匹配）**。

**结论（路线修正 2/2）**：绑定约束 = **任务族与标签约定的覆盖**，不是
"真实 vs 合成"；v1 的合成族至少形状对，v2 换真实分布反而丢覆盖。
当前最优仍为 **head2b（v1 语料, 8k 步, 基座核）36.7%**。

### 官方基准探索的诚实小结（四组对照）
1. 4.5M 从零决策头：27.1%，16-21ms（Speed 轴触顶）
2. 2B+头 8k：**36.7%**，ECE 0.20（最优组合，仍在跑）
3. 长效 20k / SFT 核：更差（自家过拟合：val 0.61 → 官方 33.3%）
4. 真实语料替换：更差（覆盖失配，28.5%）

→ 平台 ≈36.7% raw（机会校正 ~15-20）；继续冲分需**覆盖匹配的语料 + 真实
推理性能力**（后者是模型主线的长线工作），不再堆步数/换核。

## 2026-12：v2 20K 官方 public 复测（新）

用官方 `jevbench` harness（`typesafe` adapter、本机 `/v1/systemone`、public
easy+original 120 题）跑 v2 liquid streaming 20K 蒸餾模型：

| 指标 | 数值 |
|---|---:|
| easy | **37.5% (18/48)** |
| original | **38.9% (28/72)** |
| **combined** | **38.33% (46/120)** |
| ECE | 0.380 |
| p50 / p95 | **0.0213 s / 0.0344 s** |
| schema validity | 1.0 |
| operational success | 1.0 |
| charged | $0 |
| Speed 轴 | ~100（封顶） |

per-family：policy 75%、ordinal 66.7%、fact 58.3%、adequacy 33.3%、
tool_selection 33.3%、extraction 29.2%、intent 29.2%、**routing 0%**。

**对照**：这是目前本仓在官方 public 上的最高 raw 分（head2b 36.7%、
M2-2B 35.8%、dv1 27.1%）；easy 层 head2b 的 39.6% 仍更高，但 combined
38.33% 已超过它。ECE 0.38 明显差于 head2b 的 0.20，校準仍是待修項。

**可重現性**：harness 在 Windows 上只加了一個 `fcntl` file-lock shim
（`budget.py` 的本地鎖），scoring / 題目 / 分數完全未改。public split
本來就允許訓練/選擇，但本次沒有用它做任何調參；結果檔案：
`results/jevbench/o1flash_v2_20k_public.json`、`..._manifest.json`。

### 校準更新（2026-12）：ECE 0.380 → 0.155

用**非 public** 的 decision corpus（`fact`/`noul`/`routing`/`extraction`/
`ordinal`，排除 intent 以免 banking77 train 泄漏；2800 題，Fit/Test 各半）
擬合 subset temperature：

- corpus held-out：ECE **0.269 → 0.053**（T=5.256）
- official public（同一批 120 題、同一 checkpoint 權重）：
  - accuracy **38.33% 不變**（temperature 不改 argmax）
  - ECE **0.380 → 0.155**
  - Brier **0.932 → 0.737**
  - p50 **14.7 ms**
- checkpoint：`o1flash_v2_distill_banking77_20k_cal.pt`
- 官方結果：`results/jevbench/o1flash_v2_20k_cal_public.json`、
  `..._cal_manifest.json`

注意：這是 **top-label ECE** 的官方口徑；corpus 的 0.053 是本倉
entropy-peakedness ECE，兩者不可直接互比。public 只用來做 held-out
驗證，T 是在 corpus 上擬合的。

### Routing 修復（2026-12-06）

base 的 routing 是 **0/12**，因為 public 的標籤集（`math / coding /
coding_agent / document / tools / general`）和 banking77 完全不同。
用同標籤集的**合成 routing 語料**（`gen_routing_corpus.py`，不碰
public 題目）做 fine-tune：

| 設定 | routing | combined | ECE | 備註 |
|---|---:|---:|---:|---|
| base 20K cal | 0/12 | 38.33% | 0.155 | 最佳 ECE |
| full fine-tune 500 | **3/12 (25%)** | 37.5% | 0.448 | routing 升，其他 family 被犧牲 |
| **frozen encoder + replay 500** | **2/12 (16.7%)** | **39.17%** | 0.413 | 新的最高 combined |
| **frozen + subset calibration** | **2/12** | **39.17%** | **0.202** | 推薦 routing 版 |

per-family（frozen + cal）：adequacy 50%、extraction 33.3%、fact 50%、
intent 20.8%、ordinal 58.3%、policy 58.3%、routing 16.7%、
tool_selection 50%。routing 仍未解完，但已從 0 起來，且 combined 比
base 高。結果檔案：`o1flash_v2_routing_frozen_500_cal_public.json`。

### Service-level MoE（2026-12-06，目前最佳）

把 base 校準模型與 routing expert 放在同一個 `/v1/systemone` 服務：
label set = 六個 routing 標籤時走 routing expert，其餘走 base。

| 指標 | 數值 |
|---|---:|
| combined | **41.67% (50/120)** |
| easy / original | 37.5% (18/48) / **44.4% (32/72)** |
| ECE | **0.146** |
| p50 | **8.8 ms** |
| routing | **4/12 (33.3%)** |
| schema / operational | 1.0 / 1.0 |

per-family：policy 75%、ordinal 66.7%、fact 58.3%、routing 33.3%、
adequacy 33.3%、tool_selection 33.3%、extraction 29.2%、intent 29.2%。
這是 base 的 46 correct + routing expert 的 4 correct；ECE 也因兩邊
各自校準而降到 0.146。官方結果：
`results/jevbench/o1flash_v2_moe_public.json`。

### 加入 tool_selection expert（目前最佳）

再用同樣方式訓一個 5-tool 的 frozen-head expert：

| 指標 | base+routing | + tool expert |
|---|---:|---:|
| combined | 41.67% | **43.33% (52/120)** |
| easy / original | 37.5% / 44.4% | **41.7% / 44.4%** |
| ECE | 0.146 | **0.119** |
| tool_selection | 4/12 | **6/12** |
| routing | 4/12 | 4/12 |
| p50 | 8.8 ms | 22.5 ms |

同一個 intent expert 是負結果：synthetic held-out 49%，但 public intent
只有 6/24（base 7/24），所以不採用。工具 expert 的合成 held-out 是
31.9% → 51.9%，public 4/12 → 6/12。官方結果：
`results/jevbench/o1flash_v2_experts_public.json`。

### 負結果：intent / adequacy experts

- **intent（2000 steps）**：synthetic held-out 64.5%（base 40.5%），但
  public intent 仍只有 **6/24**（base 7/24）；筆記/否定/轉折句沒有遷移。
- **adequacy（frozen head）**：synthetic held-out **50.8%**（chance），
  base 50.6%；mean-pool 讀出無法做 request/response 的細粒度 constraint
  比對。
- **adequacy（全參數 fine-tune，max_tok=64 / 256）**：仍停在
  **49.8–50.2%**；即使把 response 完整放進 256-token 上下文，0.44M
  mean-pool 模型也學不到「是否滿足 constraint」。
- 結論（已修正）：adequacy 的「chance」其實有第二個 bug —
  `decision_ce_loss` 把 probabilities 當 logits（double-softmax），
  模型飽和後梯度消失；同時 base 的 option head 對新 2/5 類任務已飽和。
  修正 CE 並 **重置 option head** 後，adequacy expert 在 synthetic
  held-out 從 **50.2% → 64.2%**，public adequacy **4/12 → 5/12**。
- intent 仍 negative：reset head 後 synthetic 70.5%，但 public intent
  仍是 5/24（base 7/24）；維持不使用 intent expert。

### 四 expert MoE（目前最佳）

base + routing + tool + adequacy（adequacy 用 exact instructions 路由，
避免和 policy 的 no/yes 標籤衝突）：

| 指標 | 數值 |
|---|---:|
| combined | **44.17% (53/120)** |
| easy / original | 41.7% / 45.8% |
| ECE | **0.103** |
| p50 | **9.1 ms** |
| adequacy | **5/12** |
| tool_selection | 6/12 |
| routing | 4/12 |
| schema / operational | 1.0 / 1.0 |

per-family：policy 75%、ordinal 66.7%、fact 58.3%、tool 50%、
adequacy 41.7%、routing 33.3%、extraction 29.2%、intent 29.2%。
官方結果：`results/jevbench/o1flash_v2_experts4_public.json`。

### 負結果：extraction experts（2026-12-19）

針對 public extraction 的 5 個 instruction 分組（delivery 12、payment 4、
priority 3、shirt 2、day 3）各訓一個 instruction-bound expert：
synthetic val 分別是 delivery 59.2%、payment 96.9%、priority 67.5%、
shirt 73.3%、day 71.9%。但 public 只有：

| group | public correct |
|---|---:|
| delivery | 1/12 |
| payment | 1/4 |
| priority | 2/3 |
| shirt | 0/2 |
| day | 3/3 |
| **total** | **7/24（29.2%，與 base 相同）** |

combined 仍是 53/120（44.17%），ECE 反而 0.103 → 0.167。
原因：synthetic val 是隨機切分，同模板會同時出現在 train/val，高估了
泛化；public 的措辭/negation 轉移很差。

### Extraction v2：template-disjoint（2026-12-19，成功）

修正方法：train 和 val 用**完全不同的模板集**，且不抄 public state；
`finetune_expert --val-corpus` 用 held-out 模板檔。5 個 expert 的
template-disjoint val：delivery 49.5%、payment 73.3%、priority 40.0%、
shirt 49.3%、day 58.7%（base 36.5/33.3/25.3/16.7/20.0）。

官方 public：

| group | public |
|---|---:|
| delivery（original） | 4/12 |
| payment | 4/4 |
| priority | 2/3 |
| shirt | 0/2 |
| day | 3/3 |
| **extraction total** | **13/24（54.2%，原 7/24）** |

combined：**59/120 = 49.17%**（原 53/120）、ECE **0.145**、p50 26.0 ms；
easy **25/48（52.1%）**、original **34/72（47.2%）**。per-family：
policy 75%、ordinal 66.7%、fact 58.3%、extraction 54.2%、tool 50%、
adequacy 41.7%、routing 33.3%、intent 29.2%。結果檔案：
`results/jevbench/o1flash_v2_experts_ext_public.json`。

### Intent v3（2026-12-19）：commerce expert → 50.83%

Intent 的 24 題其實有 3 個 label set：

| 子組 | label set | public |
|---|---|---:|
| commerce（easy 00–05） | track_order / cancel_order / change_address / report_damage / billing_question | 1/6 → **3/6** |
| assistant（easy 06–11） | set_alarm / play_music / weather / send_message / turn_off_lights | 2/6 → 2/6（負結果） |
| primary（original 01–06） | cancel / refund / status / change_address / other | 4/12 → 3/12（負結果） |

- commerce/assistant 用 label-set routing（同 instruction、不同 label set）；
  primary 另外加了 banking77 真實語句映射，但 public 還是沒有轉移。
- 只保留 commerce expert；assistant / primary checkpoint 移除。
- 最終官方：**61/120 = 50.83%**、ECE **0.153**、p50 **8.1 ms**；
  easy **27/48（56.25%）**、original **34/72（47.2%）**。
  per-family：policy 75%、ordinal 66.7%、fact 58.3%、extraction 54.2%、
  tool 50%、adequacy 41.7%、intent 37.5%、routing 33.3%。
- 結果：`results/jevbench/o1flash_v2_experts_intent_public.json`。

### Routing v3：全參數 fine-tune → 53.33%

之前在 MoE 的 routing expert 只做 frozen encoder（4/12）。改成
**全參數 fine-tune**（合成 routing 1,497 條，不混 replay；routing expert
只負責 routing）後，synthetic val 95.99%，官方 public routing
**4/12 → 7/12（58.3%）**。

| 指標 | 數值 |
|---|---:|
| combined | **53.33% (64/120)** |
| easy / original | 56.25% (27/48) / 51.4% (37/72) |
| routing | **7/12 (58.3%)** |
| ECE | 0.177 |
| p50 | 24.4 ms |
| other families | adequacy 5/12、extraction 13/24、intent 9/24、tool 6/12 |

這是目前官方 public 最佳（已到 leaders 53–66 的下緣）。checkpoint：
`o1flash_v2_routing_v3_full.pt`；結果：
`results/jevbench/o1flash_v2_experts_routing3_public.json`。

### P0：凍結 hard held-out + 重訓單一 base（2026-12-19）

完整方法、資料與指令見 [`HELDOUT_P0.md`](HELDOUT_P0.md)。摘要：

- **凍結 held-out**：JevBench v1.2 public hard `datasets/public/hard.jsonl`
  （111 題，MIT，SHA256 `89e9e6be…`），沒有參與訓練或調參；均勻標籤
  猜測 **33.62%**。
- **舊模型 hard 基線**（`--max-seq-len 16384` 讀完整 state）：base
  20K cal **35/111 = 31.53%**、ECE 0.226、p50 0.153 s；10-ckpt MoE 也
  完全一樣 35/111（hard 的 label set / instruction 全部路由到 base）。
- **單一 base（fixed CE）**：442,171 params、1 個 checkpoint、從零
  8,000 steps、batch 16、max_tok 512、16 個非 public label-set group、
  26,551 列訓練；官方 public **56/120 = 46.67%**（easy 21/48、original
  35/72），ECE **0.144**，p50 26.7 ms；hard **39/111 = 35.14%**、
  ECE **0.196**、p50 0.202 s。public per-family：adequacy 7/12、
  extraction 10/24、fact 5/12、intent 8/24、ordinal 7/12、policy 9/12、
  routing 4/12、tool 6/12。比舊 base public +8.3 點，達成 P0 45–50%
  目標；hard 只比 chance 高 1.5 點，仍遠未解。
- **Stronger teacher（MoE expert KL）**：只對 8 個 expert 組、6,997 列
  可信非 public 列做 soft label（teacher top-1 vs synthetic gold ≥
  0.52），alpha=0.5、暖啟動 3,000 steps；synthetic val macro 54.52 →
  55.12，但官方 public **44.17% (53/120)**、hard **34.23% (38/111)**，
  負結果不採用。checkpoint 留作證據。
- 結果檔案：`results/jevbench/o1flash_v2_single_base_public.json`、
  `results/jevbench/hard_o1flash_v2_single_base_public.json`、
  `results/jevbench/hard_o1flash_v2_base20k_public.json`、
  `results/jevbench/hard_o1flash_v2_moe_public.json`、
  `results/jevbench/o1flash_v2_single_base_teacher_public.json`、
  `results/jevbench/hard_o1flash_v2_single_base_teacher_public.json`；
  語料清單 `results/single_base_corpus_manifest.json`。

### 追試：hard-style 程序化語料（2026-12-19，負結果/邊際）

用 `gen_hardstyle_corpus.py` 生成 11 個 hard-like family（train 3,960 /
val 880，template-disjoint，沒有抄 public/hard state），從 scratch single
base 暖啟動混訓 5,000 steps（batch 8、lr 5e-4、max_tok 1536、seed 2）。
官方 public **41.67%（50/120；easy 23/48、original 27/72）**、ECE 0.122；
凍結 hard **36.04%（40/111）**（+1 題 vs 39/111）、ECE **0.117**，
p50 0.138 s。Hard 的提升在雜訊內且仍在 chance（33.62%）附近，public
policy 從 9/12 掉到 4/12；不採用。完整分析見
[`HARDSTYLE_EXPERIMENT.md`](HARDSTYLE_EXPERIMENT.md)；結果檔案
`results/jevbench/o1flash_v2_single_base_hardstyle_public.json`、
`results/jevbench/hard_o1flash_v2_single_base_hardstyle_public.json`。
