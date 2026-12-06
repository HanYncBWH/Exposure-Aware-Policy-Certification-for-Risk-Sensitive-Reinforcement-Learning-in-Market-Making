# ABIDES-FKMM 回測稽核、會計口徑與輸出邊界

本文件說明目前 ABIDES-FKMM 的模型無關回測路徑、交易事件、action 映射、會計公式、識別碼與實驗輸出邊界。它描述的是程式中的資料契約；不把任何特定強化學習方法的訓練狀態當成市場模擬器原生資料。

## 本次修正與優化

本次工作集中在讓每個決策、撮合事件與終端結果可以沿同一條資料鏈稽核：

- order book 為每個原生 exchange event 加上單調序號、exchange time 與實際 order-book mutation 前後的 hash，並保留 counterparty、order ID 和 liquidity role。
- resting order 的成交角色為 maker，incoming order 的成交角色為 taker；submit、cancel 與 unfilled 本身不冒充成交角色。
- agent 將 policy submission 的 `submit` 與 exchange 回覆的 `accepted` 分成兩筆 append-only event，並另外記錄 fill、cancel、partial cancel、unfilled 與 terminal expiry；各 event 保留對應 decision 的 action provenance。
- partial fill 後再 cancel 不再覆蓋已成交數量；每張 order 都檢查 requested、active、executed、cancelled、unfilled 與 expired 數量守恆。
- taker fee 只套用到 taker 成交 notional，maker rebate 只套用到 maker 成交 notional，兩者不會在同一成交上重複套用。
- action 1 改成取消既有掛單後依 inventory 方向送出市價減倉單，不會在同一步重新掛 bid/ask。
- 一般 quote action 會依 inventory limit 與未成交掛單曝險裁切兩側數量，並將裁切原因記為 environment mapping override。
- horizon 終點先用 `close_resting_orders_at_terminal()` 將本地仍 active 的掛單記為 `terminal_expire`，再執行一次性的 terminal accounting；前者關閉 order lifecycle，後者把殘餘 inventory 依 touch price 納入公平終值，兩者都不假稱已多跑一個 exchange step。
- policy tensor、投影 action、environment executable action 與 ledger action 分層保存；缺少模型端資料時保留 unavailable，不反推或捏造。
- scenario seed、實際 simulator seed、run／execution ID、state hash、action mapping FK，以及僅在真實 actor tensor 存在時建立的 tensor FK，共同形成跨檔案連結。
- caller 的 background config 與 Gym runtime defaults 會先合併成 effective settings；scenario hash 記錄的是 reset 實際傳入 `build_config` 的值，不再記錄一份會被 parent runtime 覆寫的 requested 值。
- recorder 拒絕 NaN／Inf，並檢查 inventory、cashflow、fill quantity 與 action mapping 的基本閉環。
- 直接使用 Gym 的回測路徑不再強制依賴 Ray；只有實際使用分散式註冊時才需要 Ray。
- `rmsc03` 對目前未隨套件提供的 POV execution agent 採預設停用；若明確啟用但 runtime 未提供該 agent，會以清楚錯誤停止，不再在 import 階段失敗。
- latency seed 改用明確的 unsigned seed 範圍後再轉成 Python integer，避免新版 NumPy 對 (2^{32}) 上界的型別錯誤。

## 單一回測的資料流程

一個 episode 的可稽核順序是：

```text
scenario seed
→ ABIDES initial state
→ policy observation/input
→ raw model output（若 model 提供）
→ discretization / projection（若 adapter 提供）
→ environment executable action
→ submit / accepted / cancel / fill / partial fill / unfilled
→ inventory、exchange cash 與 order book
→ fee、rebate 與 fair reward accounting
→ next observation
→ terminal_expire（明確關閉 horizon 終點的 resting orders）
→ terminal accounting（horizon 終點且只執行一次）
→ terminal outcome 與 run metrics
```

selector、critic、optimizer 與 replay 不在這條 ABIDES 原生執行鏈內。它們只能由實際進行該實驗的外部 provider 提供。

## Action schema 與環境映射

預設離散 action 幾何如下；level 是相對於 best ask／best bid 的 tick 距離，並再乘上 `quote_participation_scale`：

| Action | Ask level | Bid level | 執行語意 |
|---:|---:|---:|---|
| 0 | 1 | 1 | 對稱 maker quote |
| 1 | — | — | cancel-all 後依 inventory 方向送出市價減倉單 |
| 2 | 2 | 2 | 對稱 maker quote |
| 3 | 3 | 3 | 對稱 maker quote |
| 4 | 0 | 2 | ask 較積極、bid 較保守 |
| 5 | 2 | 0 | ask 較保守、bid 較積極 |
| 6 | 1 | 4 | ask 較近、bid 較遠 |
| 7 | 4 | 1 | ask 較遠、bid 較近 |
| 8 | 5 | 5 | 較寬的對稱 maker quote |

對非 action 1 的 action，quote price 為：

\[
p^{ask}=\operatorname{round}
\left(bestAsk+\ell_{ask}\,q_s\,tick\right),
\]

\[
p^{bid}=\operatorname{round}
\left(bestBid-\ell_{bid}\,q_s\,tick\right),
\]

其中 \(q_s\) 是 `quote_participation_scale`。若 rounding 後出現 \(p^{bid}\ge p^{ask}\)，環境會以 mid 附近至少一個 tick 的間距重新投影，避免自交叉 quote。

若 \(I\) 是目前 inventory、\(L\) 是 inventory limit、\(O_b,O_s\) 是尚未成交的買／賣掛單量，兩側可送量為：

\[
C_b=\max(0,L-I-O_b),\qquad
C_s=\max(0,L+I-O_s).
\]

實際 submit quantity 是目標 order size 與對應 capacity 的較小值。若發生裁切或 order size 為零，`mapping_override` 必須為真並記錄原因。

若同一 decision 同時產生 cancel-all 與後續 quote／market sub-actions，必須先完成所有 capacity projection，再把同一個最終 `action_mapping_fk` 寫入每個 sub-action；不允許 cancel event 保留裁切前 FK。

### Action ID 不可混為一談

完整 action chain 是：

```text
requested action
→ discretized action
→ projected action
→ environment executable action
→ ledger action
```

- mapping 沒有覆寫時，projected、executable 與 ledger action 應一致。
- mapping 有覆寫時，ledger 必須對齊覆寫後的 executable action，並保存 override reason。
- raw tensor 不等於 action ID；只有 adapter 宣告投影規則後，兩者才能建立可驗算的 FK。
- action 1 share 是決策分布，不等於 taker fill share。action 1 在 inventory 為零時可能沒有 fill，市價單也可能 partial fill／unfilled；terminal accounting 亦可能產生 taker 類型的 closeout record，但它不是 policy action 1。

## Order event 生命週期

agent 對每張訂單維護以下守恆：

\[
Q_{requested}
=Q_{active}+Q_{executed}+Q_{cancelled}+Q_{unfilled}+Q_{expired}.
\]

主要事件為：

- `submit`：policy 已把 order 交給 ABIDES agent；這是 submission intent，來源為 `policy_submission`，尚不代表 exchange 接受，也沒有成交 role。
- `accepted`：exchange 已接受剩餘 limit quantity 並放入 resting book；remaining quantity 不因 acceptance 改變，沒有成交 role。這筆原生 exchange event 具有 exchange sequence、time 與 pre／post order-book hash。
- `fill`：保存此次 fill quantity、fill price、remaining quantity 與 maker／taker role。若 remaining quantity 大於零，代表該張 order 目前是 partial fill。
- `cancel`：取消剩餘 active quantity；不覆蓋先前 executed quantity。
- `partial_cancel`：只取消部分 active quantity。
- `unfilled`：incoming order 未成交的殘量已離開 active state。
- `terminal_expire`：`close_resting_orders_at_terminal()` 在 evaluation horizon 把仍 active 的本地 working quantity 移入 `expired_qty`，event source 為 `terminal_boundary`。它不改變 inventory 或 cash，也不是 exchange cancellation。
- `terminal_liquidation`：horizon 終點的帳務 closeout record；不是額外一次 order-book matching。

每筆 event 至少可連結 run、decision、order、action mapping 與 policy signature。fill 另外保存 signed quantity、價格、counterparty 與 liquidity role。只有 fill 類事件可以具有 maker／taker 成交角色。

### 原生 order-book hash

exchange 以實際 resting book 建立 deterministic SHA-256；payload 保留 bid／ask price-level 順序以及各 visible／hidden queue 的 FIFO 順序，排除 Python object identity 與純 logging 欄位。accepted、fill、cancel、partial cancel、modify、replace 與 market-order residual 等原生事件保存 mutation 前後的 hash：

- 真正改變 resting book 的事件，pre／post hash 應反映該變化。
- 沒有改變 book 的 market-order residual，其 pre／post hash 應相同。
- 同一 match 的 maker 與 taker execution notification 必須共享 exchange sequence 與相同的 pre／post hash。
- `submit` 是 policy submission，`terminal_expire` 是 evaluation-boundary closure，兩者不是原生 book mutation，所以不得捏造 native order-book hash。

## 成交與 fair accounting

令第 \(j\) 筆 fill 的 signed quantity 為 \(q_j\)：buy 為正，sell 為負；成交價為 \(p_j\)。exchange cashflow 為：

\[
\Delta C_{exchange}=-\sum_j q_jp_j.
\]

inventory 變化必須滿足：

\[
\Delta I=\sum_j q_j.
\]

角色別 notional 與費率為：

\[
N_T=\sum_{j\in taker}|q_j|p_j,
\qquad
N_M=\sum_{j\in maker}|q_j|p_j,
\]

\[
Fee=r_TN_T,
\qquad
Rebate=r_MN_M,
\qquad
NetCost=Fee-Rebate.
\]

環境預設 \(r_T=1.0\times10^{-6}\)（0.010 bp）、\(r_M=1.6\times10^{-5}\)（0.160 bp）；兩個參數可以由 constructor 明確設定。論文與輸出必須記錄實際使用的值，不應只引用預設值。

令 \(M_t=C_t+I_tm_t\) 為未扣交易成本的 marked-to-market value，單步 reward 為：

\[
r_t=(M_{t+1}-M_t)-NetCost_t.
\]

因此累積 fair marked-to-market value 是：

\[
M_t^{fair}=M_t-\sum_{k\le t}NetCost_k.
\]

taker execution shortfall 以成交價相對前一個 mid 計算並保存為診斷欄位。它已透過 fill price 反映在 cash 與 MTM 中，所以單步 reward 不再額外扣一次 shortfall。

### 為何不能直接沿用原始 SPERL 實驗的 raw PnL

這不是 SPERL 的均值－變異或 subgame-perfect 機制本身失效，而是 terminal statistic 的市場口徑不同。ABIDES-FKMM 的結果由 event-driven order book 產生，包含 maker／taker 角色、partial fill、market residual、角色專屬 fee／rebate、逐步 inventory mark 與固定 horizon 的 terminal closeout。若直接把另一個環境的 raw reward／raw PnL 當成 ABIDES terminal PnL，至少會有下列不一致：

- exchange cashflow、MTM 與 transaction cost 可能被混成同一欄，無法逐 fill 重算；
- taker fee 與 maker rebate 無法依真實成交角色互斥套用；
- action 1 的實際 partial／unfilled 結果可能被誤當成一定完成清倉；
- terminal touch-price shortfall 可能遺漏，或因已反映在成交價後又被重扣；
- objective variance 可能取到不同 statistic 的 variance，造成 (F+G) 或 mean-variance 報表雖有數字、口徑卻不閉合。

因此目前先由 ledger 重算 fair terminal PnL，再把該 terminal statistic 交給 SPERL 的正式 objective／variance 計算。這個修正更換的是 ABIDES observation-to-outcome measurement，不是任意改寫 SPERL 的 equilibrium recursion。實驗整合層另外強制 selector 選的是 candidate policy、test stage 不更新 actor／critic／optimizer／replay／selector、缺少 formal variance 或 residual 時保持 unavailable，以及 raw tensor／projected action／executed ledger action 分層保存；這些都是防止實驗 wiring mismatch，不應在論文中描述為新的 SPERL 理論。

## Terminal accounting

horizon 終點若仍有 inventory \(I\)：

- \(I>0\)：以 best bid 作為 sell closeout price。
- \(I<0\)：以 best ask 作為 buy closeout price。
- \(I=0\)：不需要 closeout。

令 \(q_T=-I\)、\(p_T\) 為上述 closeout price、\(m_T\) 為 terminal mid：

\[
\Delta C_T=-q_Tp_T,
\qquad
Fee_T=r_T|q_T|p_T,
\]

\[
Shortfall_T=|I|\,|m_T-p_T|,
\qquad
LiquidationCost_T=Shortfall_T+Fee_T.
\]

終端公平現金為：

\[
C_T^{fair}=C_{exchange}+\Delta C_T-Fee_T
-\sum_{t<T}NetCost_t.
\]

terminal reward update 等於此公平終值減去 closeout 前的 fair MTM，因此 spread shortfall 與 terminal fee 各只影響一次。`finalize_episode()` 以 guard 保證 terminal accounting 不重複套用。

必須區分：

- action 1 是實際送入 ABIDES 的 aggressive order，會受到真實深度、partial fill 與 unfilled 影響。
- terminal accounting 是固定 horizon 的估值／清算口徑，不會再推進 kernel 或產生額外撮合。
- terminal accounting 前，`close_resting_orders_at_terminal()` 會把每張 active order 的 remaining quantity 寫成 `terminal_expire`，更新狀態為 `terminal_expired` 或 `partially_filled_terminal_expired`，並移除 agent 本地 working order。這只封閉 evaluation ledger；kernel 已停止，因此不向 exchange 偽送 cancel，也不改寫 horizon 邊界既有的原生 order book。
- 輸出同時保留 exchange inventory 與 accounting 後 inventory，避免把帳務歸零誤認為 order book 已實際完成清倉。
- 一般 maker／taker action 與 fill 分布只計 `event_type=fill` 的實際 exchange 成交；terminal liquidation 另列事件數、數量、費用與 shortfall，不用它補足 taker gate。

## Seed、識別碼與跨檔案 FK

- `policy_seed`：模型訓練／初始化使用的 seed，由模型或實驗層提供；解析式策略可以沒有 learned-policy seed。
- `scenario_seed`：傳給 environment reset 的市場情境 seed。
- `actual_simulator_seed`：ABIDES runtime 最終採用的 seed；必須在 initial snapshot 與 trace 中保存。
- `unit_id`：依 method、gamma、policy seed、policy signature 與 horizon 建立的穩定 evaluation-unit 識別；不同 horizon 不混入同一聚合單位。
- `run_id`：依 unit、scenario seed、episode index 與 horizon 建立；即使其餘欄位相同，h30 與 h60 也不得共用 run identity。
- `execution_id`：再納入 scenario settings 與 runtime settings，防止不同市場設定共用同一 execution identity。

canonical JSON 使用排序 key 與固定分隔符後計算 SHA-256。主要連結包含：

- initial／terminal state hash；
- scenario setting 與 runtime setting hash；
- raw tensor FK 與 tensor-action FK；這兩者只在 policy 真實提供 actor input 與 raw output 時存在；
- action mapping FK；
- event hash、step accounting hash 與 run accounting hash；
- canonical order ID 與 native order ID 對照。

相同 scenario seed 不代表不同 policy 會有相同完整 path；policy action 會改變後續 order book。只有 settings 與初始市場初始化完全相同時，才應要求初始 state identity 一致。

`tensor_action_fk` 只有一個 canonical schema：run ID、decision index、policy signature、actor input tensor 與 raw output tensor。environment 會依此重算，recorder 不信任 caller 傳入的 FK；run 完成與 export 前還會再次檢查 action、sparse tensor row 與每筆 ledger event 的 referential integrity。resting order 在較晚 step 成交時可以指向較早 decision 的 action mapping，但不能指向其他 run 或不存在的 tensor/action。

所有 decision index、step index 與 action ID 都必須是精確整數；action ID 另外限制在 canonical 0--8。驗證不使用會把 `0.9` 截成 `0` 的寬鬆轉型，因此非整數 provenance 無法進入 hash、ledger 或 CSV。

`formal_run_accounting_hash` 在 recorder 完成時建立，exporter 邊界會從 action、step 與 event payload 再重算一次，並重新執行 terminal PnL、reward sum、MTM、liquidation component 與 run-level metrics 閉環。`test_runtime_environment.jsonl` 每個 run 記錄一筆 runtime environment configuration，並以 `runtime_environment_config_hash` 綁定 canonical runtime setting payload；不可重現的牆鐘計時不屬於 formal accounting hash，也不寫入這份環境設定產物。

## 模型無關輸出與 SPERL 邊界

### ABIDES-FKMM 可以原生提供

- 每個 step 的 observation、requested／projected／executable action 與 mapping reason；
- submit／accepted／fill／cancel／partial cancel／unfilled／terminal expiry／terminal accounting event；
- order ID、side、fill quantity／price、maker／taker role 與 cashflow；
- inventory、cash、mid、depth、fee、rebate、net cost、reward 與 terminal outcome；
- action distribution、action 1 cause、maker／taker count、quantity 與 notional；
- run-level 與 method／gamma grouping 下的模型無關統計；其中 method 與 gamma 只是外部實驗標籤；
- runtime、scenario、ledger 與 hash manifests；tensor artifact 僅在 policy 真實提供 actor tensor 時存在。

這些資料足以讓研究者逐筆檢查成交品質並自行建立分析，但本套件不定義自動交易優劣排名，也不假設 FIFO／LIFO round-trip 配對規則。

### 必須由真實 SPERL 實驗提供

- actor／critic 參數與更新紀錄；
- optimizer state／step；
- replay buffer、抽樣 transition 與 replay update；
- selector candidates、residual feasibility、objective ranking 與 selected signature；
- SPERL 的 \(F\)、\(G\)、formal objective、variance decomposition 與 target diagnostics；
- train／validation checkpoint 與 frozen-state before／after hashes。

`SperlPolicyAdapter` 只驗證一次決策是否帶有三個 raw actor outputs 與 policy signature；它不會據此重建 actor、critic、optimizer、replay 或 selector。未由真實 experiment provider 提供的欄位必須保持空值或缺席，不可用 ledger 反推。

### 既有 SPERL 輸出相容與模型無關輸出

現有 SPERL runner 仍保有原本的 train、validation、test 與 reference 輸出流程。整合層的變更限於：

- `abides_bridge_env.py` 只載入明確選定、且同時具有 `src/abides_fkmm` 與三個 vendored ABIDES package 的正式根目錄；載入後再檢查 `abides_fkmm`、`abides_core`、`abides_markets`、`abides_gym` 全部來自同一根目錄，避免混用兩套 simulator。
- market-making builder 的預設 taker fee／maker rebate 分別為 (1.0\times10^{-6}) 與 (1.6\times10^{-5})；`order_size_scale` 是中性的正式名稱，既有 quantity-scale 參數只作相容輸入，不再被描述成控制 partial fill。
- SPERL critic feature table 對 action 1 保留有限的 quote-level slots，但另有明確 `liquidation_sentinel` 與 inventory interaction；它不會被解讀成同一步重新掛出的 maker quote。
- `run_mm_trace_study.py` 的 root resolver 指向正式 ABIDES-FKMM layout，並保留既有輸出 writer、欄位與目錄契約；本次沒有把模型無關 exporter 強行取代 SPERL 原生實驗輸出。

`tools/capture_output_contract.py` 只讀取參考輸出的相對檔名及 CSV／JSON／JSONL／NPZ schema，不複製實驗數值。`ArtifactExporter.validate_complete_output()` 可以據此檢查既有 SPERL 輸出是否缺檔或 header mismatch。模型無關的 `ArtifactExporter` 則供 Fixed、Heuristic、A-S、Standard AC 或其他 policy 輸出完整 path、交易事件、maker／taker 與 action 分布。

`SperlExperimentProvider` 只能新增 experiment-owned extension；它不能覆蓋已生成的核心 ABIDES artifact。selector 不能以任意檔案注入，只能以 typed records 交付，並在輸出前驗證 residual feasible、feasible objective rank 唯一、candidate signature 唯一、唯一 selected rank-1 policy、selected／selection／selector signature 與 RecordedRun policy catalog 的連結。這些檢查可防止跨檔案矛盾，但不能單靠檔案格式證明外部訓練本身已真實執行；論文仍應保存原始訓練 log、checkpoint 與 frozen-state hash 作為實驗證據。

所有新 phase 與 provider artifact path 都套用中性命名檢查，拒絕版本式 token、資料來源暗示標籤與任何 best／worst trade ranking 路徑；這項限制不改寫既有 SPERL writer 的數值與欄位契約。

一般 discrete callable 若只回傳 action ID，並不等於它提供了 actor tensor。此時不得建立 raw-tensor FK、tensor-action FK、tensor row、tensor index 或 NPZ shard；action provenance 仍可透過 action mapping FK 與 ledger action 完整稽核。只有 adapter 收到並保存真實的 actor input 與 raw model output 時，才能建立 tensor linkage 與 tensor artifact。

## 輸出判讀原則

- action distribution 描述 policy／environment 的決策結果；maker／taker distribution 描述 exchange 真實成交結果，兩者不可互換。
- submit 與 accepted order 的流動性意圖可以是 passive，但只有成交時才能確定 maker／taker role。
- count、quantity 與 notional 必須分開呈現；大單與小單不能只靠 event count 比較。
- step-level 欄位需分清當步 delta 與 episode cumulative value。
- 無模型端 tensor 時不得建立 tensor FK／shard；無 residual 時則應輸出 unavailable，而不是零。零代表該欄位有明確定義且確實計算為零。
- generic method／gamma aggregation 不能取代 SPERL objective；若沒有正式 criterion 輸入，相關 objective 欄位不得由 PnL 自動補值。

## 測試涵蓋範圍

目前單元測試涵蓋：

- `tests/test_accounting.py`：maker/taker 費率互斥、long／short／flat terminal accounting。
- `tests/test_action_mapping.py`：action 1 不重新掛價，以及 inventory capacity 裁切。
- `tests/test_order_lifecycle.py`：submit／accepted 分離、partial fill 後 cancel 的數量守恆與 role 邊界。
- `tests/test_native_orderbook_hashes.py`：accepted、match pair、market residual、cancel、partial cancel、modify 與 replace 的原生 pre／post book hash。
- `tests/test_trace_records_contract.py`：horizon 納入 run identity、canonical action ID／step 精確整數驗證，以及純 discrete policy 不捏造 actor tensor。
- `tests/test_terminal_trace_integrity.py`：exchange inventory 風險路徑、terminal component、event accounting hash chain、resting-order expiry，以及 tensor unavailable 語意。
- `tests/test_market_order_residual.py`：market order 全部或部分未成交時不進入 order book、不留下 agent-side ghost order。
- `tests/test_explicit_scenario_seed.py`：指定的 scenario seed 直接成為 background config、kernel 與 simulator seed，不再先抽另一個 seed。
- `tests/test_effective_scenario_settings.py`：caller 與 parent defaults 合併後，trace 記錄值逐 key 等於 reset 實際傳給 background builder 的值。
- `tests/test_real_abides_smoke.py`：實際短版 ABIDES kernel、order book、policy adapter 與 TraceRunner 路徑。
- `tests/test_trace_runner_contract.py`：完整 path 長度、seed／hash／foreign key、terminal closure、明確輸出目錄、中性檔名及 NaN／Inf 拒絕規則。
- `tests/test_trace_export.py`：核心 CSV header、event role、tensor adapter、frozen audit、runtime action schema、provider／selector／跨檔 FK 邊界，以及不產生交易排名檔案。

這些是模組與契約測試，不代表已完成所有市場情境的統計驗證。論文結果仍需以實際 ABIDES 多 seed 回測，另外檢查：

- 每 run inventory／cash／reward／terminal 閉環；
- 不同 scenario seed 是否真的進入 runtime；
- action mapping override 與 ledger FK 是否一致；
- maker／taker fee、rebate 與 notional 是否逐 event 重算一致；
- 無 NaN／Inf、無重複 run identity、無非預期更新；
- runtime、依賴版本與 scenario settings 是否完整保存。

## 論文中可以據此修改的內容

在程式測試與正式多 seed 回測都通過後，可修改論文的：

- Environment／Market Mechanism：九個 action、quote geometry、inventory capacity 與 action 1 語意。
- Execution Model：price-time priority、maker/taker 定義、partial fill／cancel／unfilled lifecycle。
- Transaction Costs：taker-only fee、maker-only rebate 與實際費率。
- Reward／Terminal Wealth：MTM、net transaction cost、terminal closeout 與 shortfall 不重扣公式。
- Reproducibility：policy seed、scenario seed、actual simulator seed、settings hash 與 frozen evaluation 邊界。
- Evaluation／Appendix：action、maker/taker、ledger、run metrics 與 manifest 的欄位定義。

不得只根據目前的單元測試宣稱：

- SPERL objective、selector 或 critic 已通過；
- train／validation／test 結果可 bit-for-bit 重現；
- 某方法在 PnL、風險或交易品質上優於其他方法；
- terminal accounting 等同於真實 order-book 完整清倉；
- 模型已自動識別或排序交易優劣。

## 實作位置

- `src/abides_fkmm/abides_market_making_env.py`：action mapping、環境 reward、terminal accounting 與 `info`。
- `src/abides_fkmm/accounting.py`：fill 與 terminal 公式。
- `src/abides_fkmm/trace_records.py`：run context、policy decision 與 model adapter 邊界。
- `src/abides_fkmm/trace_recorder.py`：逐 step／event／run 閉環紀錄。
- `src/abides_fkmm/artifact_exporter.py`：模型無關輸出與 experiment extension 邊界。
- `vendor/abides-markets/abides_markets/event_records.py`：order lifecycle event schema。
- `vendor/abides-markets/abides_markets/order_book.py`：exchange sequence、時間、counterparty 與 maker/taker stamping。
- `vendor/abides-markets/abides_markets/agents/background_v2/core_background_agent.py`：agent-side lifecycle 與數量守恆。
