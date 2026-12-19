<!-- autopilot 產生，重跑會覆寫 -->
# M3-M4-core 決定清單

## 重跑勾選

勾選後在對話確認下一批範圍。若要改動已完成的功能，另開追蹤票。

- [ ] T02（規格阻塞）
- [ ] T03（規格阻塞）
- [ ] T04（規格阻塞）

## [T02](../tickets/T02.md)

### 自行決定

- 2026-12-19，採原始 train 類別比，不加重新抽樣或任意裁切。重跑票: T02

### 規格檢查參考問題

無紀錄。

## [T03](../tickets/T03.md)

### 自行決定

- 2026-12-19，沿用已鎖定套件版本的投影名稱，策略設定與 GPU 實驗分開。重跑票: T03

### 規格檢查參考問題

- **目標沒講清楚**（tickets/T03.md:6,10-11；acceptance/test_t03.py:146-155,189-196,253-282）：背景與驗收標準只明定 linear_probe 的模式。full 與 lora 是否應在 configure_strategy 回傳時主動切換至 train，或保留呼叫前的模式，仍未定義。兩者可能影響 dropout 等模組的行為。
  - 建議：在 tickets/T03.md:10-11 明定 full 與 lora 的模式政策。建議保留呼叫前模式，並在 acceptance/test_t03.py:146、189 附近增加初始為 eval 的案例，於 model.train() 前核對。
- **目標沒講清楚**（tickets/T03.md:6,11,15；acceptance/test_t03.py:184-188,244-264）：已決定沿用鎖定套件的 q_proj、v_proj 名稱，但沒有明定遇到缺少目標投影的骨幹時，應如何拒絕設定及處理已掛載的 adapter。正常模型的完整覆蓋測試無法回答失敗時能否留下部分設定。
  - 建議：在 tickets/T03.md:11 補充目標投影缺失時的處理。建議任一注意力層缺少 q_proj 或 v_proj 即在掛載前拋出 ValueError，保持模型不變，並於 acceptance/test_t03.py:284 後新增缺少單一投影的合成案例。

### 實作採用的假設

實作沒有在 ticket 的 assumptions 記下做法。

## [T04](../tickets/T04.md)

### 自行決定

- 2026-12-19，採 average precision 與最高合格觀察閾值，禁止以 test 調參。重跑票: T04

### 規格檢查參考問題

- **目標沒講清楚**（tickets/T04.md:6,9-11；acceptance/test_t04.py:198-224）：盲寫提出的合法單欄輸入問題，驗收標準未明文回答。現有測試已要求 validation_thresholds 接受同時含正負例的單欄矩陣，但 summarize 沒有相同的成功案例。兩函式是否都應接受這種輸入？
  - 建議：建議在 tickets/T04.md:6 明訂「完整評估集允許只有一欄，只要該欄同時含正負例」。若確認，於 acceptance/test_t04.py:149 前新增 summarize 單欄案例，targets=[[1],[0]]、scores=[[0.9],[0.1]]，預期 AUROC、AUPRC 與兩項 macro 均為 1.0，盛行率為 0.5。
- **目標沒講清楚**（tickets/T04.md:6,10,14；acceptance/test_t04.py:174-297）：盲寫提出的 val 來源責任未在驗收標準明訂。現有介面只有 targets 與 scores，無法從相同數值辨識資料來自哪個切分。是否確認由呼叫端保證只傳 val，函式本身只負責數值計算？
  - 建議：建議在 tickets/T04.md:6 明訂「val 資料來源由呼叫端保證，validation_thresholds 不辨識資料切分」，並在後續串接票驗收呼叫端只使用 val 選閾值的行為。

### 實作採用的假設

實作沒有在 ticket 的 assumptions 記下做法。
