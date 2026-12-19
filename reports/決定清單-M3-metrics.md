<!-- autopilot 產生，重跑會覆寫 -->
# M3-metrics 決定清單

## 待你過目

看過下方各票的「實作採用的假設」或「規格自動修正」後勾選。不同意時另開追蹤票。

- [ ] T04 的待回答問題（1 個）已過目

## 重跑勾選

勾選後在對話確認下一批範圍。若要改動已完成的功能，另開追蹤票。

- [ ] T04

## [T04](../tickets/T04.md)

### 自行決定

- 2026-12-19，採 average precision 與最高合格觀察閾值，禁止以 test 調參。重跑票: T04

### 規格檢查參考問題

- **目標沒講清楚**（tickets/T04.md:6、10、14；acceptance/test_t04.py:174-195、436-462）：背景要求 validation_thresholds 只傳 val 資料，但正式介面只有 targets 和 scores，無法從兩個數值矩陣辨識資料來源。驗收標準與測試均未明定由誰防止 train 或 test 資料被拿來選閾值。這會影響後續評估流程的責任分工。
  - 建議：確認是否由呼叫端負責。建議將 tickets/T04.md 第 6 行的「validation_thresholds 只傳 val 資料」改為「呼叫端須確保僅將 val 資料傳入 validation_thresholds；函式只驗證矩陣內容，不辨識資料集來源。禁止使用 train 或 test 決定閾值。」並在第 10 行補充此責任分工。

### 實作採用的假設

欄數由輸入決定，單欄也須保留二維形狀。兩個參數只接受布林、整數或浮點數的 NumPy 陣列，不自動轉換串列或字串。陣列沒有切分資訊，由呼叫端確保 `validation_thresholds` 只收到 val 資料。
