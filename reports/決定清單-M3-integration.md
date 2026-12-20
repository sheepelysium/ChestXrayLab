<!-- autopilot 產生，重跑會覆寫 -->
# M3-integration 決定清單

## 重跑勾選

勾選後在對話確認下一批範圍。若要改動已完成的功能，另開追蹤票。

- [ ] T07（規格阻塞）

## [T07](../tickets/T07.md)

### 自行決定

- 2026-12-19，保持單一訓練迴圈與共同選模口徑，正式任務另受主機與授權保護。重跑票: T07

### 規格檢查參考問題

- **目標沒講清楚**（tickets/T07.md:10、16；acceptance/test_t07.py:398-427）：weighted_probe 已指定為 M3 正式名稱，但唯一明文保留的名稱是 linear_probe。尚未說明 weighted_probe 搭配 weighted=False 或其他非預設設定時，是否也須拒絕。這會影響正式 M3 名稱能否被其他實驗占用。
  - 建議：在 tickets/T07.md:10 明列 weighted_probe 是否同樣保留。若保留，於第 16 行補上唯一合法組合，並在 acceptance/test_t07.py:427 後加入偏離設定的拒絕案例。若不保留，明列它僅為正式執行時的命名約定。

### 實作採用的假設

實作沒有在 ticket 的 assumptions 記下做法。
