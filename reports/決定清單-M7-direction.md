<!-- autopilot 產生，重跑會覆寫 -->
# M7-direction 決定清單

## 重跑勾選

勾選後在對話確認下一批範圍。若要改動已完成的功能，另開追蹤票。

- [ ] T21（規格阻塞）

## [T21](../tickets/T21.md)

### 自行決定

無紀錄。

### 規格檢查參考問題

- **目標沒講清楚**（tickets/T21.md:8-10,17；acceptance/test_t21.py:207-211；DEV_SPEC.md:69-72；reports/M7_plan.md:10）：盲寫中預期成功的案例使用 split='validation'，依標準 3 實際應拋出 ValueError。背景沒有指定切分字串，既有文件採用 val。另盲寫的正式 validation 案例有 80 位病人、100 張影像，超過 M7 計畫所列 Val 最多 23 位病人、69 張影像。這些數字可以用於合成排版，不能當成可用的正式 Val 樣本。
  - 建議：建議沿用 train／val，不新增 validation 別名。在 tickets/T21.md:8 補明切分字串，acceptance/test_t21.py:207 加入 'validation' 拒絕案例。盲寫成功案例改用 val，正式案例改為符合 M7 上限的數量，或明確標成合成資料。
- **目標沒講清楚**（tickets/T21.md:8-10,15,17；tickets/T20.md:13-15）：盲寫提出的定位負計數、超出合理範圍的定位指標及缺少必要欄位，現有標準未指定 render 的處理方式。背景要求完整彙總且僅逐欄格式化，較符合由呼叫端保證資料有效的解讀，但目前未明訂這些異常是否屬於 render 的驗收範圍。
  - 建議：在 tickets/T21.md:10 明訂完整欄位、定位非負計數與合法指標範圍由呼叫端保證，超出前置條件的輸入不納入 render 驗收。若要由 render 拒絕，則在第 17 行明訂例外與範圍並增加對應測試。

### 實作採用的假設

實作沒有在 ticket 的 assumptions 記下做法。
