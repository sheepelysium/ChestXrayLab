<!-- autopilot 產生，重跑會覆寫 -->
# M7-core 里程碑成果

2026-12-21 · 完成 0/7 張 · 耗時 362.8 秒 · push 未授權

| Ticket | 結果 | 本票鎖定測試（verify.py Txx） | 耗時（秒） | 說明 |
|---|---|---|---:|---|
| [T15](../tickets/T15.md) | 規格阻塞 | 未執行 | 302.3 | 鎖前規格檢查有 blocker，見 verdicts/T15.spec.md；測試與空殼的 commit eb30877 保留未還原，由使用者決定修改或還原（[規格檢查](../verdicts/T15.spec.md)） · CLI 用量覆蓋 4/4，已知 Token 444170 |
| [T16](../tickets/T16.md) | 依賴未通過 | 未執行 | 0.0 | 依賴未通過：T15 · CLI 用量覆蓋 0/0，已知 Token 無資料 |
| [T17](../tickets/T17.md) | 依賴未通過 | 未執行 | 0.0 | 依賴未通過：T16 · CLI 用量覆蓋 0/0，已知 Token 無資料 |
| [T18](../tickets/T18.md) | 依賴未通過 | 未執行 | 0.0 | 依賴未通過：T17 · CLI 用量覆蓋 0/0，已知 Token 無資料 |
| [T19](../tickets/T19.md) | 依賴未通過 | 未執行 | 0.0 | 依賴未通過：T18 · CLI 用量覆蓋 0/0，已知 Token 無資料 |
| [T20](../tickets/T20.md) | 依賴未通過 | 未執行 | 0.0 | 依賴未通過：T16 · CLI 用量覆蓋 0/0，已知 Token 無資料 |
| [T21](../tickets/T21.md) | 依賴未通過 | 未執行 | 0.0 | 依賴未通過：T15, T19, T20 · CLI 用量覆蓋 0/0，已知 Token 無資料 |

本票鎖定測試：`verify.py Txx` 只跑該票 `accept/Txx` 記載的測試。
跨票回歸：`run_ticket.py` 在 commit 前逐票跑其他已完成票的 `verify.py --no-write`，有退步就不 commit。標為「完成」的票都通過了這一關。

[自行決定、參考問題與重跑勾選](決定清單-M7-core.md)
