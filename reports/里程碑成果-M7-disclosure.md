<!-- autopilot 產生，重跑會覆寫 -->
# M7-disclosure 里程碑成果

2026-12-21 · 完成 0/1 張 · 耗時 233.3 秒 · push 未授權

| Ticket | 結果 | 本票鎖定測試（verify.py Txx） | 耗時（秒） | 說明 |
|---|---|---|---:|---|
| [T21](../tickets/T21.md) | 規格阻塞 | 未執行 | 169.9 | 鎖前規格檢查有 blocker，見 verdicts/T21.spec.md；測試與空殼的 commit 274b87b 保留未還原，由使用者決定修改或還原（[規格檢查](../verdicts/T21.spec.md)） · CLI 用量覆蓋 2/2，已知 Token 207391 |

本票鎖定測試：`verify.py Txx` 只跑該票 `accept/Txx` 記載的測試。
跨票回歸：`run_ticket.py` 在 commit 前逐票跑其他已完成票的 `verify.py --no-write`，有退步就不 commit。標為「完成」的票都通過了這一關。

[自行決定、參考問題與重跑勾選](決定清單-M7-disclosure.md)
