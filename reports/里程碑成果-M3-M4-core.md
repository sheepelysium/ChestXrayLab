<!-- autopilot 產生，重跑會覆寫 -->
# M3-M4-core 里程碑成果

2026-12-19 · 完成 0/3 張 · 耗時 1964.4 秒 · push 未授權

| Ticket | 結果 | 本票鎖定測試（verify.py Txx） | 耗時（秒） | 說明 |
|---|---|---|---:|---|
| [T02](../tickets/T02.md) | 規格阻塞 | 未執行 | 526.3 | 鎖前規格檢查有 blocker，見 verdicts/T02.spec.md；測試與空殼的 commit 696d79a 保留未還原，由使用者決定修改或還原（[規格檢查](../verdicts/T02.spec.md)） |
| [T03](../tickets/T03.md) | 規格阻塞 | 未執行 | 693.3 | 鎖前規格檢查有 blocker，見 verdicts/T03.spec.md；測試與空殼的 commit d46445d 保留未還原，由使用者決定修改或還原（[規格檢查](../verdicts/T03.spec.md)） |
| [T04](../tickets/T04.md) | 規格阻塞 | 未執行 | 722.7 | 鎖前規格檢查有 blocker，見 verdicts/T04.spec.md；測試與空殼的 commit b52d2d3 保留未還原，由使用者決定修改或還原（[規格檢查](../verdicts/T04.spec.md)） |

本票鎖定測試：`verify.py Txx` 只跑該票 `accept/Txx` 記載的測試。
跨票回歸：`run_ticket.py` 在 commit 前逐票跑其他已完成票的 `verify.py --no-write`，有退步就不 commit。標為「完成」的票都通過了這一關。

[自行決定、參考問題與重跑勾選](決定清單-M3-M4-core.md)
