<!-- autopilot 產生，重跑會覆寫 -->
# M4-core 里程碑成果

2026-12-20 · 完成 2/2 張 · 耗時 1169.9 秒 · push 待核對

| Ticket | 結果 | 本票鎖定測試（verify.py Txx） | 耗時（秒） | 說明 |
|---|---|---|---:|---|
| [T09](../tickets/T09.md) | 完成 | 40/40（通過） | 652.3 | verify＋review pass，已 commit（[規格檢查](../verdicts/T09.spec.md)） · CLI 用量覆蓋 0/0，已知 Token 無資料 |
| [T10](../tickets/T10.md) | 完成 | 31/31（通過） | 465.8 | verify＋review pass，已 commit（[規格檢查](../verdicts/T10.spec.md)） · CLI 用量覆蓋 7/7，已知 Token 864345 |

本票鎖定測試：`verify.py Txx` 只跑該票 `accept/Txx` 記載的測試。
跨票回歸：`run_ticket.py` 在 commit 前逐票跑其他已完成票的 `verify.py --no-write`，有退步就不 commit。標為「完成」的票都通過了這一關。

[自行決定、參考問題與重跑勾選](決定清單-M4-core.md)
