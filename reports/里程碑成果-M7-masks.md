<!-- autopilot 產生，重跑會覆寫 -->
# M7-masks 里程碑成果

2026-12-21 · 完成 5/6 張 · 耗時 2412.7 秒 · push 未授權
待你過目：T18（2 個待回答問題）、T20（1 個待回答問題）。流程沒有停下來等你，已自行選了做法，請到[決定清單](決定清單-M7-masks.md)對照問題、實作假設與規格修正紀錄。


| Ticket | 結果 | 本票鎖定測試（verify.py Txx） | 耗時（秒） | 說明 |
|---|---|---|---:|---|
| [T16](../tickets/T16.md) | 完成 | 62/62（通過） | 341.5 | verify＋review pass，已 commit（[規格檢查](../verdicts/T16.spec.md)） · CLI 用量覆蓋 8/8，已知 Token 972484 |
| [T17](../tickets/T17.md) | 完成 | 98/98（通過） | 460.0 | verify＋review pass，已 commit（[規格檢查](../verdicts/T17.spec.md)） · CLI 用量覆蓋 5/5，已知 Token 906872 |
| [T18](../tickets/T18.md) | 完成 | 32/32（通過） | 429.7 | verify＋review pass，已 commit（[規格檢查](../verdicts/T18.spec.md)） · 2 個待回答問題，實作已自行假設，待你過目 · CLI 用量覆蓋 5/5，已知 Token 842885 |
| [T19](../tickets/T19.md) | 完成 | 113/113（通過） | 487.7 | verify＋review pass，已 commit（[規格檢查](../verdicts/T19.spec.md)） · CLI 用量覆蓋 5/5，已知 Token 972898 |
| [T20](../tickets/T20.md) | 完成 | 37/37（通過） | 399.2 | verify＋review pass，已 commit（[規格檢查](../verdicts/T20.spec.md)） · 1 個待回答問題，實作已自行假設，待你過目 · CLI 用量覆蓋 5/5，已知 Token 788787 |
| [T21](../tickets/T21.md) | 規格阻塞 | 未執行 | 235.3 | 鎖前規格檢查有 blocker，見 verdicts/T21.spec.md；測試與空殼的 commit 1a5e6f3 保留未還原，由使用者決定修改或還原（[規格檢查](../verdicts/T21.spec.md)） · CLI 用量覆蓋 3/3，已知 Token 285528 |

本票鎖定測試：`verify.py Txx` 只跑該票 `accept/Txx` 記載的測試。
跨票回歸：`run_ticket.py` 在 commit 前逐票跑其他已完成票的 `verify.py --no-write`，有退步就不 commit。標為「完成」的票都通過了這一關。

[自行決定、參考問題與重跑勾選](決定清單-M7-masks.md)
