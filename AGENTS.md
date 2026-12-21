# 專案接手與交付規範

使用繁體中文溝通，保留程式識別字、公式和通用英文術語。交接靠版本庫，換模型、雲端環境或外掛時均可從這裡開始。以下是專案預設流程，依當次使用者指示與平台權限調整。唯讀調查只在對話回報，不寫檔、不提交。

## 每次開始

1. 讀完本檔，查閱本次修改路徑適用的更細部指示。載入 [simulator-development](.agents/skills/simulator-development/SKILL.md) 和符合任務的可用技能。找不到自動載入功能時直接讀檔。任何外部外掛都可替換或停用，缺少外掛仍可按本檔工作。
2. 先讀[最新交接](docs/DEVELOPMENT_HANDOFF.md)與[開發進度](docs/DEVELOPMENT_STATUS.md)。初次接手再讀[專案概觀](docs/PROJECT_OVERVIEW.md)和[架構](docs/ARCHITECTURE.md)，依任務選讀[決策](docs/decisions/README.md)、規格及相關原始碼。
3. 在倉庫根目錄核對工作區與版本。雲端有時會把不同來源的檢出分支都命名為 `work`，務必比對提交與檔案。無法連線時標記遠端未核實。

```sh
git status --short --branch --untracked-files=all
git branch -vv
git log -3 --oneline
git diff --stat
git diff --cached --stat
git ls-remote origin refs/heads/work refs/heads/main
```

4. 辨認既有變更，保留使用者的檔案與暫存內容。核對交接基準後的提交。若分支、進度或資料不符，先找出差異。新任務若指定分支與交接不同，以使用者指定範圍為準，勿自行重設歷史。
5. 簡短說明目前階段、分支與已知問題、接下來要做什麼。下次工作由當次需求決定，交接中的下一步只供參考。

## 完成重要功能或討論形成共識時

- 執行受影響的測試，檢查實際執行數與退出狀態。數值變更同時驗證函數值、導數或守恆量，註明單位、基準與誤差。零測試代表缺乏覆蓋，補做可重現的針對性檢查，分列失敗、跳過與未測。
- 看 `git diff`、`git diff --cached` 和未追蹤檔案，核實沒有夾帶其他人的工作、機密或未審核的參考資料。
- 有進度變化就更新開發進度，附可重跑的驗證依據。重要節點同步刷新交接，減少突然中斷的損失。
- 即使只討論，凡有影響後續工作的選擇，也要把結論、理由、假設、依據、替代方案與未決事項記入技術或學術決策。只有使用者已確認的範圍能列為 Accepted。討論、草案、程式存在、測試通過分開判定。
- 實作看原始碼與測試，設計意圖看已確認的決策。若相衝，標記差距，先釐清影響本次工作的部分。不要用推測補齊未知資料。

## 結束本次開發

1. 更新最新交接，列明基準、已完成、測試、殘留變更、阻塞、未決問題和下一個具體步驟。只存可交接的摘要與證據，保留私人對話、憑證及未公開資料於版本庫之外。
2. 重跑必要驗證，檢視 `git diff --check`、已暫存及未暫存差異。只按路徑暫存本次檔案，核對 `git diff --cached --check` 和 `git diff --cached`。同檔混有他人修改時先分離本次差異。
3. 對本次授權變更執行 commit，依指定目的分支 push。預設開發線是 `work`，保留 `main`。下列推送指令僅適用已確認 HEAD 屬於本次工作且目標為 `work` 時。

```sh
git push origin HEAD:refs/heads/work
git rev-parse HEAD
git ls-remote origin refs/heads/work refs/heads/main
git status --short --branch --untracked-files=all
```

4. 核對遠端目標 SHA 與本機一致，回報分支、提交、測試和未完成項。推送遭拒、遠端分歧或無法讀回時，保留提交並說明實況，禁止強推、重設或改推其他分支。沒有新變更不做空提交。不要預先在交接檔宣稱本次推送成功，最新提交以 Git 查證。
