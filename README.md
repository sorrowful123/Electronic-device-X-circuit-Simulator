# Electronic-device-X-circuit-Simulator

研究半導體元件、電路與製程變異的耦合模擬。目前可執行的部分是 Python 自動微分引擎。

新對話或 Cloud 任務請選擇 `work` 分支，從 [AGENTS.md](AGENTS.md) 開始。外部 Skill 可替換，沒有外掛也可直接讀取文件。

- [最新交接](docs/DEVELOPMENT_HANDOFF.md) · [進度與驗證指令](docs/DEVELOPMENT_STATUS.md)
- [專案概觀](docs/PROJECT_OVERVIEW.md) · [架構](docs/ARCHITECTURE.md) · [技術與學術決策](docs/decisions/README.md)
- [參考用資料夾](參考用/)　上傳程式或文件時，在 GitHub 的 `work` 分支選擇主題資料夾，再點 **Add file → Upload files**。

## 在倉庫根目錄試用 ADEngine

使用 Python 3.12、NumPy 和 SciPy。以下用獨立的 Dense 設定求兩個偏導數。

```python
from ADEngine import ADContext

ctx = ADContext("dense", size=2)
x, y = ctx.Var(2., 0), ctx.Var(3., 1)
f = x*x + x*y
assert (f.getVal(), f.getDeriv(0), f.getDeriv(1)) == (10., 7., 2.)
```

改用 `ctx = ADContext()` 即採 Sparse。請以 `python3 -B -W error -m unittest discover -v` 執行回歸測試。
