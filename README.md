# Electronic-device-X-circuit-Simulator

研究半導體元件、電路與製程變異的耦合模擬。目前可使用 Python 自動微分引擎與一維元件網格、純量場及自由度編號。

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

## 用三個頂點試一維網格

在倉庫根目錄執行下例。座標單位為公尺，每段長度各分一半給兩端的控制體積。中間的頂點 1 同時接到兩段，控制長度為 0.5 + 1 = 1.5 m。

```python
from device import Mesh1D, Field, DofMap

mesh = Mesh1D([0, 1, 3], regions=["p", "n"], contacts=("anode", "cathode"))
phi = Field(mesh, "phi", location="vertex", role="unknown", unit="V", values=[0, 0, 9])
eps = Field(mesh, "eps", location="edge", role="parameter", unit="F/m", values=[1, 1])
dofs = DofMap([phi, eps])

assert mesh.control_lengths == (0.5, 1.5, 1.0)
assert dofs.size == 3
for edge, expected in enumerate([(0, 1), (1, 2)]):
    ends = mesh.edge_vertices(edge)
    assert dofs.local(("phi", v) for v in ends) == expected

phi.assign([0, 1, 9])
assert phi.values[1] == 1 and dofs.key(1) == ("phi", 1)
```

這裡手動指定場值，方便核對編號。兩段共用同一個電位未知數 1，兩端接觸點也保留編號。介電常數是已知參數，不占未知數。Poisson 方程的組裝與求解留給 M2。
