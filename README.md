# Electronic-device-X-circuit-Simulator

研究半導體元件、電路與製程變異的耦合模擬。目前可在 CPU 上建立一維網格，用解析偏導、DenseAD 或 SparseAD 組裝稀疏 Jacobian 並求解 Poisson 方程。

新對話或 Cloud 任務請選擇 `work` 分支，從 [AGENTS.md](AGENTS.md) 開始。外部 Skill 可替換，沒有外掛也可直接讀取文件。

- [最新交接](docs/DEVELOPMENT_HANDOFF.md) · [里程碑](docs/DEVELOPMENT_STATUS.md#里程碑) · [M2 後續研究提案](docs/DEVELOPMENT_STATUS.md#m2-後續研究提案) · [進度與驗證指令](docs/DEVELOPMENT_STATUS.md)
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

兩段共用同一個電位未知數 1，兩端接觸點也保留編號。介電常數是已知參數，不占未知數。

## 求解一維 Poisson

在倉庫根目錄執行下例。長度用 m，電位用 V，線段介電常數用 F/m，頂點電荷密度用 C/m³。三個場使用同一個網格，單位標記須與下例一致。兩端電位依左、右順序指定。

```python
import numpy as np
from device import Field, Mesh1D, assemble_poisson, solve_poisson

mesh = Mesh1D([0, 1, 3])
phi = Field(mesh, "phi", location="vertex", role="unknown", unit="V", values=[2, 0, 4])
eps = Field(mesh, "eps", location="edge", role="parameter", unit="F/m", values=[1, 1])
rho = Field(mesh, "rho", location="vertex", role="parameter", unit="C/m^3", values=[-2]*3)

r, j = assemble_poisson(phi, eps, rho, (0, 9), mode="dense")
np.testing.assert_allclose(r, [2, -1, -5])
np.testing.assert_allclose(j.getrow(1).toarray(), [[-1, 1.5, -0.5]])
residual = solve_poisson(phi, eps, rho, (0, 9), mode="dense")
np.testing.assert_allclose(phi.values, [0, 1, 9], atol=1e-12)
np.testing.assert_allclose(residual, 0, atol=1e-12)
```

`assemble_poisson` 只回傳殘差與 CSR 矩陣。`solve_poisson` 從目前電位解一次修正量，逐列驗證後才更新 `phi`，回傳重算的殘差。兩端殘差單位為 V，內點為 C/m²。每次呼叫都要選模式。用 `dense` 在每段播種兩個局部方向，`sparse` 使用全域欄號，`analytic` 直接填入解析偏導。

執行 [CPU 範例](examples/poisson_1d.py)可比較三種模式的正弦解誤差。從 16 加密至 32 段時，控制長度加權的 RMS 電位誤差約縮小為四分之一。推導見 [SDR-0001](docs/decisions/scientific/SDR-0001-discretization.md)。

```sh
python3 -B -W error -m examples.poisson_1d
```
