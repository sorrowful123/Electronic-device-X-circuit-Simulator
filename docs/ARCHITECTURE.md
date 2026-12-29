# 系統架構

## 目前可執行的路徑

```text
ADEngine.initialize(mode, size) → 預設 ADContext → ADEngine.Var(val, idx)
ADContext(mode, size).Var(val, idx)              ← 各求解器獨立建立
  ├─ dense  → DenseADVar.ADVar       → float + NumPy 向量
  └─ sparse → SparseADVar.SparseADVar → float + dict[索引, 導數]
                  ↓
        運算子與數學函數 → getVal() / getDeriv(idx)
```

[入口](../ADEngine/ADEngine.py)匯入時預設 Sparse，範例只在直接執行時跑。舊入口仍共用預設設定，獨立求解器應各自建立不可變的 `ADContext`。模式限 `dense` 和 `sparse`。比較與維度規則見 [TDR-0002](decisions/technical/TDR-0002-math.md)。

[Dense](../ADEngine/DenseADVar.py) 與 [Sparse](../ADEngine/SparseADVar.py) 使用 SciPy 特殊函數。兩者透過 [_numerics](../ADEngine/_numerics.py) 取得 aux1、aux2、bernoulli、expm1 的純量值與斜率，再各自乘上輸入導數。[舊版 ADVar](../ADEngine/ADVar.py) 含 Python 2 語法，現行入口未依賴它。驗證範圍見[進度](DEVELOPMENT_STATUS.md)。

### 二維靜電

工作台 `/plane` 用 [CAD 原型](../prototypes/Device-Lab-regions.html) 的幾何及填色建網。[模型檔](../gui/static/plane-model.js)保存實體座標、圖元順序、填色面與條件。邊段以場景位置與邊名識別，刪除時留空位。網格索引只在送出當次有效。新的設定使舊回應失效。服務將原型樣式和腳本拆成同源資產，沿用其他頁的 CSP。

`POST /api/plane` → [矩形轉換器](../gui/plane.py)檢查條件和材料、對四分之一矩形積分 → [Mesh2D](../device/plane.py)保存頂點、單元、左右鄰接、區域及對偶幾何 → Assembly 和 SciPy 解自由頂點 → 由原始電極方程算反應電荷。Python 也可直接提供混合單元。每個區域都有本地到全域頂點的對照，當前電位編號等於全域頂點編號。其他建網法須提供符合其對偶幾何的體電荷積分和有向條件邊鏈。參見[網格決策](decisions/technical/TDR-0003-mesh.md#m4-的實體線段和跨網格物理)。

### 獨立電路

[電路元件](../circuit/elements.py) → [Circuit](../circuit/solver.py) 編號、檢查拓撲 → 共用 Assembly → 稀疏 Newton → 工作點與暫態序列。MNA 以非接地節點電壓及理想電壓源、電感和放大器輸出支路電流為未知數。暫態可選[後向歐拉、梯形法、BDF2、SDIRK2 或 VSVO](../README.md#選擇暫態積分法)。[VSVO 控制器](../circuit/adaptive.py)在 BDF1 與 BDF2 間切換，只將接受的試步寫入歷史。各方法在每個隱式階段先固定電容與電感的歷史項及斜率，再求解同一組 MNA 方程。參見[介面及範例](../README.md#電路-dc-與暫態)與 [TDR-0006](decisions/technical/TDR-0006-circuit.md)。

同一 GUI 服務的 [電路頁](../gui/static/schematic.html) 位於 `/circuit`。圖面及子電路模型庫以版本 1 JSON 送至 `POST /api/circuit`。[轉換器](../gui/schematic.py)展開子電路，回傳端點對應、節點電壓、支路電流及最大 KCL 殘差。目前最多 128 個展開元件、4000 步，步數乘基本元件數不超過 40000。這些限制適用於 GUI，獨立 Python 算例可用更密時間格。

### 一維元件資料

從 [device](../device/__init__.py) 匯入以下三個類別。[可執行範例](../README.md)示範兩條線段如何共用頂點。

| 類別 | 保存的資料 | 給求解器的介面 |
| --- | --- | --- |
| [Mesh1D](../device/mesh.py) | 固定、嚴格遞增的座標，逐段區域及左右接觸標記 | `edge_vertices(i)` 回傳 (i, i+1)。`edge_lengths`、`control_lengths` 以 m 計，不含截面積 |
| [Field](../device/field.py) | 同一網格上頂點或線段的一維 float64 純量場。單位只作標記 | `values` 是唯讀檢視，`assign()` 先驗證整組值再更新。位置、角色不隨更新改變 |
| [DofMap](../device/dof.py) | 按宣告順序為各 `unknown` 場分配從 0 開始的連續欄號，場內按實體編號排列 | `index(name, entity)` 與 `key(column)` 互查。`local(keys)` 按局部 AD 的順序取回全域欄號，保留重複項 |

同一個 `DofMap` 中的場必須共用同一個網格物件，名稱不得重複。`parameter` 與 `derived` 不占欄號。材料交界共用幾何頂點，每個頂點未知場在該處只有一個值。跨材料拆分待設計。見 [TDR-0003](decisions/technical/TDR-0003-mesh.md)。

### 共用線性求解與時間積分

一維 Poisson、PN 的平衡與偏壓掃描、二維靜電及電路 MNA 都經由 [`assembly.solve_linear`](../assembly/linear.py) 求解。Python 入口 `solve_poisson`、`equilibrium`、`solve_bias`、`sweep`、`device.plane.solve` 和 `Circuit(...)` 接受選填的 `linear_solver`。未指定時仍用 SciPy 稀疏直接法。以下用 [M5 的 FGMRES](../device/poisson_krylov.py) 與 SciPy ILU 對照 CPU 結果。

```python
from scipy.sparse.linalg import spilu
from device.pn import Junction
from device.pn_solver import equilibrium, solve_bias
from device.poisson_krylov import fgmres

def iterative(A, b):
    pre = spilu(A.tocsc(), drop_tol=1e-4, fill_factor=8)
    x, stats = fgmres(A.dot, b, pre.solve, rtol=1e-10, restart=64, maxiter=128)
    return x

j = Junction(200, srh=True)
initial = equilibrium(j, linear_solver=iterative)
point = solve_bias(j, initial, .05, linear_solver=iterative)
print(point.density, point.spread)  # A/m²
```

回呼收到當次方程的稀疏矩陣與一維右端向量。上例每次都建立 ILU，需要實體矩陣。共用入口也接受 SciPy `LinearOperator` 搭配支援矩陣向量乘積的求解器，見[四節點案例](../tests/test_linear.py)。各呼叫端仍負責約束與物理驗收，詳見[介面約定](decisions/technical/TDR-0002-math.md#共用線性求解入口)。

若要在同一次掃描中重用分解，沿用上例的匯入與 `j`，直接傳入 [`PreconditionedSolver`](../assembly/preconditioner.py) 實例。各次分析使用獨立實例。

```python
from assembly import PreconditionedSolver
from device.pn_solver import sweep

def build(A):
    return spilu(A.tocsc(), drop_tol=1e-4, fill_factor=8).solve

solver = PreconditionedSolver(fgmres, build, policy="on_demand", threshold=60, change_tol=.1)
rows = sweep(j, linear_solver=solver)
print(solver.builds, solver.reuses, solver.iterations, solver.matvecs, solver.projection_pairs)
print(solver.last_attempts)
```

- 管理器預設 `always` 每次建立。`frozen` 在結構相符時固定沿用。`on_demand` 依上次成功的迭代數及選用的係數變化門檻決定，沿用失敗再重建一次。預設 `change_tol=None` 不追蹤係數。矩陣結構或純算子實例改變即重建，隱藏的節點重排需呼叫 `solver.invalidate()`。
- 新流程可用 `with assembly.solver_trial(solver) as trial` 包住一次完整驗收。正常返回保留分解，拒步呼叫 `trial.reject()`。例外或 `temporary=True` 也會回復分解。各層仍累計實際工作量。普通回呼及直接法不受影響。詳見[試步約定](decisions/technical/TDR-0002-math.md#預條件器與試步回復)。

**CPU 迭代法**　[CG 和 BiCGSTAB](../assembly/krylov.py) 沿用上述實例的使用方式。下例用二維靜電已消去電極的正定系統與一維 PN 接面，各自建立求解器。

```python
from assembly import BiCGSTAB, CG, ilu, jacobi
from device.plane import Mesh2D, Segment, solve
from device.pn import Junction
from device.pn_solver import sweep

grid = Mesh2D.rectangles([0., 1., 2.], [0., 1.], [["L", "H"]])
bc = [Segment("left", "potential", 0., (0, 3)), Segment("right", "potential", 1., (2, 5))]
field = solve(grid, {"L": 1., "H": 2.}, bc, linear_solver=CG(jacobi))
solver = BiCGSTAB(ilu, maxiter=256, rtol=1e-10)
points = sweep(Junction(20, srh=True), linear_solver=solver)
print(field.capacitance, sum(p.point is not None and not p.auxiliary for p in points))
print(solver.iterations, solver.matvecs, solver.applications)
```

`CG()` 與 `BiCGSTAB()` 預設不預條件化。兩者皆支援 `policy`、`threshold`、`change_tol` 及 `solver_trial`。CG 要求矩陣與固定預條件器對稱正定，使用者應先確認，尤其是只提供乘積的算子。內建 Jacobi 使用建立時的對角副本，遇到零對角即拒絕。一般 ILU 不保證對稱正定，限搭配合適的通用方法。[實驗](DEVELOPMENT_STATUS.md#跨案例-krylov-比較)對 PN 略過 CG，固定每次建立，以免混入跨 Newton 步重用的影響。

**時間積分的範圍**　目前只有電路有暫態。電路先依積分公式和歷史值組裝電容與電感的等效支路，Newton 每次求修正量才呼叫上述線性求解器。PN 的上次偏壓解只用於預測穩態初值。元件的載子儲存項與 Mixed-Mode 的共同時間控制仍[待設計](decisions/technical/TDR-0002-math.md#共用線性求解入口)。

### 共用組裝器與一維 Poisson

| 入口 | 責任 |
| --- | --- |
| [`assembly.Assembly(N)`](../assembly/core.py) | `add_block(rows, cols, r, K)` 先驗整筆再累加。允許長方形、重複列欄與空欄。每次 `finish()` 產生獨立的 float64 殘差與 CSR Jacobian。核心只依賴 Python、NumPy 和 SciPy |
| [`assembly.ad.ADAdapter(a)`](../assembly/ad.py) | `add_ad(row, expr, columns=None)` 將一個 AD 純量轉成一個數值區塊。Dense 要列出各局部位置對應的全域欄號，Sparse 已有全域鍵，空導數也保留函數值 |
| [`device.assemble_poisson`](../device/poisson.py) | 非均勻線段各自提供一對反號通量，經解析區塊或兩列 AD 送入同一個組裝器。頂點電荷只積分一次。最後以 Dirichlet 單位列替換兩端，內點保留對端點的依賴，矩陣一般不對稱 |
| [`device.solve_poisson`](../device/poisson.py) | 共用線性入口解 J Δφ = −R。以候選電位重新組裝，逐列通過誤差檢查後才呼叫 `phi.assign()`。不切換 ADEngine 的共用預設 |

兩個元件入口都接收 `(phi, epsilon, rho, boundary, *, mode)`。同一時刻的場值與求解過程中的候選電位分開處理。詳見 [M2 設計](superpowers/specs/2026-12-22-m2-assembly-poisson-1d-design.md)與[可執行範例](../README.md)。

### 一維 PN 接面

[離散](../device/pn.py)以 Mesh1D、Field、DofMap 定義無因次的三個頂點場。每條邊用 DenseAD 六個方向，將通量及節點源項的導數經 Assembly 加入稀疏矩陣，內點仍保留接觸欄。回溯和輸出採用同一個通量函數的陣列運算，省去導數計算。[求解器](../device/pn_solver.py)先解零偏的純電位問題，代回三式後才從兩側獨立掃描。每次試解複製上一個有效狀態。

[資料格式](../device/pn_data.py)供 [CPU 算例](../examples/pn.py)與 [GUI 轉換器](../gui/pn.py)共用。瀏覽器的 `/pn` 以 `POST /api/pn` 提交 `na`、`nd`（m⁻³）、`segments`、`srh`。掃描結果以偏壓排序，只有成功點帶數值剖面。尚無跨分支端點模型依賴。見[使用說明](../README.md#一維矽-pn-接面)。

### 一維 MOS 電容

[`MOSCapacitor`](../device/mos.py) 在 `Mesh1D` 上只解熱平衡電位。x 自閘極往矽背面增加，氧化層與矽共用 x = 0 的頂點。預設 5 段氧化層和 512 段矽。設 `oxide_cells=0` 時，網格從矽表面開始，閘極經等效電容連至該點。兩種情況都消去固定電位，沿用 PN 的阻尼 Newton 與 `assembly.solve_linear`。每次收斂後以解析三對角 Jacobian 計算閘壓靈敏度。失敗時拋出 `ConvergenceError`，由 `solver_trial` 回復既有的預條件器。

```python
from device.mos import MOSCapacitor, reference

d = MOSCapacitor()
p = d.solve(.9, previous=d.solve(0.))
print(p.surface, p.charge, p.capacitance, reference(.9))
print(p.charge + p.silicon_charge + p.back_charge)
```

| 場值 | 座標與單位 |
| --- | --- |
| `p.psi` | `d.mesh.x` 各頂點的電位（V），背面為零 |
| `p.field` | 各邊的電場（V/m），正向朝矽內部 |
| `p.n, p.p` | `d.mesh.x[d.oxide_cells:]` 的電子、電洞濃度（m⁻³），含介面與背面 |
| `p.charge, p.silicon_charge, p.back_charge` | 閘極、矽、背電極的帶號面電荷（C/m²） |
| `p.capacitance` | 同一工作點的 dQɢ/dVɢ（F/m²） |

[`scan`](../examples/mos.py) 只用同一模型的成功點暖啟動下一點。離線圖按 `asinh(x / 5 nm)` 展開矽側深度，氧化層另用線性刻度。各偏壓獨立滿足熱平衡，沒有時間步。詳見[離散、符號及基準](decisions/scientific/SDR-0013-mos.md)。

### 二維 MOS 電容

[`MOS2D(mesh, gate, back)`](../device/mos2d.py) 接收 M4 的 `Mesh2D` 與兩條外邊界頂點鏈。區域 ID 固定為 `oxide`、`silicon`。閘極頂點只能接觸氧化層，背電極頂點只能接觸矽，其餘邊界自然滿足零法向通量。電位共用全域頂點，矽的體電荷僅依矽側對偶面積積分。材料參數、近平帶尺度與 [一維 MOS](#一維-mos-電容) 一致。沿用阻尼 Newton、`solver_trial` 與可選的 `linear_solver`。每次只從同一元件的有效工作點或平帶出發。

```python
from examples.mos2d import stack
from device.mos2d import MOS2D

x, y, line, mesh = stack(12)
gate = mesh.edge_chain((x[36], y[0]), (x[-37], y[0]))
back = mesh.edge_chain((x[0], y[-1]), (x[-1], y[-1]))
d = MOS2D(mesh, gate, back)
p = d.solve(.9)
print(p.charge, p.capacitance, p.capacitance/d.gate_length)
```

`p.psi` 依 `mesh.points` 排列，`p.n` 和 `p.p` 只對應 `d.silicon`，含介面和背面。閘極、矽與背電極的電荷是 C/m，`p.capacitance` 為 F/m，分母是出平面深度。除以 `d.gate_length` 得到每平方米的值。參見[電極反應與微分](decisions/scientific/SDR-0014-mos2d.md)。

[範例](../examples/mos2d.py)沿 x 向右、y 由閘極向矽內增加。成功列 `r` 的二維電位可用 `np.load("profiles.npz")[r["key"]]` 取得，索引為 [y, x]。JSON 的 `interface` 是 y = 0 的列號。`line_psi` 是同深度格線的一維電位。`max_dpsi` 比較所有頂點，只在全覆蓋時可解讀為降維一致性誤差。`peak` 與 `lateral` 分別為氧化層頂邊和矽表面各橫向格邊的最大 |Eₓ|（V/m）。原始資料及指標用雙精度。HTML 的場圖用單精度電位副本，按實體格距內插，載子濃度由平衡分布求得。

### 瀏覽器內的 MOS 求解展示

[`examples.mos_live`](../examples/mos_live.py) 把一維模型的 SI 常數與[計算核心](../examples/mos_live.js)嵌入[單頁介面](../examples/mos_live.html.in)。每次變更設定，頁面重新求解矩形網格上的二維理想 MOS 電容。單點、差分驗算與 C–V 掃描由各自的 Web Worker 執行。變更工作點會中止舊的單點與差分計算，切換網格或閘長同時清除舊掃描。使用者可檢視與下載當前運算結果，不依賴伺服器。

每條邊只記錄一次係數，反號加入兩端通量。Newton 求解器保留固定頂點的單位列，去除它們和自由頂點之間的修正量耦合。電極反應仍取自完整通量。相鄰列的索引差為 nx 個頂點，利用對稱性只需儲存主對角線與其上 nx 條對角線。矽電荷斜率提供非負對角項，定電位約束消除常數零空間，可採用不選主元的帶狀 LDLᵀ 直接法。[適用範圍](decisions/scientific/SDR-0014-mos2d.md#瀏覽器計算的對照方式)限於此模型。

數據檔的 `psi_V` 和 `dpsi_dVg` 依 y 分列，x 變化最快。`iterations` 逐次記錄最大無因次殘差、更新量、接受步長和各次嘗試的殘差。C–V 的閘壓單位 V，面電容單位 µF/cm²。單點 `C_F_m` 與 `check_F_m` 單位為 F/m，後者在執行差分驗算前為空值。

### 二維 nMOS

[NMOS](../device/nmos.py) 使用全域電位網格及矽內輸運網格。兩者在介面共用電位。`_SiliconBox` 提供矽控制體、邊通量及導數，與二維 PN 共用。氧化層沒有載子未知量。對接觸施加固定值後，狀態依序存自由電位、平移過的電子變數與電洞變數。[準費米參考與電流方向](decisions/scientific/SDR-0015-nmos.md)會影響端點驗證。

```python
from device.nmos import NMOS

d = NMOS(length_um=0.5, level=2)
equilibrium = d.equilibrium(0.9)
point = d.solve(equilibrium, 0.9, 0.05)
print(point.currents)  # D, S, B, G，以流入為正，A/m
```

`point.psi` 以接地中性基板為零，單位 V。矽節點 `i` 對應整體電位索引 `d.offset+i`。`n`、`p` 單位 m⁻³，`jn`、`jp` 沿 `d.edges` 的方向，乘 `d.faces` 得 A/m。`d.solve` 複製同一元件的上一個狀態，失敗時保留已接受的解。

`solve(previous, gate, drain, *, source=0., body=0.)` 每次接受四端絕對電壓。內部狀態以背面為參考，輸出 `psi` 已加回基板電壓。[conductance](../device/nmos_dc.py) 在收斂點取直流微分電導，輸出列與輸入欄都依 D、S、B、G 排列。解析方法共用 Newton 的邊導數及復合項，靈敏度線性系統各自使用 SciPy 稀疏 LU。差分和局部擬合以原工作點為初值，用預設求解器各自重解。[範例](../README.md#四端直流微分電導)與[推導](decisions/scientific/SDR-0015-nmos.md#四端直流微分電導)使用每米寬度的數值。共用端點介面仍待審閱。

要固定網格測試求解方法，可把接受 `(A, b)` 並回傳修正向量的函式傳給 `equilibrium` 與 `solve` 的 `linear_solver`，或直接傳給 [scan](../examples/nmos.py)。`scan` 的閘壓序列單位為 mV，每次重算平衡與偏壓兩點。第 k 筆成功結果在 NPZ 對應 `k_psi`、`k_n`、`k_p`、`k_jn`、`k_jp`，k 是含失敗與跳過項目的零起始索引。用 `summary(cases, method=...)` 記下實際解法，交給[命令列比對](../examples/nmos_compare.py)。[替換排序的測試](../tests/test_nmos_example.py)示範這個入口。

[AdaptiveNMOS](../device/nmos_adaptive.py) 可在每輪 DC 收斂後依矽區電位選格。接縫模板、普通方格的對角線方向和嚴格門檻深度由呼叫端指定。可在 `AdaptiveNMOS`、`LocalBox`、`QuadTree.stitch` 傳入 `diagonal="checkerboard"` 交錯切分，預設 `"uniform"` 沿用同向切分。改網時建立新求解物件，重取端點、轉移初猜，並在同一偏壓重解。對照實驗見[動態細分](DEVELOPMENT_STATUS.md#二維-nmos-動態細分)。

```python
from device.nmos_adaptive import AdaptiveNMOS

grid = AdaptiveNMOS(length_um=0.5, mode="boundary")
d = grid.device
point = d.solve(d.equilibrium(0.9), 0.9, 0.05)
for _ in range(3):
    keys = grid.mark(point, depth_nm=20)
    if not keys:
        break
    restart = grid.refine(point, keys)
    point = restart.solve()
    print(len(point.device.stack.points), point.currents[0])
```

### 二維矽漂移擴散

[`Silicon2D`](../device/dd2d.py) 接收 M4 的 `Mesh2D`（m）、每區有正負號的淨摻雜（m⁻³）、兩條不共用頂點的外邊界格邊鏈及 `srh`。頂點的控制面積按區域積分摻雜。只保留正對偶長度的邊，方向由較小頂點編號指向較大編號。外加電壓施於第一條接觸，第二條接地。其餘外邊無通量。不同區域都採用相同矽參數。

```python
from examples.pn2d import junction

d = junction(40, 10, partial=True, triangles=True)
p = d.equilibrium()
for k in range(1, 9):
    p = d.solve_bias(p, k/20)
print(p.bias, p.currents, p.imbalance)
current_per_face = (p.jn + p.jp) * d.faces
```

`p.psi`、`p.n`、`p.p`、`p.recombination` 依 `d.mesh.points` 排列。`p.field`、`p.jn`、`p.jp` 是沿 `d.edges` 的分量（V/m、A/m²、A/m²）。`d.faces` 是對偶長度（m）。`p.currents` 為兩接觸電流（A/m，以流入元件為正）。`p.state` 僅含自由頂點，依序存 u、a、b′。舊解只能在同一個裝置上續算。

平衡解非線性 Poisson，再檢查三式。偏壓 Newton 同時更新三個場。`assemble` 與 `solve_bias` 預設 `mode="analytic"`，用 SciPy 稀疏區塊及 Bernoulli 斜率組裝。選 `mode="sparse"` 改用 ADEngine 稀疏微分及共用 Assembly 逐邊驗證。平衡與偏壓皆可傳 `linear_solver`，預設稀疏直接法。失敗時回復試步前的預條件器，呼叫端保留上一解。[模型、單位與限制](decisions/scientific/SDR-0002-pn.md#二維矽漂移擴散)。

### 一維 Poisson 圖形介面

[`python3 -B -m gui`](../gui/__main__.py) 啟動本機 Python 服務。[瀏覽器](../gui/static/app.js)管理表單、歷史快照、曲線及檔案匯出。[HTTP 入口](../gui/server.py)提供固定靜態檔案、初始預覽 `POST /api/mesh` 及求解 `POST /api/poisson`、`POST /api/pn`、`POST /api/circuit`，每筆 JSON 上限 2 MiB。求解請求在同一服務中依序執行，避免重疊使用警告處理環境。沒有資料庫。

- [著色工具](../gui/static/paint.js)分開儲存區域色票、逐段索引、端點色票與兩端索引。顏色只用於顯示。傳入 `paint` 時由[輸入轉換](../gui/poisson.py)產生 `Mesh1D.regions`、`contacts`、逐段 ε、[控制體積平均 ρ](decisions/scientific/SDR-0007-poisson-charge.md#著色線段的固定電荷)及有序電位對。兩端即使同色也有不同的接觸標記。
- 沒有 `paint` 時用數值欄位給定 ε、頂點 ρ 及左右電位。兩種方式都以全新的場呼叫同一個 `device.solve_poisson`，只回傳通過檢查的數據。介面計算每段 E = −Δφ/Δx，物理核心不匯入 GUI。
- [網格編輯器](../gui/static/meshing.js)用 `meshOptions` 保存起點、實體區間、方法與預算。[建網流程](../gui/meshing.py)共用[一維布點函數](../device/meshing.py)。手動、規則式和自適應下，`paint.edges` 每實體區間一筆，求解時展開為逐段標記，改網後按原物理區間重算。舊模式仍為每線段一筆。回應中的 `meshInfo` 記錄實際間距（m）、各區段數與每輪指標（V）。
- [圖表](../gui/static/plot.js)按實際座標繪製。主紀錄與目前編輯中的設定分離，輸入錯誤或求解失敗保留上次成功紀錄。著色結果同時提供線段原值及求解器使用的頂點值。

## 目標與責任邊界

```text
Mixed-Mode Simulation
├── Circuit Simulator              電路元件、拓撲與方程建構
├── Compact Model & Neural Network 緊湊模型、製程樣本與 PyTorch
└── Device Simulator               網格、材料、場、物理模型及離散化
```

三個分支可以單獨開發及驗證。電路與元件求解共用數學核心。訓練模型可獨立執行，CPU 元件案例應可在無 PyTorch、無 GPU 的環境執行。詳見 [TDR-0001](decisions/technical/TDR-0001-architecture.md)。

**元件建模方向，一維已部分實作**　[材料定義域與建網時機](decisions/technical/TDR-0003-mesh.md#材料定義域與建網時機)分開處理。求解前以實體座標描述材料、接觸與源項，另設網格密度。同一組物理設定可反覆用不同密度求解。

**使用者操作**　[GUI](decisions/technical/TDR-0005-gui.md)已支援 M2 和 M3 的一維案例。下表的跨分支操作仍屬提案。Mixed-Mode 負責頂層耦合，各分支保留獨立執行能力。

| 路徑 | 預期資料流 | 仍需決定 |
| --- | --- | --- |
| GUI | 選擇案例 → 編輯參數及單位 → 呼叫所選分支或耦合模擬 → 顯示結果與診斷 | 平台、框架、各分支的操作流程 |
| 元件 | 物理設定 → 啟動求解時建網 → 配置場與邊界 → 離散方程 → 局部殘差與導數 → 全域組裝 → 求解 → 更新場 | [布點、網格細分與 GPU 策略](decisions/technical/TDR-0003-mesh.md) |
| 電路 | 元件與拓撲 → 方程貢獻 → 全域組裝 → 電壓、電流 | 獨立版採 MNA，跨分支模型接入待定 |
| 共用數學 | 自由度編號 → 局部微分 → 殘差與 Jacobian 組裝 → 線性或非線性求解 | [求解器、尺度化與索引契約](decisions/technical/TDR-0002-math.md) |
| 模型與資料 | 製程參數 → 緊湊模型 → 樣本與偏壓資料 → 訓練與分布驗證 | [VAE 的表示方式](decisions/scientific/SDR-0003-variation.md) |
| 耦合 | 電路電位 → 接觸邊界 → 元件端點電流及其導數 → 更新電路方程 | 符號、端點 API、耦合策略 |

上表只表達目標責任。目錄名稱、API、求解順序與驗收細節以後續核准的設計及實際實作為準。
