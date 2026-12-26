# SDR-0011　一維分區計算與全域求解

**Researching · 2026-12-25**　依專案負責人提出的局部迭代、介面匹配與成本問題整理。先用操作數比較單一大型一維元件。[TDR-0003](../technical/TDR-0003-mesh.md#m5-一維分區實驗)列出已確認的 GPU 範圍。[SDR-0010](SDR-0010-poisson-gpu.md)記錄已實作的全域前綴和與局部殘差。以下為模型推導及候選方法，尚未選定求解器或最佳分區。

## 讀取鄰點和解子問題

在固定電荷的一維 Poisson 問題，令邊係數 g = ε/h（F/m²），頂點電位 φ（V），控制體積電荷除以截面積為 q（C/m²）。Ghost Cell 是相鄰電位的唯讀副本。分區位置不改變實體接觸、材料或源項。

| 用法 | 一輪內的工作 | 如何保留跨區耦合 |
| --- | --- | --- |
| [現有 CUDA 核心](../../../device/poisson_ghost.cu) | 一條執行緒算一列殘差 | [前綴和](../../../device/poisson_scan.py)沿全線解初值和修正量 |
| 多點殘差 | 每條執行緒重用相鄰列的共用邊通量 | 同一列仍讀到兩側的電位與邊係數 |
| Block Jacobi | 各子區暫用上一輪的鄰區值解局部方程，寫入另一份陣列 | 全部子區更新後換版，下一輪重新讀取 Ghost 值 |
| Schur 補 | 消去區內未知數，保留介面方程 | 解縮減系統後逐區回代 |

執行緒處理的列數、CUDA Block 的大小和局部線性系統的階數可以分開選。按列組裝時，可預先建立稀疏位置，讓負責該列的執行緒填入殘差和導數。跨 Block 需確保上一輪所有寫入已完成，例如在同一串流上啟動下一個 kernel。區內同步只涵蓋本 Block。

## 一次殘差的操作數

取一個有 n 個有效內點的完整區塊，邊係數已備妥。每條執行緒最多負責 k 個連續頂點，共 p = ⌈n/k⌉ 條有效執行緒。每條邊的通量 F = g(φ左 − φ右) 用兩次算術，每列 d = q − (F右 − F左) 再用兩次。每個純量讀或寫算一次。以下只計入一次殘差，排除索引、尾區閒置、快取及暫存器溢出。

| 路徑 | 算術 | 主記憶體或全域記憶體讀寫 | 共享記憶體讀寫 |
| --- | ---: | ---: | ---: |
| CPU 理想循序重用 | 4n + 2 | 4n + 3 | 0 |
| A 每列直接讀 | 6n | 7n | 0 |
| B 整區暫存電位 | 6n | 5n + 2 | 4n + 2 |
| C 每條執行緒重用區內通量 | 4n + 2p | 4n + p + 2 | 4(p − 1) |

C 假設兩端執行緒直接讀外側鄰點，每個內部交界交換兩個電位，各寫、讀一次。B、C 均假設一次區內同步。C 的 n+p 條邊計算包含重算的交界邊。取 n = 512、k = 4，C 用 128 條執行緒、2,304 次算術、2,178 次全域及 508 次共享讀寫。此配置仍待驗證。完整求解還要計入局部求解、全域歸約、迭代輪數、傳輸和改網成本。不能由單輪操作數直接推得 GPU 加速比。

## 局部迭代、預條件器與多重網格

消去定電位端點後寫成 Ax = b。令 M 為 A 的區塊對角部分，r = b − Ax。每個子區解 Mᵢzᵢ = rᵢ。直接取 x ← x + z 是獨立的 Block Jacobi 不動點迭代，收斂取決於迭代矩陣的譜半徑。只讀相鄰區上一輪資料時，邊界擾動每輪最多跨一個子區。即使每次局部精確求解，仍須驗全域殘差。

同一局部解也能提供 Krylov 方法的預條件作用。對稱正定的系統及固定對稱正定預條件器可試 PCG。非對稱的載子方程線性化可評估 GMRES，預條件器隨輪次變動時可評估 FGMRES。另計內積、正交化和同步。

多重網格可用阻尼局部迭代平滑誤差，把殘差限制到粗網格，解出修正量再插值回細網格。規則一維逐層減半的網格量小於 2n。一輪 V-cycle 另含前後平滑、殘差、層間傳遞與粗解。比較時要求相同的最終誤差及守恆。自適應網格的父子關係可協助建層，粗算子與跨材料傳遞仍須驗證。

## 介面消去與端點

分段常數位能的薛丁格方程提供了「先解區內、再匹配介面」的類比。波函數與適當的導數匹配取決於哈密頓算符。此處的 Poisson 離散沿用電位和電通量的守恆式。

取三點 L、m、R。消去中點可得

```text
φm = (gL φL + gR φR + qm) / (gL + gR)
g_eq = gL gR / (gL + gR)
左、右兩列的右端分別加上 qm gL / (gL + gR)、qm gR / (gL + gR)
```

均勻材料、等距時 g_eq = ε/(2h)。[既有帶電算例](../../../tests/test_poisson_scan.py)取 gL = 2、gR = 1、qm = 3、φL = 1、φR = 4，應得 φm = 3 V、g_eq = 2/3 F/m²，左右分配 2 與 1 C/m²。若只改係數而漏掉右端，帶電案例就會失真。

三對角系統交替消去奇偶點可形成 Cyclic Reduction，保留回代資料後總工作量為 O(n)，平行層數為 O(log n)。多重網格可採近似粗解。兩者可比較或搭配，二維精確消去另有稀疏填入成本。

對無體電荷的多層平板，端點驗收量為單位面積電容 C/A = 1/Σ(hᵢ/εᵢ)。含傳輸的元件在工作點 F(u,V) = 0 且內部 Jacobian 可逆時，可由 Fᵤ X = Fᵥ 求端點電導 G = Iᵥ − Iᵤ X（S）。若在 Newton 中途消去內部變數，還須修正非零內部殘差造成的右端項。[端點模型草案](../../superpowers/specs/2026-12-24-terminal-model-design.md)仍待跨分支審閱。

## 改網與驗證

固定網格時重用分區及索引，考慮讓物理場常駐 GPU。拓樸改變後重建受影響的鄰接、控制體積、自由度、稀疏結構及 Ghost 對照。CPU 管理拓樸、GPU 轉移物理量是候選分工。須檢查[載子守恆與歷史狀態](SDR-0006-control-volume-transfer.md)，並區分同一網格的粗層修正與跨網格版本的物理場轉移。

建議先固定一條異質介電線，移動運算分區以跨過材料交界，再改變網格間距。分開檢查電位、帶電界面的通量跳變、端點電荷和操作數。先與三對角及前綴和解核對，再評估局部求解對收斂和總工作量的影響。

## 分區預條件器的重用實驗

**Researching · 2026-12-26 · device-solver**　依負責人希望先試重點方法的討論，選用 [FGMRES 與 Block Jacobi](../../../device/poisson_krylov.py) 比較三種重建策略。此為[可重跑的 M5 實驗](../../../README.md#一維-fgmres-與預條件器重用)。模型、方法及門檻供研究，尚未選定正式後端。原有 M2、M3、M4 及 M5 全域前綴和均保留。

### 相同問題與驗收方式

固定 1 m 雙材料線、N 等長段、兩端接地。令 ξ = x/(1 m)。左半介電率為 1 F/m，右半為 4[1 + α sin²(2πξ)] F/m，逐段取中點。體電荷 1 + 0.5 sin(6πξ) C/m³ 取頂點值。中央頂點另加 0.25 C/m² 面電荷，故其 q 為 0.25 + 1/N C/m²。依序取 α = 0、0.001、0.01、0.5、0.501、0.51。這是人造係數掃描，物理交界和源項固定。每步從零向量開始，避免上一步初值掩蓋重用效果。沒有模擬偏壓、載子或物理時間。

每輪都用**當前**的完整三點算子做矩陣向量乘積。對每個有 w 列的子區，取包含兩端共 w+1 條邊。預條件器保留兩側外連邊的對角貢獻，僅將相鄰區的修正量暫設為零。設區內輸入為 b₁…b_w，電阻 Rᵢ = 1/gᵢ，邊編號 0…w。由兩端修正量為零，可直接求得

```text
S₀ = 0，Sᵢ = Σⱼ₌₁ⁱ bⱼ
F₀ = −Σᵢ Sᵢ Rᵢ / Σᵢ Rᵢ
zⱼ = −Σᵢ₌₀ʲ⁻¹ (F₀ + Sᵢ) Rᵢ
```

各區以兩次前綴和獨立解出 z。尾區填補的電荷與電阻為零。**重建**只更新各區的 R 與總電阻倒數，成本與 ILU 分解不同。右預條件 FGMRES 保存各次 z，對基底做兩次正交化。單次求解內固定預條件器，標準 GMRES 也可作對照。選 FGMRES 以便日後比較可變局部解，代價是多存一組向量。重啟長度 112、每次嘗試上限 128 輪。

- `always` 每步重建。`frozen` 只在首步建立。`on_demand` 首步建立，之後看上次成功迭代數是否達門檻。使用舊係數失敗時，當步重建並從零重試一次。統計包含失敗工作，失敗解不列入誤差結果。
- 投影殘差只觸發檢查。重新算 ‖b−Ax‖₂/‖b‖₂ ≤ 10⁻⁸，回主機後另由物理通量檢查同一門檻與 [M2 逐列容差](SDR-0010-poisson-gpu.md)。以全域前綴和作離散參考，另用三對角直接解加一次修正交叉核對。最大電位差 ≤ 2×10⁻⁸ V，全域電荷不平衡絕對值 ≤ 10⁻⁷ C/m²。另報中央通量跳躍減該點 q 的誤差。
- GPU 路徑用既有 256 執行緒 Ghost 核心計算完整算子，局部掃描與長向量用 CuPy。每輪小型 Hessenberg 欄回 CPU 做最小平方，回傳組合係數，收斂檢查需同步。CUDA block 寬度與數學子區列數可不同。

### CPU 比較

FP64、NumPy 2.3.5、SciPy 1.17.0，原始碼指紋前綴 `c04254f420e4`。N = 65,536，65,535 個內點，每區至多 4,096 列，共 16 區。每列均通過六步。矩陣乘積包含重算殘差，投影對數是兩次正交化中每個基向量參與內積與扣除的累計次數。操作種類的成本不同，不能直接相加換算時間。

| 策略 | 各步迭代數 | 建立次數 | 迭代合計 | 矩陣乘積 | 投影對數 | 局部子問題 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 每步重建 | 36、36、36、37、37、37 | 6 | 219 | 231 | 7,788 | 3,504 |
| 首步建立 | 36、48、55、94、94、94 | 1 | 421 | 433 | 31,644 | 6,736 |
| 按需，門檻 60 | 36、48、55、94、37、53 | 2 | 323 | 335 | 18,968 | 5,168 |
| 按需，門檻 50 | 36、48、55、37、48、53 | 2 | 277 | 289 | 12,752 | 4,432 |

所有策略的最大電位差為 2.49×10⁻¹⁰ V 以內，中央通量跳躍誤差 ≤ 1.25×10⁻⁹ C/m²，全域不平衡 ≤ 3.22×10⁻⁹ C/m²。另將 N 固定為 4,096、門檻 60，區寬 255、256、257 的子區數分別為 17、16、16，按需各耗 289、276、275 輪。三策略在三種切法的 54 個目標點均通過，最大電位差 < 2.5×10⁻¹⁰ V。

**判讀**　門檻 60 會等到突變後才重建。50 因上一步剛好用了 55 輪，在突變當步先重建，相同建立次數下少 46 輪。這不保證換一組掃描順序仍有效。本例局部準備只需線性工作量，每步重建可省最多 Krylov 工作。沒有測量 GPU 加速比，不能推廣到高成本 ILU、非線性 PN 或動態改網。下一個對照可調換突變順序，與依當前係數變化選擇重建的策略比較。

### Colab T4 驗收與掃描順序

**2026-12-26 · `device-solver@bca2133`**　[預設筆記本](../../../examples/M5-Krylov-Reuse.ipynb)回傳報告的 SHA-256 前綴為 `74f02ad793d9`，原始碼指紋前綴為 `c04254f420e4`。Colab Tesla T4、CuPy 14.0.1、FP64、16 區、門檻 60。上表前三列的每步迭代數、建立時機、矩陣乘積與正交化工作在 Colab CPU 和 CUDA 間一致。各 18 次求解均通過，無重試。

| 各後端 18 次求解的最大值 | Colab CPU | T4 混合求解 | 上限 |
| --- | ---: | ---: | ---: |
| 相對離散參考解的電位絕對誤差（V） | 2.49×10⁻¹⁰ | 2.47×10⁻¹⁰ | 2×10⁻⁸ |
| 主機由通量重算的相對殘差 | 9.10×10⁻⁹ | 9.45×10⁻⁹ | 10⁻⁸ |
| 全域電荷不平衡絕對值（C/m²） | 3.21×10⁻⁹ | 3.36×10⁻⁹ | 10⁻⁷ |

兩端電位誤差皆為零。報告只列彙總誤差，無逐點電位可供兩後端直接相減。`gpu.init_ms` 只量 CUDA 初始化。按需比全程沿用少 98 輪（23.3%）、少 12,676 次投影（40.1%），每步重建的 Krylov 工作仍最少。各策略總時間未測。

**另做的本機 CPU 對照**　只交換第 2、3 步的 α。門檻 60 仍在第 5 步重建，總計 323 輪。門檻 50 的六步變成 36、55、36、94、37、53 輪。第 3 步提前重建後只花 36 輪，於是第 4 步遇到突變仍沿用舊係數，第 5 步才再次重建。含初建共 3 次、311 輪，原順序為 2 次、277 輪。可用以下呼叫重現。

```python
from examples.poisson_reuse import SCHEDULE, compare

for order in (SCHEDULE, (0., .01, .001, .5, .501, .51)):
    for threshold in (60, 50):
        run = compare(65536, 4096, threshold=threshold, schedule=order, gpu="off")
        series = run["cpu"]["on_demand"]
        print(order, threshold, series["builds"], series["iterations"])
```

門檻 50 沒有預測到係數突變。下一步可比較本步邊係數與上次建立時的相對變化，並保留迭代超限或失敗重建作對照。需計入檢查成本，重建準則尚未定案。

### 通量差與 CSR 乘積的對照

**Researching · 2026-12-26**　[共用管理器的 CPU 對照](../../DEVELOPMENT_STATUS.md#共用預條件器與試步回復)發現，相同的三對角離散方程，矩陣乘法的求值方式會影響 FGMRES 收斂。對內點 i，通量差先算兩側電位差，再乘邊係數。CSR 則展開成對角與兩個相鄰項各乘一次再累加。兩種寫法在實數運算下等價。FP64 下，對角係數相加、乘法和相近項相減的捨入路徑不同。

- 固定 65,536 段、區寬 4,096、α = 0.5，沿用 α = 0 的 Block Jacobi。對同一份 `reference(batch)[0, 1:-1]`，兩種乘積的差除以 ‖b‖₂ 為 1.66×10⁻⁹。略過管理器，直接以同一份分解、同一向量和相同參數呼叫 `fgmres`，只替換 `a.dot` 和 `lambda x: product(g, x)`。CSR 跑滿 128 輪，相對殘差 2.67×10⁻⁷。通量差在 94 輪達 4.78×10⁻⁹。可獨立重現乘積選擇的影響，尚未量化各個捨入來源的貢獻。
- 針對這個失敗，把按需門檻設為迭代上限 128，對照失敗才重試和係數變化超過 10% 就重建。兩者都在突變步重建後用 62 輪通過，後者少做失敗的 128 輪。門檻 60 已在突變前頻繁觸發，加入變化判準不再節省迭代。結論限於本例，檢查 CSR 結構與變化也要遍歷資料。
- 保留 M5 原通量差實驗與 10⁻⁸ 容差。在比較重建策略時固定矩陣乘積寫法，並另驗介面通量、總電荷與電位。後續可用相同精度及配置分開測試尺度化與殘差修正。

<details>
<summary>重跑 CPU 對照。使用開發進度記載的單執行緒設定，在倉庫根目錄執行下列 Python。</summary>

```python
from functools import partial
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator
from assembly import LinearSolveError, PreconditionedSolver, solve_linear
from device.poisson_krylov import BlockJacobi, fgmres, product
from examples.poisson_reuse import SCHEDULE, RTOL, line, reference, checks

def compare(n, use_flux):
    cases = {k: line(n, k) for k in SCHEDULE}
    exact = {k: reference(batch) for k, batch in cases.items()}
    op = LinearOperator((n-1, n-1), lambda x: product(g, x), dtype=float)
    for order in (SCHEDULE, (0., .01, .001, .5, .501, .51)):
        modes = [("always", 60, None), ("frozen", 60, None),
                 ("on_demand", 60, None), ("on_demand", 50, None)]
        if not use_flux:
            modes.append(("on_demand", 60, .1))
            if n == 65536:
                modes.extend([("on_demand", 128, None), ("on_demand", 128, .1)])
        for policy, limit, tol in modes:
            solver = PreconditionedSolver(partial(fgmres, restart=112, maxiter=128),
                lambda a: BlockJacobi(g, n//16), policy=policy, threshold=limit,
                change_tol=tol, rtol=RTOL)
            results, steps = [], []
            for k in order:
                batch = cases[k]
                g = batch.g
                off = -g[1:-1]
                a = op if use_flux else diags((off, g[:-1]+g[1:], off), (-1, 0, 1), format="csr")
                try:
                    x = solve_linear(a, batch.q[0], solver=solver)
                    results.append(checks(batch, np.pad(x, 1)[None, :], exact[k]))
                except LinearSolveError as exc:
                    print("failed", k, exc)
                steps.extend((s.reason, s.iterations) for s in solver.last_attempts)
            print(n, use_flux, order[1], policy, limit, tol, len(results), solver.builds,
                  solver.iterations, solver.matvecs, solver.projection_pairs, steps,
                  *(max(abs(r[key]) for r in results) for key in
                    ("error_V", "host_relative_residual", "imbalance_C_m2")))

compare(4096, False)
compare(65536, True)
compare(65536, False)
```

</details>
