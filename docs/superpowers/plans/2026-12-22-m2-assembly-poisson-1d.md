# M2 Assembly and 1D Poisson Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 讓同一個一維 Box 問題可用解析、DenseAD 或 SparseAD 組裝並求解，提供可重現的收斂驗證。

**Architecture:** 數值核心收集每一筆局部貢獻，匯出殘差與 CSR。AD 轉換層只擷取值與偏導，元件層負責物理、DOF、邊界與驗解。每次檢查使用新的組裝器。

**Tech Stack:** Python、NumPy、SciPy、float64、unittest，沿用 M0 與 M1。

**Spec:** [已核准的 M2 設計](../specs/2026-12-22-m2-assembly-poisson-1d-design.md)

## Global Constraints

- CPU 固定網格、線性介電質、兩端 Dirichlet、單位截面積。保留 M0 與 M1 公開介面。
- 全域矩陣採稀疏儲存。禁止展開全域 AD 向量或以 `mapADVar` 合併重複項。
- 每次顯式選 `analytic`、`dense` 或 `sparse`。本輪不計時、不做分區或 GPU。
- 三路小算例的絕對與相對容差各 10⁻¹²。根目錄回歸指令為 `python3 -B -W error -m unittest discover -v`。
- 按 [AGENTS.md](../../../AGENTS.md) 檢查各次差異與暫存路徑，提交到 work。

## Review Focus

1. 輸入陣列及匯出值被修改後，原組裝結果仍可重現。
2. 有限值累加後溢位，必須指出失敗列。
3. Dense 重複映射、Sparse 不連續欄號均保留全部貢獻。
4. 同座標不同網格或錯誤單位必須在求解前拒絕。
5. 解算器回傳有限但錯誤的更新時，須保留整個初始場。

---

### Task 1: 共用組裝核心

**Files:** 新增 `assembly/__init__.py`、`assembly/core.py`、`tests/test_assembly.py`。

**Interfaces:** `Assembly(N: int)`、`add_block(rows, cols, r, K) -> None`、`finish() -> tuple[np.ndarray, csr_matrix]`。僅依賴數值函式庫。

- [x] 寫 `test_repeated_indices` 並測跨塊反序、空欄、輸入與輸出快照、非法索引、形狀、缺值、非實數、AD、拒絕部分寫入和累加溢位。

```python
a = Assembly(3)
a.add_block([0, 0], [2, 0, 2], [2, 3], [[1, 2, 3], [4, 5, 6]])
r, j = a.finish()
np.testing.assert_array_equal(r, [5, 0, 0])
np.testing.assert_array_equal(j.toarray(), [[7, 0, 14], [0, 0, 0], [0, 0, 0]])
```

- [x] 跑 `python3 -B -W error -m unittest tests.test_assembly`，確認缺少 Assembly。
- [x] 驗完整筆再記錄純量，逐項加殘差，COO 轉 CSR 合併座標，檢查有限性。
- [x] 重跑同一指令與回歸，預期 OK。
- [x] 提交 `git add assembly/__init__.py assembly/core.py tests/test_assembly.py && git commit -m "feat: accumulate validated local blocks into residuals and CSR"`。

### Task 2: AD 轉換

**Files:** 新增 `assembly/ad.py`、`tests/test_assembly_ad.py`。

**Interfaces:** `ADAdapter(assembly: Assembly).add_ad(row, expr, columns=None) -> None` 呼叫 Task 1 的 `add_block`，接收 M0 的 `ADVar` 或 `SparseADVar`。

- [x] 寫 `test_duplicate_dense_columns` 並查稀疏非連續全域鍵、空導數、過長或過短映射、非法欄和錯誤模式。

```python
a = Assembly(3)
ADAdapter(a).add_ad(1, ADVar(4, deriv=[1, 2, 3]), [2, 0, 2])
r, j = a.finish()
np.testing.assert_array_equal(r, [0, 4, 0])
np.testing.assert_array_equal(j.toarray()[1], [2, 0, 4])
```

- [x] 跑 `python3 -B -W error -m unittest tests.test_assembly_ad`，確認缺少轉換層。
- [x] Dense 要求等長明列映射，Sparse 只遍歷現有鍵值對且拒絕映射。兩者均提交一列。
- [x] 重跑同一指令與回歸，預期 OK。
- [x] 提交 `git add assembly/ad.py tests/test_assembly_ad.py && git commit -m "feat: adapt dense local and sparse global AD contributions"`。

### Task 3: Box 通量與邊界

**Files:** 新增 `device/poisson.py`、`tests/poisson_cases.py`、`tests/test_poisson.py`，更新 `device/__init__.py`。

**Interfaces:** `assemble_poisson(phi: Field, epsilon: Field, rho: Field, boundary, *, mode: str) -> tuple[np.ndarray, csr_matrix]`，使用 Task 1、2 和 M1 的 `DofMap.local(keys)`。

- [x] 寫 `test_nonuniform_rows`，用 x=(0,1,3)、ε=(1,1)、ρ=−2、邊界 (0,9) 及三種模式核對下式。另驗 φ=(0,1,9) 的零殘差、逐段抵消、組裝不改場、不改預設 AD、網格與場標記、有限正 ε、邊界與模式錯誤。

```python
phi.assign([0, 1.25, 9])
r, j = assemble_poisson(phi, epsilon, rho, (0, 9), mode=mode)
np.testing.assert_allclose(r, [0, .375, 0], atol=1e-12, rtol=1e-12)
np.testing.assert_allclose(j.toarray(), [[1, 0, 0], [-1, 1.5, -.5], [0, 0, 1]],
                           atol=1e-12, rtol=1e-12)
```

- [x] 跑 `python3 -B -W error -m unittest tests.test_poisson`，確認缺組裝入口。
- [x] 兩端各加 ±ε(φᴸ−φᴿ)/h，解析路徑直接填 2×2，AD 共用通量。每點扣 ρℓ 一次。最後只替換兩端列。
- [x] 重跑同一指令與回歸，預期 OK。用中心差分 h=10⁻⁶ 驗非解狀態 Jv，最大差除以 max(1, ‖Jv‖∞) ≤ 10⁻⁵。
- [x] 提交 `git add device/__init__.py device/poisson.py tests/test_poisson.py && git commit -m "feat: assemble vertex-centred Poisson fluxes and Dirichlet rows"`。

### Task 4: 一次更新與驗解

**Files:** 更新 `device/poisson.py`、`device/__init__.py`，新增 `tests/test_poisson_solve.py`。

**Interfaces:** `solve_poisson(phi: Field, epsilon: Field, rho: Field, boundary, *, mode: str) -> np.ndarray` 重用 Task 3 的組裝流程，成功才寫入 φ，回傳重算殘差。

- [x] 寫 `test_nonzero_initial_state`，沿用 Task 3 算例。另驗單段、ε=(1,4) 時 φ=(0,2,3) 與通量 (−2,−2)、奇異或錯誤更新不能改場、不同列尺度分別驗證。

```python
phi.assign([2, 0, 4])
r, _ = assemble_poisson(phi, epsilon, rho, (0, 9), mode=mode)
np.testing.assert_allclose(r, [2, -1, -5], atol=1e-12, rtol=1e-12)
residual = solve_poisson(phi, epsilon, rho, (0, 9), mode=mode)
np.testing.assert_allclose(phi.values, [0, 1, 9], atol=1e-12, rtol=1e-12)
np.testing.assert_allclose(residual, 0, atol=1e-12, rtol=1e-12)
```

- [x] 跑 `python3 -B -W error -m unittest tests.test_poisson_solve`，確認缺求解入口。
- [x] 用 `spsolve(J, -R)`，逐列驗 `abs(R) <= 1e-12 + 1e-10 * (abs(R0) + abs(J) @ abs(candidate))`，邊界單位 V、內點 C/m²。
- [x] 重跑同一指令與回歸，預期 OK。
- [x] 提交 `git add device/__init__.py device/poisson.py tests/test_poisson_solve.py && git commit -m "feat: validate a sparse Poisson correction before updating the field"`。

### Task 5: 網格收斂與交接

**Files:** 新增 `examples/__init__.py`、`examples/poisson_1d.py`、`tests/test_poisson_convergence.py`。更新 `README.md`、`docs/ARCHITECTURE.md`、`docs/DEVELOPMENT_STATUS.md`、`docs/DEVELOPMENT_HANDOFF.md`、`docs/decisions/README.md`、`docs/decisions/technical/TDR-0002-math.md`、`docs/decisions/scientific/SDR-0001-discretization.md`。

**Interfaces:** `examples.poisson_1d.error(n: int, mode: str) -> float` 呼叫 Task 4，`main()` 輸出三路的 E 和階數。

- [x] 寫 `test_second_order`，每種模式驗證下降及下限，另以離散正弦特徵值獨立核對 E。

```python
e8, e16, e32 = [error(n, mode) for n in (8, 16, 32)]
self.assertGreater(e8, e16)
self.assertGreater(e16, e32)
self.assertGreaterEqual(math.log2(e16 / e32), 1.8)
```

- [x] 跑 `python3 -B -W error -m unittest tests.test_poisson_convergence`，確認缺範例。
- [x] 設 x∈[0,1]、ε=1、ρ=π²sin(πx)、φ=sin(πx)，計算控制長度加權 RMS。
- [x] 跑回歸及 `python3 -B -W error -m examples.poisson_1d`，核對三路各三個網格與約二階收斂。
- [x] 提交 `git add examples/__init__.py examples/poisson_1d.py tests/test_poisson_convergence.py && git commit -m "test: verify second-order convergence across Poisson modes"`。
- [x] 記錄單位、指令、測試數、實測結果及未涵蓋項目。核對文件與差異，按 AGENTS.md 提交交接文件並核對遠端。
