# 共用預條件器管理 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在共用線性求解入口使用可重建、重用與回復的預條件器。

**Architecture:** 每個求解器實例持有一份快取。上層流程決定何時開始、拒絕或接受試步，管理器只負責線性求解與快取狀態。保留 M5 筆記本作獨立對照。

**Tech Stack:** Python、NumPy、SciPy、unittest、既有 M5 FGMRES。

**Spec:** [共用預條件器管理](../specs/2026-12-26-preconditioner-design.md)

## Global Constraints

- 沿用 `linear_solver(A, b)`，維持預設直接法、一般回呼及各物理驗收條件。
- CPU 單實例依序使用，暫不改 GPU、GUI、建網、端點草案或積分公式。
- 算子使用當前值。按需重用失敗只重建重試一次。回復快取時仍計入已做的工作。

## Review Focus

- 同尺寸換連接，強制重建。
- 原地改值，與建立時的副本比較，避免連續小變化掩蓋累積漂移。
- 重試仍失敗，保留上次成功的分解與迭代紀錄。
- PN 電流驗收失敗，不能留下未接受工作的快取。
- VSVO 半步與輸出取樣不得改變正式步的重建決策。

---

### Task 1: 可選的預條件器與重用策略

**Files:** 新增 `assembly/preconditioner.py`、`tests/test_preconditioner.py`，匯出至 `assembly/__init__.py`。

**Interfaces:** 接受 `iterate(matvec, b, apply, *, rtol) -> (x, stats)` 和 `build(A) -> apply`。提供 `PreconditionedSolver(iterate, build, *, policy="always", threshold=60, change_tol=None, rtol=1e-10)`，實例可直接作為 `linear_solver`，另提供 `invalidate()`。

- [x] 先寫 `test_structure`、`test_drift`、`test_retry`、`test_matrix_free`。用 ILU 或 Block Jacobi 解已知系統，檢查工作量及真實殘差。

```python
# 同尺寸新連接、舊值原地累積變更 6% 再到 12%（門檻 10%）
self.assertEqual(structure_reasons, ["initial", "structure"])
self.assertEqual(drift_reasons, ["initial", "reuse", "change"])
self.assertEqual(retry_reasons, ["reuse", "retry"])
np.testing.assert_allclose(A @ x, b, atol=1e-10)
```

- [x] 執行 `python3 -B -W error -m unittest tests.test_preconditioner -v`，確認缺少管理器。
- [x] 支援 `always`、`frozen`、`on_demand`。比對 CSR 結構。按需比較上次迭代數及選填的係數相對變化。純算子換實例須重建，隱藏重排由上層明確失效。保留最近呼叫的嘗試原因及累積工作量。
- [x] 重跑上述命令，確認成功與失敗路徑通過，核對只含此步變更後提交。

### Task 2: 讓求解流程界定試步

**Files:** 修改 `assembly/preconditioner.py`、`device/pn_solver.py`、`device/poisson.py`、`device/plane.py`、`circuit/solver.py`、`circuit/adaptive.py`，擴充 `tests/test_preconditioner.py`。

**Interfaces:** `solver_trial(solver, *, temporary=False)` 可巢狀使用。正常返回保留結果，例外、`trial.reject()` 或暫用範圍回復進入時快取。普通回呼及直接法不需實作此介面。

- [x] 寫 `test_failed_bias`、`test_rejected_step`、`test_output_probes`；覆蓋 PN 失敗、VSVO 拒步、半步與額外取樣。

```python
self.assertEqual(after_failure, "reuse")
self.assertGreater(run.rejected, 0)
self.assertEqual(dense.accepted, coarse.accepted)
self.assertAlmostEqual(dense.points[-1].voltage["out"], coarse.points[-1].voltage["out"])
```

- [x] 重跑 Task 1 測試命令，確認試步失敗未回復。
- [x] 在物理驗收及電路時間步外圍使用試步範圍，SDIRK2 包住兩個階段，VSVO 的半步、取樣用暫用範圍。確認外層仍可獨立決定拒步。
- [x] 執行 `python3 -B -W error -m unittest discover -q` 與 `python3 -B -W error -m tests.pn_convergence`。比對 M5 的係數突變與換序案例，記錄建立次數、迭代及誤差於 `docs/DEVELOPMENT_STATUS.md`。更新架構、決策與交接，檢查差異後按路徑提交。
