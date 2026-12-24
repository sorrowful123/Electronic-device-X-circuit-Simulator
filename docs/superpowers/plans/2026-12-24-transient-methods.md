# 暫態積分法 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans.

**Goal**　同時提供四種積分法和可重跑的精度、成本對照。
**Architecture**　將電容電流與電感電壓寫成當前值增量加已知歷史項。各階段沿用 MNA，Newton 不會寫入歷史解。
**Tech Stack**　Python、SciPy、unittest、JavaScript、Playwright。
**Spec**　[已確認設計](../specs/2026-12-24-transient-methods-design.md)

## Global Constraints

保留首點 DC、後向歐拉預設與舊圖。VSVO 另案。

## Review Focus

不等步長的 BDF2、梯形歷史符號、SDIRK2 階段時間與失敗、舊 JSON 和非法方法、整流電荷積分的基準。

### 1. 積分器

- [ ] 在 tests/test_transient_methods.py 測 RC／RL 單位斜坡 0、1、3 秒，BDF2 的第一步為 0.5，第二步為 45/22。檢查梯形法首步 1/3 與後續歷史、SDIRK2 階段取樣及失敗。預設等同 be。
- [ ] 跑 python3 -B -W error -m unittest tests.test_transient_methods 觀察缺少 method。
- [ ] 修改 circuit/solver.py 的 Circuit.transient(times, *, method="be", max_iterations=80)，以 be、trap、bdf2、sdirk2 回傳 tuple[Point, ...]。計入所有階段的迭代成本。
- [ ] 重跑該模組與 tests.test_circuit、tests.test_circuit_extra 並按路徑提交。

### 2. GUI

- [ ] 在 tests/test_schematic.py 與 tests/schematic_browser.py 驗證 analysis.method、舊圖、錯誤選項、變更後清空舊解與 JSON 來回。以 unittest 分別執行確認失敗。
- [ ] 修改 gui/schematic.py、gui/static/schematic.html、schematic-data.js、schematic.js，傳遞所選方法，僅暫態顯示。
- [ ] 重跑上述測試及舊編輯器測試，確認通過並提交。

### 3. 算例

- [ ] 在 tests/test_transient_methods.py 測光滑 RC 的一／二階收斂、理想 LC 自由振盪能量與相位、整流對照。先確認缺少比較器。
- [ ] examples/rectifier.py 的 simulate 增加 method，避免套用只適用後向歐拉的電荷驗算。examples/transient_methods.py 以同一時間格比對解析值與獨立整流參考，列出線性求解次數。
- [ ] 執行 python3 -B -W error -m examples.transient_methods 與 unittest discover，檢查誤差趨勢和實際測試數，提交。獨立審查後更新操作、決策與交接文件。
