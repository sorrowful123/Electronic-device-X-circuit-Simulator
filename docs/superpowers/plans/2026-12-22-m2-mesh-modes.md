# M2 一維網格模式 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal**　讓一維使用者以 GSS 式參數、規則或自適應重算控制網格。

**Architecture**　Python 唯一建網，GUI 只編輯實體區間和設定。求解器接收各輪新建的 Mesh1D 及場。預覽與求解使用同一初始生成流程。

**Tech Stack**　Python、NumPy、SciPy、原生 JS、unittest、Playwright。

**Spec**　[三種網格模式](../specs/2026-12-22-m2-mesh-modes-design.md)

## Global Constraints

- 16,384 段上限。舊案例保留原語義，端點與區域邊界精確保留。
- 不改 M2 矩陣與 AD。規則衝突與停止原因須可判讀。

## Review Focus

- 接近 1 的公比與反向細分都保留正間距。
- 首尾間距無法整除時可核對實際值。
- 在同色區域與非均勻交界改網，電荷仍守恆。
- 電位差為零的含電荷段仍需檢查內部。
- 超過上限不能新增成功紀錄或套用舊網格色帶。

### Task 1: 分段與布點規則

**Files**　新增 `device/meshing.py`、`tests/test_meshing.py`。

**Interfaces**　`graded(a,b,*,count=None,ratio=1.,h1=None,h2=None,limit=16384)` 及 `allocate(widths,target,minimum,power)` 回傳座標或段數陣列。以 `refine` 保留舊頂點，`smooth` 檢查每對相鄰間距。

- [x] 測試 1、2、4 和反向配置、首尾微調、無效數字、近均勻與 50 / 5 / 50。
- [x] 執行 `python3 -B -W error -m unittest tests.test_meshing`，先確認缺少實作。
- [x] 實作等比配置、下限與最大餘數法，為細分檢查段數和精度。
- [x] 重跑上列測試並在通過後提交這組檔案。

### Task 2: 建網、預覽與求解

**Files**　新增 `gui/meshing.py`、`tests/test_mesh_modes.py`，修改 `gui/poisson.py`、`gui/server.py`。

**Interfaces**　`solve_case(data)` 延伸 mesh 選項 manual、rules、adaptive，`meshOptions` 保存區間、規則和限制。POST /api/mesh 僅預覽初始網格。

- [x] 用 `python3 -B -W error -m unittest tests.test_mesh_modes` 重現新模式不被接受，包含多區、積分、解析解、預算與回合耗盡。
- [x] 將區間展開成線段，在每輪建立新場、重算固定源並保留迭代摘要。
- [x] 比較三路微分結果、頂點數與預覽，重跑上列測試後提交。

### Task 3: 操作介面及交接

**Files**　新增 `gui/static/meshing.js`，修改 `gui/static/` 下的 index.html、app.js、paint.js、plot.js、style.css 及 `gui/server.py`、`tests/gui_browser.py`。

**Interfaces**　沿用既有 JSON、CSV、紀錄和色票。新設定額外包含 meshOptions。

- [x] 在 `python3 -B -m tests.gui_browser` 確認新選項缺失，加入三模式、預覽、匯入、超限、色帶和窄螢幕的操作驗收。
- [x] 加入分區參數編輯、預覽與每輪摘要，驗證舊檔仍可重載。
- [x] 瀏覽器驗收後執行 `python3 -B -W error -m unittest discover`，預期無失敗。
- [x] 檢查實際差異與文件連結，更新 README、決策、進度與交接，提交並按 AGENTS.md 推送 work。
