# 開發進度

更新日期 2026-12-22。[M0 計畫](superpowers/plans/2026-12-21-m0-adengine.md)已按方案 A 實作。短期任務看[交接](DEVELOPMENT_HANDOFF.md)，設計狀態看[決策](decisions/README.md)。

| 里程碑 | 實作與驗證 | 尚缺 |
| --- | --- | --- |
| M0 自動微分 | 計畫內 25 項測試通過，覆蓋 BUG-002～006 | 舊版、一般次方與全域組裝不在本輪範圍 |
| M1 Mesh、Field、DOF | 已確認[一維優先](decisions/technical/TDR-0003-mesh.md)，[第一版設計](superpowers/specs/2026-12-22-m1-mesh-1d-design.md)待審閱 | 一維資料結構、索引與邊界契約 |
| M2 一維 Poisson | 未實作 | 解析解與網格收斂驗證 |
| M3 一維 PN 漂移擴散 | 未實作 | [設計草案](superpowers/specs/2026-12-21-device-mvp-design.md)待審閱。熱平衡、正逆偏、SRH 驗證尚未執行 |
| M4–M6 二維 Poisson 與動態細分 | [矩形四元樹與 CPU／GPU 實測納入 MVP](decisions/scientific/SDR-0005-rectangular-poisson.md)，尚未實作或量測 | 先對照矩形求解速度與準確度，再評估四元樹三角化。保留三角 Poisson 基準 |
| GPU 分區、電路、緊湊模型與神經網路、Mixed-Mode | 研究或設計階段 | 有方向，沒有對應的可執行模組 |
| 雪崩崩潰 | 延後 | MVP 後的進階挑戰 |

2026-12-22 核對 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md) 的矩形粗細介面反例。把座標和子面長度同乘 h=2⁻ᵏ（k=0…5），測四個法向與 φ=1、1+x、1+y。以有理數比較直接格心差分與精確通量，72 組的整面總量皆吻合，但 144 個子面中有 48 個出現 ±h/3 的誤差。這是候選公式的反例，未執行 Poisson 求解。

同日的[三角形接縫研究與重現條件](decisions/scientific/SDR-0001-discretization.md)分為以下三組。獨立實驗未計入 M1 或二維 Poisson 驗收，版本庫保留模板表、幾何與數值基準，未納入實驗腳本。

- 熱平衡製造解比較三種接法、五種解析度及四種電位分布。
- 兩種過渡模板各驗 16 種遮罩。3×3 根格的 512 種單層細分各跑兩種模板，1,024 組通過幾何與線性場檢查。
- 細側合併與粗側重切各取五種解析度，十組均通過逐格、逐片面積核對。最小案例另查兩種接法各六個點。參考[跨格示意圖](decisions/technical/figures/quadtree-stitching.svg)。

## M0 驗證

從倉庫根目錄執行，實測 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。尚未鎖定依賴或建立 CI。以 `git log -1 -- tests ADEngine` 查實作與測試版本。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -W error ADEngine/ADEngine.py
```

2026-12-21 在 `work@33775d2` 重跑，兩條指令退出碼均為 0。共 25 項通過，無失敗、錯誤或跳過。以下以測試方法計數，含兩種模式及多個子案例。

| 測試 | 項數 | 驗證內容 |
| --- | ---: | --- |
| [入口](../tests/test_engine.py) | 7 | 兩種匯入路徑、無副作用、獨立設定、拒絕未知模式、多項式值與偏導為 (10, 7, 2) |
| [導數](../tests/test_derivatives.py) | 10 | 零值、大常數、逐分量誤差、純量及 Dense 維度、解析導數 |
| [輔助函數](../tests/test_auxiliary.py) | 4 | aux1、aux2 值與斜率，含零點、切換點以及 ±400、±710、±744 到 ±752.449 的次正規數案例與 ±1000 |
| [通量數學](../tests/test_flux_math.py) | 4 | Bernoulli、expm1、非單位種子、局部方向導數 |

兩種 AD 的方向導數均為 −1.5563578227225277，中心差分為 −1.5563578227295594，正規化誤差約 4.52 × 10⁻¹²，低於 10⁻⁵。[SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md) 記錄無因次測試式與數值界限。尚未驗證全域 Jacobian 或 PN 接面。

獨立審查後已補測 Dense 直接建構的二維 size、可變 mode 與布林 size。另對兩模式補測 aux1(750.5) 和 B(747.9) 等案例。這些位置若用捨入後的函數值計算斜率，結果會相差一個最小浮點刻度，現已分開捨入。

## 修正前的基準

`work@3cf0bba` 尚無正式測試，探索結果為 0 項、退出碼 5。在記憶體中執行 9 個 unittest 測試方法，多項式一項通過，其餘 8 項合計 14 個失敗（含子案例），退出碼 1。下表僅記錄修正前的行為。

| 條件 | 觀察結果 | 失敗數 |
| --- | --- | --- |
| 根目錄與模組目錄分別匯入，新變數應採 Sparse | 根目錄找不到依賴，模組目錄得到 Dense | 2 |
| `initialize('typo')` | 接受未知模式，回退到 Sparse | 1 |
| 兩模式的零值自比，以及 `z + 1e12` 與 `2*z + 1e12` 比較，z 為值 0、導數 1 | 拒絕相等零值，卻接受不同斜率 | 4 |
| Dense 長度 1 與 2 相加 | 發生廣播 | 1 |
| 兩模式的 aux1、aux2 在 400 的導數，溢位警告視為失敗 | Dense 觸發 RuntimeWarning，Sparse 發生 OverflowError | 4 |
| 兩模式查找 bernoulli、expm1 | 各缺兩個新介面，每模式計一次 | 2 |

BUG-002、003 是匯入問題，BUG-004 是輔助函數溢位，BUG-005 是近似比較，BUG-006 是維度廣播。以上均有回歸測試。

## 尚未處理

- 雙精度下溢（交接時另行重現，未計入上述 25 項）　令 `z = ctx.Var(0., 0)`，Dense 與 Sparse 的 `aux2(746 + 3*z).getDeriv(0)` 均得 `-0.0`。純量斜率先捨入為零，再乘種子 3。以 80 位 Decimal 計算 `t = exp(−746)` 和 `−3t/(1+t)²`，最後才轉成雙精度則得 `-5e-324`。兩者相差一個最小次正規數。
- BUG-001、007　[舊版 ADVar.py](../ADEngine/ADVar.py) 含 Python 2 的 `print a`，舊純量 cos 分支呼叫 sin。現行入口未載入它。
- 一般次方的定義域與模式差異尚未統一。`mapADVar` 多對一採覆寫，不能用於累加相鄰元素。尚未定義跨模式運算。
