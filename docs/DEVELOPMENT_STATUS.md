# 開發進度

更新日期 2026-12-22。M0、M1 與 M2 一維 CPU 版已完成。短期任務看[交接](DEVELOPMENT_HANDOFF.md)，設計狀態看[決策](decisions/README.md)。

| 里程碑 | 實作與驗證 | 尚缺 |
| --- | --- | --- |
| M0 自動微分 | 計畫內 25 項測試通過，覆蓋 BUG-002～006 | 舊版與一般次方差異見文末。全域組裝見 M2 |
| M1 Mesh、Field、DOF | [一維第一版](superpowers/specs/2026-12-22-m1-mesh-1d-design.md)已完成，新增 20 項測試 | [分區延至一維 Poisson 開工後](decisions/technical/TDR-0003-mesh.md)，材料側拆分與二維擴充待設計 |
| M2 一維 Poisson | [組裝方案 C](decisions/technical/TDR-0002-math.md)與[一維設計](superpowers/specs/2026-12-22-m2-assembly-poisson-1d-design.md)已實作，新增 28 項，三路均達二階 | 固定電荷、兩端定電位，尚未比較 AD 效能或分區 |
| M3 一維 PN 漂移擴散 | 未實作 | [設計草案](superpowers/specs/2026-12-21-device-mvp-design.md)待審閱。熱平衡、正逆偏、SRH 驗證尚未執行 |
| M4–M6 二維 Poisson 與動態細分 | [矩形四元樹與 CPU／GPU 實測納入 MVP](decisions/scientific/SDR-0005-rectangular-poisson.md)，尚未實作或量測 | 先對照矩形求解速度與準確度，再評估四元樹三角化。保留三角 Poisson 基準 |
| GPU 分區、電路、緊湊模型與神經網路、Mixed-Mode | 研究或設計階段 | 有方向，沒有對應的可執行模組 |
| 雪崩崩潰 | 延後 | MVP 後的進階挑戰 |

## M2 一維驗證

從 `work@59e749a` 依[實作計畫](superpowers/plans/2026-12-22-m2-assembly-poisson-1d.md)先跑各組失敗測試，再實作及回歸。程式與範例基準 `d4b8070`。Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。根目錄全套 M0 25 項、M1 20 項、M2 28 項，共 73 項通過，無失敗、錯誤或跳過，退出碼 0。[README](../README.md) 三個 Python 範例均可獨立執行。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -W error -m examples.poisson_1d
```

| 測試 | 項數 | 已驗證 |
| --- | ---: | --- |
| [數值組裝](../tests/test_assembly.py) | 7 | 2×3 重複索引得 R₀=5、J₀=(7,0,14)。跨塊反序、空欄、快照、拒絕部分寫入與溢位 |
| [AD 轉換](../tests/test_assembly_ad.py) | 4 | Dense 重複欄相加，Sparse 全域鍵 2 和 10000，空導數、非法映射 |
| [方程](../tests/test_poisson.py) | 7 | x=(0,1,3) m、ε=1 F/m、ρ=−2 C/m³，φ=(0,1,9) V 時內列為 (−1,1.5,−0.5) F/m²，將內點改為 1.25 V 得殘差 0.375 C/m²。另驗端點替換前抵消、單位與異常輸入 |
| [求解](../tests/test_poisson_solve.py) | 8 | 初值 (2,0,4) V 經一次修正 (−2,1,5) V 得 (0,1,9) V。ε=(1,4) F/m、ρ=0、端點 (0,3) V 得 (0,2,3) V，兩段通量均 −2 C/m²。另驗單段、100 nm 尺度、逐列容差，模擬奇異警告和不合格更新時原場不變 |
| [正弦解](../tests/test_poisson_convergence.py) | 2 | 三路誤差皆逐次降低，符合 [SDR-0001](decisions/scientific/SDR-0001-discretization.md) 正弦特徵值公式，絕對差 ≤ 10⁻¹² V |

非解狀態 φ=(2,0.25,4) V、ε=(1,4) F/m、ρ=−2 C/m³，方向 v=(0.5,−1.5,2) V。各列以 1 V 或 1 C/m² 為基準，三路皆得 Jv=(0.5,−9,2)。步長 10⁻⁶ 的中心差分正規化最大差約 4.11×10⁻¹¹，低於 10⁻⁵。

[CPU 範例](../examples/poisson_1d.py)的解析偏導、DenseAD、SparseAD 在下列精度一致。計算誤差使用控制長度加權。此處只比正確性，尚無耗時或加速比。

| 等長段數 | RMS 電位誤差 (V) | log₂(E粗 / E細) |
| ---: | ---: | ---: |
| 8 | 9.1575608285×10⁻³ | — |
| 16 | 2.2761515840×10⁻³ | 2.008367 |
| 32 | 5.6821522629×10⁻⁴ | 2.002087 |

## M1 一維驗證

依 [M1 計畫](superpowers/plans/2026-12-22-m1-mesh-1d.md)逐項先跑失敗測試，再實作。程式基準為 `work@b987b73`。從倉庫根目錄執行下列指令，M1 共 20 項，全套含 M0 共 45 項。兩次均全數通過，無失敗、錯誤或跳過，退出碼 0。另驗 [README](../README.md) 兩個範例與舊版入口範例均可執行。

```sh
python3 -B -W error -m unittest tests.test_mesh tests.test_field tests.test_dof -v
python3 -B -W error -m unittest discover -v
```

| 測試 | 項數 | 已驗證 |
| --- | ---: | --- |
| [Mesh1D](../tests/test_mesh.py) · `fa3461c` | 9 | x=(0,1,3) m 的控制長度為 (0.5,1.5,1) m。另驗單段、總長、區域與接觸標記、非法幾何及索引 |
| [Field](../tests/test_field.py) · `baf66dc` | 5 | 頂點與線段場、資料複製、唯讀檢視、更新失敗時原值不變 |
| [DofMap](../tests/test_dof.py) · `f407ee0` | 6 | 保留端點、跳過參數和衍生量、正反查與局部順序。兩段的 Dense AD 電位斜率為 1、4 V/m，對左右電位的偏導分別為 (−1,1)、(−0.5,0.5) m⁻¹ |

計數包含審查後在 `b987b73` 補強的測試。拒絕遮罩缺值、誤作數值或索引的時間差，以及無法精確折半的極小段長。若 u 是最小正雙精度數，3u 折半會捨入至 2u，兩半合計將多出 u。

另以獨立檢查列舉從 0 m 開始、1 到 6 段、每段長度取 1、2 或 5 m 的 1,092 組網格。由相鄰頂點的中點及兩個端點求各控制區間長度，與實作逐項及總長比較，差值均為 0 m。各配一個頂點與線段未知場，反序查欄號和逐欄反查也都吻合。此檢查未列入 45 項，未驗全域組裝或求解。

## 改網研究核對

2026-12-22 從 `work@7efe102` 收尾，以 Python `fractions.Fraction` 獨立核對下列無因次算例。條件與手算基準見各連結，臨時檢查未加入 45 項測試。此次僅補文件，未實作改網或求解器。

- [控制體積轉移](decisions/scientific/SDR-0006-control-volume-transfer.md)　按中點建立區間，與 `Mesh1D.control_lengths` 吻合。交集表的列和、欄和及常數場均通過。粗化與再細分的總量誤差均為 0，峰值由 5 變 3。只保留原頂點值則總量由 7 變 3。
- [三角形與葉格](decisions/scientific/SDR-0001-discretization.md#合併中點後的跨格反例)　重算 ADM 面積 1，重心 (2/3,1) 恰在格線。以 y=1 切開後面積各 1/2，格線兩側的兩個測試點均在 ADM 內。
- [矩形粗細介面](decisions/scientific/SDR-0005-rectangular-poisson.md)　重算下節 72 組。24 組切向線性場各有兩個子面出錯，其餘 48 組子面正確。出錯時每單位長度的通量誤差絕對值固定為 1/3。

## 二維研究驗證

2026-12-22 核對 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md) 的矩形粗細介面反例。把座標和子面長度同乘 h=2⁻ᵏ（k=0…5），測四個法向與 φ=1、1+x、1+y。以有理數比較直接格心差分與精確通量，72 組的整面總量皆吻合，但 144 個子面中有 48 個出現 ±h/3 的誤差。這是候選公式的反例，未執行 Poisson 求解。

同日的[三角形接縫研究與重現條件](decisions/scientific/SDR-0001-discretization.md)分為以下三組。獨立實驗未計入 M1 或二維 Poisson 驗收，版本庫保留模板表、幾何與數值基準，未納入實驗腳本。

- 熱平衡製造解比較三種接法、五種解析度及四種電位分布。
- 兩種過渡模板各驗 16 種遮罩。3×3 根格的 512 種單層細分各跑兩種模板，1,024 組通過幾何與線性場檢查。
- 細側合併與粗側重切各取五種解析度，十組均通過逐格、逐片面積核對。最小案例另查兩種接法各六個點。參考[跨格示意圖](decisions/technical/figures/quadtree-stitching.svg)。

## M0 驗證基準

從倉庫根目錄執行，實測 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。尚未鎖定依賴或建立 CI。以 `git log -1 -- ADEngine` 查引擎實作版本。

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

兩種 AD 的方向導數均為 −1.5563578227225277，中心差分為 −1.5563578227295594，正規化誤差約 4.52 × 10⁻¹²，低於 10⁻⁵。[SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md) 記錄無因次測試式與數值界限。M0 僅驗局部導數，一維 Poisson 全域 Jacobian 見 M2。PN 接面仍待驗證。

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
