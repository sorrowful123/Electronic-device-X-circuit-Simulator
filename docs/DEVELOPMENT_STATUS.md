# 開發進度

更新日期 2026-12-21。[M0 計畫](superpowers/plans/2026-12-21-m0-adengine.md)已核准，採方案 A，以下盤點為實作前基準。短期任務看[交接](DEVELOPMENT_HANDOFF.md)，設計狀態看[決策](decisions/README.md)。

| 里程碑 | 實作與驗證 | 尚缺 |
| --- | --- | --- |
| M0 自動微分 | 部分實作，已重現失敗基準 | 依計畫建立可重跑測試，逐項處理匯入、設定、比較、維度及數值穩定性 |
| M1 Mesh、Field、DOF | 未實作 | 資料結構、索引與邊界契約 |
| M2 一維 Poisson | 未實作 | 解析解與網格收斂驗證 |
| M3 一維 PN 漂移擴散 | 未實作 | [設計草案](superpowers/specs/2026-12-21-device-mvp-design.md)待審閱。熱平衡、正逆偏、SRH 驗證尚未執行 |
| M4–M6 二維矩形、三角 Poisson 與動態細分 | 未實作 | 通量守恆、誤差及細分前後比較 |
| GPU、電路、緊湊模型與神經網路、Mixed-Mode | 研究或設計階段 | 有方向，沒有對應的可執行模組 |
| 雪崩崩潰 | 延後 | MVP 後的進階挑戰 |

## M0 執行紀錄

- M0-1　匯入、模式驗證與獨立 ADContext 完成，6 項測試通過。

- M0-2　逐分量比較、Dense 維度防護與一般運算回歸，累計 15 項通過。

- M0-3　aux1、aux2 共用穩定公式，累計 19 項通過。

## 可重現驗證

從倉庫根目錄執行。已用 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0 驗證，這些是實測版本。專案尚未鎖定依賴，無常駐服務。使用未開啟最佳化的 Python 以保留斷言。

```sh
(
cd ADEngine && python3 -B - <<'PY'
from ADEngine import ADEngine as AD
for mode in ("dense", "sparse"):
    AD.initialize(mode=mode, size=2)
    x, y = AD.Var(2., idx=0), AD.Var(3., idx=1)
    f = x*x + x*y
    result = (f.getVal(), f.getDeriv(0), f.getDeriv(1))
    assert result == (10., 7., 2.), (mode, result)
    print(mode, result)
PY
)
```

- 最近重跑兩種模式都得到函數值 10、偏導數 7 和 2。這只覆蓋一個多項式。
- 根目錄 `python3 -B -m unittest discover -v` 在上述環境得到 0 項測試、退出碼 5。尚無正式套件測試或 CI。先前臨時檢查的 28 項一般運算未存為測試檔，不能當成持續驗證。
- 功能完成時記錄日期、程式碼版本、工作目錄、命令、預期與實際結果。保留失敗及未跑的項目，實作與驗證分開標示。

## M0 計畫審閱前的基準

在記憶體中執行 9 個 unittest 測試方法，多項式一項通過，其餘 8 項合計 14 個失敗（含子案例），退出碼 1。下表供核對預期行為，正式測試仍待寫入 `tests/`。

| 條件 | 觀察結果 | 失敗數 |
| --- | --- | --- |
| 根目錄與模組目錄分別匯入，新變數應採 Sparse | 根目錄找不到依賴，模組目錄得到 Dense | 2 |
| `initialize('typo')` | 接受未知模式，回退到 Sparse | 1 |
| 兩模式的零值自比，以及 `z + 1e12` 與 `2*z + 1e12` 比較，z 為值 0、導數 1 | 拒絕相等零值，卻接受不同斜率 | 4 |
| Dense 長度 1 與 2 相加 | 發生廣播 | 1 |
| 兩模式的 aux1、aux2 在 400 的導數，溢位警告視為失敗 | Dense 觸發 RuntimeWarning，Sparse 發生 OverflowError | 4 |
| 兩模式查找 bernoulli、expm1 | 各缺兩個新介面，每模式計一次 | 2 |

另以 80 位與 160 位 Decimal 計算計畫所列非零點的參考結果，轉成雙精度後一致。任務 4 的獨立解析方向導數為 −1.5563578227225279，步長 10⁻⁶ 的中心差分為 −1.5563578227295594。兩者正規化誤差約 4.52 × 10⁻¹²，尚待實際 AD 結果比對。

## 已知限制與重現線索

| 編號 | 現象 | 位置 |
| --- | --- | --- |
| BUG-001、007 | Python 3 解析到 `print a` 失敗。舊版純量 cos 分支呼叫 sin | [ADVar.py](../ADEngine/ADVar.py) |
| BUG-002、003 | 從根目錄匯入 `from ADEngine.ADEngine import ADEngine` 找不到 SparseADVar。在模組目錄匯入後模式變為 dense、size 100 | [ADEngine.py](../ADEngine/ADEngine.py) |
| BUG-004 | 導數種子為 1 時，aux1(400)、aux2(400) 的 Dense 導數溢位後為負零，Sparse 拋 OverflowError | [Dense](../ADEngine/DenseADVar.py) 與 [Sparse](../ADEngine/SparseADVar.py) |
| BUG-005 | 零值變數 z 自比，兩模式的 `z.derivApproxEq(z)` 都回傳 False | 同上 |
| BUG-006 | Dense 長度 1 和 2 的導數向量可被廣播相加，存在無聲錯誤風險 | Dense 算術運算 |

另需界定未知模式回退、兩模式的次方支援差異，以及 `mapADVar` 多對一時的覆寫行為。這些都尚未修正。
