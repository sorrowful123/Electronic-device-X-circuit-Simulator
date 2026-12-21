# 開發進度

盤點日期 2026-12-21。程式碼基準 `d4cd5f6`，設計草案提交 `a95cd9d`，兩者的 `ADEngine/` 內容相同。這是已核對的基準，最新提交請用 Git 查詢。短期任務看[交接](DEVELOPMENT_HANDOFF.md)，設計狀態看[決策](decisions/README.md)。

| 里程碑 | 實作與驗證 | 尚缺 |
| --- | --- | --- |
| M0 自動微分 | 部分實作。兩種模式的基本例子已核對 | 回歸測試、數值穩定性、匯入與狀態隔離 |
| M1 Mesh、Field、DOF | 未實作 | 資料結構、索引與邊界契約 |
| M2 一維 Poisson | 未實作 | 解析解與網格收斂驗證 |
| M3 一維 PN 漂移擴散 | 未實作 | [設計草案](superpowers/specs/2026-12-21-device-mvp-design.md)待審閱。熱平衡、正逆偏、SRH 驗證尚未執行 |
| M4–M6 二維矩形、三角 Poisson 與動態細分 | 未實作 | 通量守恆、誤差及細分前後比較 |
| GPU、電路、緊湊模型與神經網路、Mixed-Mode | 研究或設計階段 | 有方向，沒有對應的可執行模組 |
| 雪崩崩潰 | 延後 | MVP 後的進階挑戰 |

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

## 已知限制與重現線索

| 編號 | 現象 | 位置 |
| --- | --- | --- |
| BUG-001、007 | Python 3 解析到 `print a` 失敗。舊版純量 cos 分支呼叫 sin | [ADVar.py](../ADEngine/ADVar.py) |
| BUG-002、003 | 從根目錄匯入 `from ADEngine.ADEngine import ADEngine` 找不到 SparseADVar。在模組目錄匯入後模式變為 dense、size 100 | [ADEngine.py](../ADEngine/ADEngine.py) |
| BUG-004 | 導數種子為 1 時，aux1(400)、aux2(400) 的 Dense 導數溢位後為負零，Sparse 拋 OverflowError | [Dense](../ADEngine/DenseADVar.py) 與 [Sparse](../ADEngine/SparseADVar.py) |
| BUG-005 | 零值變數 z 自比，兩模式的 `z.derivApproxEq(z)` 都回傳 False | 同上 |
| BUG-006 | Dense 長度 1 和 2 的導數向量可被廣播相加，存在無聲錯誤風險 | Dense 算術運算 |

另需界定未知模式回退、兩模式的次方支援差異，以及 `mapADVar` 多對一時的覆寫行為。這些都尚未修正。
