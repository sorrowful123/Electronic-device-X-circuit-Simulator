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

### 一維元件資料

從 [device](../device/__init__.py) 匯入以下三個類別。[可執行範例](../README.md)示範兩條線段如何共用頂點。

| 類別 | 保存的資料 | 給求解器的介面 |
| --- | --- | --- |
| [Mesh1D](../device/mesh.py) | 固定、嚴格遞增的座標，逐段區域及左右接觸標記 | `edge_vertices(i)` 回傳 (i, i+1)。`edge_lengths`、`control_lengths` 以 m 計，不含截面積 |
| [Field](../device/field.py) | 同一網格上頂點或線段的一維 float64 純量場。單位只作標記 | `values` 是唯讀檢視，`assign()` 先驗證整組值再更新。位置、角色不隨更新改變 |
| [DofMap](../device/dof.py) | 按宣告順序為各 `unknown` 場分配從 0 開始的連續欄號，場內按實體編號排列 | `index(name, entity)` 與 `key(column)` 互查。`local(keys)` 按局部 AD 的順序取回全域欄號，保留重複項 |

同一個 `DofMap` 中的場必須共用同一個網格物件，名稱不得重複。`parameter` 與 `derived` 不占欄號。材料交界共用幾何頂點，每個頂點未知場在該處只有一個值。跨材料拆分、Dirichlet 方程與全域累加尚未實作。見 [TDR-0003](decisions/technical/TDR-0003-mesh.md)。

## 目標與責任邊界

```text
Mixed-Mode Simulation
├── Circuit Simulator              電路元件、拓撲與方程建構
├── Compact Model & Neural Network 緊湊模型、製程樣本與 PyTorch
└── Device Simulator               網格、材料、場、物理模型及離散化
```

三個分支可以單獨開發及驗證。電路與元件求解共用數學核心。訓練模型可獨立執行，CPU 元件案例應可在無 PyTorch、無 GPU 的環境執行。詳見 [TDR-0001](decisions/technical/TDR-0001-architecture.md)。

| 路徑 | 預期資料流 | 仍需決定 |
| --- | --- | --- |
| 元件 | Mesh + Field → 離散方程 → 局部殘差與導數 → 全域組裝 → 求解 → 更新場 | [網格細分與 GPU 策略](decisions/technical/TDR-0003-mesh.md) |
| 電路 | 元件與拓撲 → 方程貢獻 → 全域組裝 → 電壓、電流 | 方程建構法，MNA 僅為候選 |
| 共用數學 | 自由度編號 → 局部微分 → 殘差與 Jacobian 組裝 → 線性或非線性求解 | [求解器、尺度化與索引契約](decisions/technical/TDR-0002-math.md) |
| 模型與資料 | 製程參數 → 緊湊模型 → 樣本與偏壓資料 → 訓練與分布驗證 | [VAE 的表示方式](decisions/scientific/SDR-0003-variation.md) |
| 耦合 | 電路電位 → 接觸邊界 → 元件端點電流及其導數 → 更新電路方程 | 符號、端點 API、耦合策略 |

上表只表達目標責任。目錄名稱、API、求解順序與驗收細節以後續核准的設計及實際實作為準。
