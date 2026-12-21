# 系統架構

## 目前可執行的路徑

```text
ADEngine.initialize(mode, size) → ADEngine.Var(val, idx)
  ├─ dense  → DenseADVar.ADVar       → float + NumPy 向量
  └─ 其他值 → SparseADVar.SparseADVar → float + dict[索引, 導數]
                  ↓
        運算子與數學函數 → getVal() / getDeriv(idx)
```

[入口](../ADEngine/ADEngine.py)依賴同目錄的 [Dense](../ADEngine/DenseADVar.py) 與 [Sparse](../ADEngine/SparseADVar.py)。兩者使用 SciPy 特殊函數。匯入會執行範例並修改類別狀態，請在每個案例明確初始化。[舊版 ADVar](../ADEngine/ADVar.py) 含 Python 2 語法，現行入口未依賴它。可重跑例子及介面限制見[進度](DEVELOPMENT_STATUS.md)。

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
