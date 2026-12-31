# 第十五輪 MOS CVAE 實驗｜在同一個工作點加入跨導

2026-12-31 · `compact-ml` · [九頁報告](figures/cvae-anchor-gm/CVAE-ID-gm.pdf) · [Colab](../examples/mos_cvae/MOS_CVAE_ID_GM.ipynb) · [程式](../examples/mos_cvae/anchor_gm.py) · [上輪單顆與製程變異實驗](mos-ann-sigmoid.md)

**同一個工作點多給 Encoder 一個 $g_m$，能改善個別元件電流差異的預測。** 對照 A 只看 $I_D$、B 看 $I_D$ 和 $g_m$。兩批測試、兩種 Decoder、三個配對種子的差異分數全部上升。對 64 顆新元件，兩種網路的高汲極偏壓輸出電導誤差也都上升。這是固定設計、理想觀測下的試驗，尚未證明能改善電路收斂。

## 工作電壓範圍

固定 V1.1 內在 NMOS，$W=10$ µm、$L=0.55$ µm、$T=300.15$ K，源極接地。

- **Encoder** 對每顆只觀測 $V_{GS}=1.5$ V、$V_{DS}=1.8$ V、$V_{SB}=0$ V，同一個觀測用於預測整條曲線。
- **Decoder** 每顆有 1,024 組訓練查詢。以擾亂的 Sobol 序列在三個電壓分量各 0 到 3.3 V 內取樣。256 組把 $V_{GS}$ 上限降低至 1.5 V，另 256 組把 $V_{DS}$ 上限降低至 0.15 V，其餘 512 組使用完整範圍。下表是實際取到的分量極值，不能將它們全視為同一個偏壓點。
- **驗證及測試** 驗證另用 192 組偏壓。測試固定 $V_{SB}=0.5$ V，在 $V_{DS}=0.05,0.7,1.8$ V 下掃 $V_{GS}$，另固定 $V_{GS}=2.5$ V 掃 $V_{DS}$。四條皆含 0、3.3 V 兩端，各 129 點。三份偏壓互不重疊，觀測點也不在其中。

| 分量 | 最低 (V) | 最高 (V) | 超過 3.3 V 的點數 |
|---|---:|---:|---:|
| $V_{GS}$ | 0.001470 | 3.298606 | 0 |
| $V_{DS}$ | 0.000116 | 3.294176 | 0 |
| $V_{SB}$ | 0.002268 | 3.298529 | 0 |
| $V_{BS}$ | −3.298529 | −0.002268 | 0 |
| $V_{GB}$ | 0.031736 | 6.527654 | 436 |
| $V_{DB}$ | 0.039599 | 6.433107 | 390 |

因為 $V_{GB}=V_{GS}+V_{SB}$、$V_{DB}=V_{DS}+V_{SB}$，即使三個分量都在設計範圍，端點間的電壓差仍可能超過 3.3 V。本輪維持既有偏壓，以便歸因。這些是合成資料，實體元件的安全工作電壓和這些偏壓下的模型有效性均需另查。

[1,024 個工作點](figures/cvae-anchor-gm/train-bias.csv) · [範圍統計](figures/cvae-anchor-gm/ranges.csv) · [每顆元件的觀測與差分驗證](figures/cvae-anchor-gm/anchors.csv)

![觀測與查詢電壓](figures/cvae-anchor-gm/voltage.png)

## 如何做到配對

| 實驗 | A 組 | B 組 |
|---|---|---|
| 觀測量 | $I_D$ | 同一點的 $I_D,g_m$ |
| CSV 的 `task` | `V` | `Vgm` |
| Encoder | 7 → 32 → 32 → 8 | 8 → 32 → 32 → 8 |
| Encoder 參數 | 1,576 | 1,608 |

沿用上輪的 Decoder 代號。CSV 的 `arm=B` 指 256 × 3 Tanh，`arm=D` 指 128 × 9 殘差 Tanh，兩個 Decoder 都分別測試 A、B 兩組觀測。每組以 21、22、23 三個種子重訓。

七維輸入包含以訓練集標準化的 $\operatorname{asinh}(I_D/10^{-12})$、相對源極的三個端點電壓、溫度與兩個幾何條件。新增的第八維為

$$
x_8=\frac{g_m^{\rm obs}-\operatorname{mean}_{\rm train}(g_m^{\rm obs})}
{\operatorname{std}_{\rm train}(g_m^{\rm obs})},\qquad
g_m^{\rm obs}=\left.\frac{\partial I_D}{\partial V_G}\right|_{V_D,V_B,V_S,T}.
$$

補算觀測時用 V1.1 參數卡重建該點，確認電流與快取一致，再移除未知擾動。只給 Encoder 觀測點的電性。查詢點的 $g_m$ 和其他偏導在 A、B 都參與訓練監督，預測時由 Decoder 在固定 $z$ 下對端電壓微分。新增權重從零開始，原本的 Encoder 權重及 Decoder 初值不變。更新前兩組的後驗均值和對數變異數相同，新欄位有非零梯度。

沿用上輪任務 V，32 顆訓練、8 顆驗證。每步 4 顆各取 16 個查詢，每顆共享一次四維潛在抽樣。Adam 共更新 1,536 步，每 32 步以驗證損失選模。損失保留線性及 asinh 電流、電荷、電導、0.25 倍電容和 KL，維持任務 V 的無 mono、無 L2 設定。六個 A 組模型的權重、尺度、歷程及原測試集電性全部重現第十四輪。此處只比較加上同點跨導的效果，沒有增加第二個電流觀測點。

![配對損失](figures/cvae-anchor-gm/loss.png)

## 測試結果

使用同一批 16 顆測試元件，再以種子 20270411 獨立產生 64 顆。維持同一設計與參數分布。每顆的參考電壓偏移標準差為 0.01 V，遷移率的對數偏移標準差為 0.05。訓練、驗證、原測試及新測試共 120 張相異參數卡。兩批測試在相同的 516 個查詢上分開評估。不同批次的分數基準會受元件分布影響，應在同一列比較兩組。

| 測試批 | Decoder | 差異分數 A → B | 離散程度比 A → B | 電流誤差 A → B |
|---|---|---|---|---|
| 原 16 顆 | 256 × 3 | 0.8205 → 0.8482 | 0.7771 → 0.8079 | 0.79% → 0.71% |
| 原 16 顆 | 128 × 9 | 0.8172 → 0.8719 | 0.7759 → 0.8093 | 0.78% → 0.63% |
| 新 64 顆 | 256 × 3 | 0.8814 → 0.8985 | 0.8116 → 0.8395 | 0.58% → 0.54% |
| 新 64 顆 | 128 × 9 | 0.8786 → 0.9141 | 0.8023 → 0.8373 | 0.56% → 0.47% |

各偏壓分別扣除同款平均後得到 $\Delta I$ 和 $\Delta\hat I$。差異分數為 $1-\sum(\Delta\hat I-\Delta I)^2/\sum(\Delta I)^2$，離散程度比為 $\|\Delta\hat I\|_2/\|\Delta I\|_2$。兩者理想值都是 1。上表使用後驗平均，對每個種子計算後取中位數。這不代表先驗抽樣分布。每條曲線的電性誤差為 RMSE 除以該顆 V1.1 曲線的絕對峰值，依序取元件、種子中位數，綜合電流再取四條曲線中位數。

![元件差異](figures/cvae-anchor-gm/variation.png)

| 新 64 顆 | 0.05 V 的 $g_m$ | 0.7 V 的 $g_{ds}$ | 1.8 V 的 $g_{ds}$ | 負 $g_{ds}$ 點數 |
|---|---|---|---|---|
| 256 × 3，A → B | 5.61% → 5.62% | 1.34% → 1.38% | 6.40% → 6.72% | 2,672 → 2,946 |
| 128 × 9，A → B | 2.77% → 2.70% | 2.04% → 2.05% | 8.45% → 9.10% | 5,098 → 5,010 |

每組總計 99,072 個點，門檻為 $g_{ds}<-10$ pS。加入同點跨導改善個體差異，尚未解決高壓導數的擬合與局部負值。未以這次模型做反相器或暫態驗證。

[同款元件散點圖](figures/cvae-anchor-gm/scatter.png) · [256 × 3 電性](figures/cvae-anchor-gm/transfer-B.png) · [128 × 9 電性](figures/cvae-anchor-gm/transfer-D.png)

## 同電流元件能否分開

重用[第十四輪兩顆獨立構造的元件](mos-ann-sigmoid.md)。觀測電流同為 376.872414 µA，同點跨導分別為 1.024573、1.053675 mS。為排除末位浮點差，兩顆向 Encoder 輸入完全相同的平均觀測電流。

換到 $V_{GS}=3.3$ V、$V_{DS}=0.7$ V、$V_{SB}=0.5$ V，真實電流差為 91.78 µA。A 組在相同條件下給出完全相同的預測。B 組 256 × 3 的三種子差距中位數為 4.58 µA，128 × 9 為 10.27 µA，均分出方向但低估差距。訓練集的 asinh 電流與同點跨導相關係數為 0.936。這個相關性本身不足以解釋模型為何低估。可進一步檢查網路對跨導的敏感度和量測雜訊。

## 重跑與驗證

```bash
python -B -W error -m unittest tests.test_mos_anchor_gm tests.test_mos_single_device tests.test_compact tests.test_compact_bench -v
python -m examples.mos_cvae.anchor_gm --root /tmp/mos-gm15 --profile pilot --seeds 21 22 23 --device cpu
```

輸出位於 `single01/pilot/anchor-gm-21-22-23`。改成 `--profile smoke --seeds 21` 可快速驗證流程。Colab 預設一個種子，勾選 `THREE_SEEDS` 重跑三個種子。權重包附 `audit.py`，可在專案根目錄以 `PYTHONPATH=. python ROOT/audit.py` 檢查解壓到 ROOT 的資料。

CPU 雙精度下，120 顆在觀測點的導數以 Dense、Sparse 和步距 20 µV 五點差分驗證，跨導最大絕對差小於 $2.29\times10^{-13}$ S。固定潛在向量後檢查 12 個網路共 8,640 個偏壓，電導和電容與五點差分最大絕對差分別小於 $2.46\times10^{-13}$ S、$3.07\times10^{-24}$ F，端點電流、電荷和均為零。尚未加入量測噪聲，未驗證實測元件、GPU、其他尺寸、溫度或 PMOS。

[完整摘要](figures/cvae-anchor-gm/summary.csv) · [配對](figures/cvae-anchor-gm/pairs.csv) · [差異](figures/cvae-anchor-gm/variation.csv) · [偏壓](figures/cvae-anchor-gm/sweeps.csv) · [種子](figures/cvae-anchor-gm/seeds.csv) · [逐元件](figures/cvae-anchor-gm/curves.csv) · [同電流對照](figures/cvae-anchor-gm/matched.csv) · [損失](figures/cvae-anchor-gm/history.csv) · [數值驗證](figures/cvae-anchor-gm/audit.csv)
