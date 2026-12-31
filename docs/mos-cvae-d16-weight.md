# 第十輪 MOS CVAE 實驗｜電導擬合權重從 0.25 提高至 1

2026-12-31 · `compact-ml` · [八頁報告](figures/cvae-d16-weight/D16-weight.pdf) · [逐種子結果](figures/cvae-d16-weight/seeds.csv) · [Colab](../examples/mos_cvae/MOS_CVAE_D16_Weight.ipynb)

**固定 $|V_{DS}|=1.8$ V 時，三個種子在三批測試卡上的 $g_{ds}$ 誤差都下降了。** 在原測試卡上，中位數從 43.16% 降至 29.00%，本輪新抽的元件從 42.42% 降至 28.87%。這個偏壓下仍有約三成的誤差。原本 792 次獨立反相器測試中有 3 次未收斂，調高權重後全部收斂。

## 固定汲極偏壓的電導

表中為原測試卡的峰值正規化 RMSE 和負輸出電導點數。箭頭由原版 $w_g=0.25$ 指向新版 $w_g=1$。每個偏壓共 4,800 個點。

| 汲源電壓大小 | $g_m$ | $g_{ds}$ | $g_{mb}$ | 負輸出電導點數 |
|---:|---:|---:|---:|---:|
| 0.05 V | 14.27% → 12.31% | 4.10% → 3.01% | 13.06% → 10.22% | 0 → 0 |
| 0.7 V | 7.89% → 6.79% | 6.85% → 6.22% | 7.17% → 6.83% | 201 → 283 |
| 1.8 V | 3.21% → 1.92% | 43.16% → 29.00% | 3.59% → 3.11% | 534 → 283 |

- **高汲極偏壓**　1.8 V 的 $g_{ds}$ 絕對 RMSE 中位數也由 45.99 µS 降至 29.54 µS。下圖取寬 10 µm、長 1 µm 的設計。PMOS 在高閘極電壓時仍高估 $g_{ds}$，NMOS 和 PMOS 在 0.05 V 時仍未重現 $g_m$ 峰後的下降幅度。
- **負電導**　0.7 V 的平均擬合誤差下降，負電導點數卻增加。兩組出現負電導的閘極偏壓都落在 $|V_{GS}|=0.6875$ 至 $1.375$ V 的六個取樣點。最負值由 −11.86 µS 變為 −8.38 µS，低於 −1 µS 的點則從 82 個增加至 123 個。這兩個指標分別衡量幅度與出現頻率，兩者都值得追蹤。

![原測試卡 NMOS](figures/cvae-d16-weight/original-nmos.png)
![原測試卡 PMOS](figures/cvae-d16-weight/original-pmos.png)

[本輪新卡 NMOS](figures/cvae-d16-weight/unseen-nmos.png)與[本輪新卡 PMOS](figures/cvae-d16-weight/unseen-pmos.png)沿用相同的設計與偏壓。

## 合併電性與驗證損失

沿用上一輪的合併指標，電流及三項電導在三批資料上的誤差中位數皆下降。這個統計只含 0.7 V 轉移和 2.5 V 輸出兩條曲線。

| 測試卡 | $I_D$ | $g_m$ | $g_{ds}$ | $g_{mb}$ |
|---|---:|---:|---:|---:|
| 原測試卡 | 2.19% → 1.78% | 6.04% → 5.53% | 5.01% → 4.77% | 5.89% → 5.11% |
| 前輪第二批 | 2.13% → 1.81% | 6.00% → 5.48% | 5.06% → 4.85% | 6.41% → 4.98% |
| 本輪新卡 | 2.11% → 1.86% | 6.02% → 5.58% | 5.01% → 4.82% | 5.93% → 5.33% |

從[各網路的末段最佳權重](figures/cvae-d16-weight/best.csv)讀取驗證損失。六個網路的未加權電導項均下降，中位數從 0.008598 降至 0.004210，下降 51.04%。若將總驗證損失統一換算到原係數，中位數也從 0.01912 降到 0.01709。

同一批權重下，未加權電荷和電容驗證損失的中位數分別上升 4.58% 和 7.03%。這些是驗證集損失的相對變化，實際 C–V 曲線與暫態精度仍待測量。

![訓練及驗證損失](figures/cvae-d16-weight/loss.png)

## 實驗設定

以[第九輪 D16 × 2](mos-cvae-d16-epochs.md)為控制組。這次只調整四個端點偏導合併後的電導擬合係數 $w_g$。以 $V_k$ 表示 G、D、B、S 的端點電壓，$S_k$ 表示各極性訓練卡的對應導數 RMS。求導時固定每顆元件的潛在向量、幾何條件和溫度。

$$
\mathcal{L}_G =
\frac{1}{4N}\sum_{i=1}^N \sum_{k\in\{G,D,B,S\}}
\left(
\frac{\partial\widehat I_{D,i}/\partial V_k-\partial I_{D,i}^{\mathrm{V1.1}}/\partial V_k}{S_k}
\right)^2 .
$$

兩組都使用原有的[損失函數](../examples/mos_cvae/model.py#L155-L196)。每次更新都由 PyTorch 對電流的電壓偏導繼續做反向傳播。電容擬合係數為 0.25，負輸出電導懲罰在後驗與先驗查詢上各乘 12.5。電流、電荷和 KL 項維持原設定。

- **資料與排程**　兩組皆為 `pilot`、NMOS 和 PMOS 分開訓練，種子 17、18、19。起始權重、抽樣順序與學習率排程相同。每批取同一顆元件的 16 個獨立觀測，每個觀測監督 16 個寬域查詢。初訓、微調及末段各 120、20、60 輪，每輪 6 次 Adam 更新。兩組分別從頭訓練，控制組沿用已完成的權重與紀錄。
- **選模**　各組用自己的總驗證損失選擇末段最佳權重。圖中前兩欄是訓練與驗證的未加權 $\mathcal{L}_G$。右欄將新組的總驗證損失減去 $0.75\mathcal{L}_G$，用共同係數比較兩組。此重算只用於顯示。實線取三個訓練種子的中位數，陰影是最小至最大值。
- **測試資料**　資料種子 20261230 提供 192 顆訓練及 64 顆驗證元件。`original`、`fresh` 沿用前輪的 20270211、20270221。`unseen` 是本輪新增的 20270301。每批測試資料有 8 種既有設計，每種 8 顆，合計 448 張參數卡均不同。三個訓練種子共用測試元件。此處只能檢查既有設計下新抽的 V1.1 合成卡。
- **電性**　固定觀測索引 10 的後驗平均。測試在 300.15 K、$|V_{SB}|=0.5$ V 進行，每條曲線 25 個點。每顆的 RMSE 除以同一條 V1.1 曲線的絕對峰值，先在同設計內取中位數，再跨設計與訓練種子取中位數。`combined` 依前輪定義合併 0.7 V 轉移和 2.5 V 輸出掃描，排除 0.05、1.8 V 兩條轉移曲線。`negative` 統計 $g_{ds}<-10$ pS 的點，跨種子加總。
- **反相器**　原測試卡八對元件，每對掃描 33 個輸入電壓，三個訓練種子合計 792 次。控制組沿用[第九輪逐點紀錄](figures/cvae-d16-epochs/dc_trials.csv)。相同元件與輸入在不同訓練種子重複，這項測試無法推廣到任意電路。

## 重跑和輸出

[實驗程式](../examples/mos_cvae/d16_weight.py)與 [Colab 筆記本](../examples/mos_cvae/MOS_CVAE_D16_Weight.ipynb)。在專案根目錄執行下列命令。可選 `smoke` 檢查流程。Colab 預設一個種子，啟用 `THREE_SEEDS` 可重跑本輪三種子設定。

```bash
python -m examples.mos_cvae.d16_weight --root /tmp/d16-weight --profile pilot --seeds 17 18 19 --device cpu
python -B -W error -m unittest tests.test_mos_d16_epochs -v
```

在新資料夾會訓練兩組。若已有第九輪資料夾，可將 `--root` 指向該目錄沿用相容的 D16 × 2。以種子 17 為例，控制組在 `pilot/s17/device16x2n` 和 `device16x2p`，新組在 `pilot/s17/wg1/` 下，每五輪及階段結束存續訓狀態。`weight-report` 包含 [loss.csv](figures/cvae-d16-weight/loss.csv)、[seeds.csv](figures/cvae-d16-weight/seeds.csv)、[summary.csv](figures/cvae-d16-weight/summary.csv) 及[五頁圖集](figures/cvae-d16-weight/report.pdf)。另附[末段選模紀錄](figures/cvae-d16-weight/best.csv)及[獨立電路評估](figures/cvae-d16-weight/dc_trials.csv)。

重新計算兩組反相器可沿用[前輪的範例](mos-cvae-d16-epochs.md#從三組權重重新計算反相器-dc)，將匯入改為 `from examples.mos_cvae import circuit, d16_weight as exp, data`，資料夾換為 `/tmp/d16-weight`。
