# 第二十一輪 MOS CVAE｜三項電導損失如何分配

[七頁圖表](figures/cvae-d16-ratio/CVAE-Weights.pdf) · [Colab](../examples/mos_cvae/MOS_CVAE_D16_Ratio.ipynb) · [訓練](../examples/mos_cvae/d16_ratio.py) · [統計](../examples/mos_cvae/d16_ratio_report.py) · [第十三輪基準](mos-cvae-d16-siren.md)

**保留原版作電路基準。** 依訓練集重算權重的組別擬合電流、跨導及輸出電導最好，但在部分偏壓下有系統性的負電導。它的電容相對誤差約為原版兩倍，反相器 99 次求解有 5 次失敗。這輪沒有更換預設損失。

## 新測試集

| 組別 | $I_D$ (µA) | $g_m$ (µS) | $g_{mb}$ (µS) | $g_{ds}$ (µS) | 源端偏導 (µS) | 電荷 | 電容 | 負電導 | DC 失敗 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原 CVAE | 38.90 | 59.38 | **18.67** | 99.82 | 109.64 | 2.16% | 8.85% | 3.79% | **0/99** |
| 固定 8、1、25 | 29.93 | 51.21 | 21.09 | 76.94 | 83.27 | 4.65% | 16.75% | 6.81% | 3/99 |
| 依 N、P 重算 | **29.79** | **47.11** | 20.23 | **73.15** | **80.57** | 4.54% | 18.54% | 6.08% | 5/99 |
| 固定比例除以 34 | 40.68 | 59.05 | 23.00 | 100.30 | 114.02 | **1.98%** | **8.71%** | **3.51%** | 1/99 |

每個種子合併 64 顆元件的四條掃描，共 6,400 點。前五欄為 RMSE，較大的信號對此指標影響較大。電荷、電容是誤差與參考值的二範數比，分別包含四個電荷及 16 個帶符號偏導。以上取三個種子的中位數。負電導是合併 19,200 點中低於 −10 pS 的比例，圖集第六頁則顯示每個種子的比例。V1.1 在這些測試點沒有負電導。

![各極性及整體的誤差](figures/cvae-d16-ratio/summary.png)

- 固定組與重算組在三個種子上都降低了整體 $I_D$、$g_m$ 和 $g_{ds}$ 誤差。重算組的 $g_m$ 和 $g_{ds}$ 中位數比原版低 20.7% 及 26.7%。舊測試集的 $g_{ds}$ 也由 95.21 降至 68.26 µS。只有三個種子，兩個強加權組的排名未必穩定。
- 固定組與除以 34 的組別只差電導項的總權重。保留比例並把權重和降至 1，整體輸出電導誤差回到原版附近，電容和負電導則改善。尚無等總權重、三端等權的對照來單獨證明這個比例最優。
- 新測試集內，先在各設計的每個偏壓分別扣掉預測與參考的平均電流，以 $1-\mathrm{SSE}/\mathrm{SST}$ 衡量元件之間的變化。依序對八種設計和三個種子取中位數，原版、固定組、重算組、除以 34 的組別為 0.719、0.694、0.711、0.682。未看到更好的個體變異重建。另用標準常態抽樣 $z$ 的兩條掃描，負電導點數各為 1,960、4,685、4,625、1,773，分母皆 38,400。

## 從電流追到局部斜率

![固定汲壓下的輸出電導與顯著負值比例](figures/cvae-d16-ratio/zoom.png)

在汲壓大小 1.8 V 的轉移掃描，重算組負電導由 527 降至 23 點。但在 0.7 V 卻由 200 增至 999 點，每條掃描各有 4,800 點。單看整體 RMSE 會忽略這個轉移。

當汲壓大小 0.7 V、閘壓大小 1.375 V，固定組與重算組各有 **192/192** 筆 $g_{ds} < -1$ µS，原版為 22/192。取 NMOS 的 32 顆元件與三個種子做平均，依式 (1) 分成兩項。V1.1 欄以相同的代數差拆解，沒有假設其內部也使用 Softplus。

| 單位為 µS | $I_D/V_{DS}$ | $g_{ds}-I_D/V_{DS}$ | $g_{ds}$ |
|---|---:|---:|---:|
| V1.1 | 231.03 | −221.87 | +9.16 |
| 原 CVAE | 233.88 | −218.46 | +15.42 |
| 固定組 | 237.06 | −268.38 | −31.32 |
| 重算組 | 239.16 | −271.67 | −32.51 |
| 固定比例除以 34 | 241.83 | −226.12 | +15.71 |

第一項和電流成正比。固定組的第一項只比 V1.1 高 2.6%，第二項卻過度抵消，最後整個斜率反號。全域平方誤差讓大電導區域佔較高比重，小斜率的符號缺乏保障。可在保留單調性懲罰下，先固定三項相對比例，對照相同總權重的三端等權組，另留新資料檢查 0.7 V 附近的斜率及反相器收斂。

## 從小訊號誤差得到相對權重

回到 D16、E0、Tanh 60，沿用四維 $z$、32 × 2 的 Encoder、128 × 9 的殘差 Decoder。固定同一顆元件的 $z$，從 $I_D=10^{-3}V_{DS}\operatorname{softplus}(h)$ 對四個端電壓微分。令 $G_0=10^{-3}\,\mathrm S$。汲極電導中的第一項來自電流公式裡顯式的 $V_{DS}$。

$$
g_m=V_{DS}G_0\sigma(h)h_G,\quad
g_{mb}=V_{DS}G_0\sigma(h)h_B,\quad
g_{ds}=G_0\operatorname{softplus}(h)+V_{DS}G_0\sigma(h)h_D. \tag{1}
$$

式 (1) 給出各偏導的值，單憑額外一項無法指定常數權重。令 $e_k=\widehat g_k-g_k^{*}$，取 $k=m,mb,ds$。在同一工作點，以源為參考，電流增量誤差的一階近似為

$$
\Delta e_I\simeq e_m\Delta V_{GS}+e_{mb}\Delta V_{BS}+e_{ds}\Delta V_{DS},\qquad
\mathbb E[(\Delta e_I)^2]\simeq \mathbf e^{\mathsf T}\Sigma_V\mathbf e. \tag{2}
$$

其中 $\Sigma_V=\mathbb E[\Delta\mathbf V\Delta\mathbf V^{\mathsf T}]$。假設各方向的擾動均方相同且交叉項為零，式 (2) 與三項絕對電導誤差的平方和成正比。訓練原來對各端以自身的 RMS 正規化，因此要換回同尺度的電導誤差，係數得乘回尺度平方。

$$
S_k^2=\operatorname{mean}_{\rm train}[(g_k^*)^2],\qquad
L_k=\operatorname{mean}[(e_k/S_k)^2],\qquad
\lambda_k=25(S_k/S_{ds})^2. \tag{3}
$$

25 決定整體強度，是沿用前輪的實驗值。實際電路的偏壓擾動可能相關，式 (3) 只代表上述假設。製程變異也不等於端電壓擾動。

| 組別 | $L_G$，欄位順序為 $g_m,g_{mb},g_{ds}$ |
|---|---|
| long，原 CVAE | $(L_m+L_{mb}+L_{ds}+L_S)/4$ |
| ratio，固定比例 | $8L_m+L_{mb}+25L_{ds}$ |
| rms，依極性重算 | 式 (3) 加權總和，NMOS 約 $8.218:0.699:25$，PMOS 約 $12.218:1.067:25$ |
| unit，總權重 1 | $(8L_m+L_{mb}+25L_{ds})/34$ |

$L_S$ 使用 $\partial I_D/\partial V_S=-(g_m+g_{mb}+g_{ds})$。舊版有這個組合的誤差項，相當於也懲罰三個誤差的和。新組都保留源端微分與檢查，只移除其直接監督。程式內部接腳順序為 G、D、B、S，因此固定權重按 8、25、1 送入前三欄。[逐模型尺度](figures/cvae-d16-ratio/weights.csv)使用各極性的訓練集、全部原查詢與觀測標籤，沒有從測試資料估計。原先的 8、1、25 是較窄資料範圍的近似。

總損失的其他項沿用第十三輪。單調性只懲罰負值，電導監督則擬合導數大小。兩者的係數各自獨立。

$$
L=L_{I,\rm lin}+L_{I,\rm asinh}+L_Q+L_G+0.25L_C+\beta D_{\rm KL}
+12.5(L_{\rm mono,post}+L_{\rm mono,prior}). \tag{4}
$$

## 配對條件與評估

- V1.1 合成資料涵蓋兩種極性、$W=10,20$ µm、$L=0.55,1$ µm，八種設計。每顆元件有獨立的參考電壓和遷移率擾動。這兩個未知參數都不給網路。資料種子 20261230，訓練 192 顆、驗證 64 顆，沿用前輪測試種子 20270331，新增 20271013，各 64 顆。新舊測試都是已見設計的未見元件。
- 每批同一顆元件的 16 筆觀測，分別編碼，**一次只輸入一個電流**。每筆觀測的標準化 asinh 電流、偏壓、溫度和幾何條件送進 Encoder，抽樣後各監督 16 個查詢。測試只用 $|V_{GS}|=1.5$ V、$|V_{DS}|=1.8$ V、$V_{SB}=0$、300.15 K 的觀測，所有查詢固定同一後驗均值。
- 種子 17、18、19。NMOS 與 PMOS 分開訓練。沿用六個舊版權重，新增 18 個網路。每組從相同初始化與批次排程開始，120 / 60 / 60 輪，共 1,440 次更新。每階段重啟 Adam 並按本組最低驗證總損失選模。跨組比較電性與共同損失分量。看到固定組的電容誤差上升後追加 unit，仍用相同兩批測試資料，屬探索性對照。
- 300.15 K、$|V_{SB}|=0.5$ V。三條轉移特性固定 $|V_{DS}|=0.05,0.7,1.8$ V，另一條輸出特性固定 $|V_{GS}|=2.5$ V。每條掃描 0 至 3.3 V 共 25 點，電流及導數保留原始正負號。

## 為什麼較小的誤差仍會讓 Newton 反覆跳動

獨立反相器使用新測試集第一對 NMOS 10/1 µm、PMOS 20/1 µm，電源 3.3 V。用 33 個輸入電壓依序求解，每一個網路沿用同一顆元件的後驗均值。比較三個訓練種子，每組共 99 次求解。三次使用同一對元件，不能把失敗率當作跨電路的風險估計。

![反相器迭代與兩個汲極電導](figures/cvae-d16-ratio/newton.png)

種子 17、輸入 1.753125 V。觀察固定組的[最後兩步](figures/cvae-d16-ratio/newton17.csv)，在輸出 2.4537 V 時，NMOS 與 PMOS 的電導為 27.80 及 −28.49 µS，合計 −0.69 µS。電流殘差約 +150.54 µA，Newton 修正被限制到 +0.25 V。到了 2.7037 V，殘差仍為正，合計電導轉為 +115.02 µS，修正量變為 −0.25 V。這就回到了上一個電壓。此例能直接從迭代紀錄看到 Jacobian 的符號變化。反相器元件的基板接源極，與前面固定體偏壓的轉移掃描是不同操作條件。

## 重跑與檔案

在倉庫根目錄執行，需 PyTorch、NumPy、SciPy、Matplotlib、threadpoolctl 和 Noto Sans CJK。Colab 可先選 smoke 驗證流程，重現報告用 pilot、種子 17，開啟 THREE_SEEDS、RUN_DC。

```bash
python -B -W error -m unittest tests.test_mos_d16_ratio -v
python -B -m examples.mos_cvae.d16_ratio --root /tmp/mos-ratio --profile pilot --seeds 17 18 19 --device cpu --dc
```

- 續訓沿用相同目錄。完整權重存在時可加 `--evaluate-only`。產物位於 `pilot/report`，`pilot/s17` 等目錄有各組訓練歷程與 `new.npz`、`previous.npz`。檔內 `columns` 對應各電性欄，`v` 為 G、D、B、S 實際端電壓。相同 `uid` 在不同資料種子下代表不同元件。
- [總誤差](figures/cvae-d16-ratio/pooled.csv) · [各條掃描峰值正規化](figures/cvae-d16-ratio/scores.csv) · [各條掃描絕對誤差](figures/cvae-d16-ratio/bias.csv) · [0.7 V 局部偏導](figures/cvae-d16-ratio/local.csv) · [元件變異](figures/cvae-d16-ratio/variation.csv) · [先驗抽樣](figures/cvae-d16-ratio/prior.csv) · [反相器](figures/cvae-d16-ratio/dc.csv) · [數值檢查](figures/cvae-d16-ratio/checks.csv) · [損失曲線](figures/cvae-d16-ratio/loss.png)。
- 電路檢查沿用本地 Bench，沒有修改共用求解器。先驗抽樣只檢查負電導。所有結果來自合成資料，尚未證實真實製程分布、老化、雜訊、暫態或跨電路收斂。

## 潛在向量原點與標稱元件

2027-01-01 補測。沿用原版 D16 E0 Tanh 60（`long`）的既有權重。對 [V1.1 資料產生器](../examples/mos_cvae/data.py) 的八種設計，將 reference 與遷移率的隨機擾動都設為零。比較兩種查詢方式，第一種直接給 Decoder 四維零向量，第二種用該設計的標稱電流與已知條件編碼，固定後驗均值掃描。Encoder 沿用原實驗的單點觀測，$|V_{GS}|=1.5$ V、$|V_{DS}|=1.8$ V、$V_{SB}=0$ V。

| 查詢方式 | $I_D$ (µA) | $g_m$ (µS) | $g_{ds}$ (µS) | 電荷 | 電容 | 負輸出電導 |
|---|---:|---:|---:|---:|---:|---:|
| 零向量 | 102.71 | 102.35 | 140.61 | 15.12% | 15.94% | 105 / 2400 |
| 標稱觀測的後驗均值 | 27.52 | 52.22 | 89.38 | 1.88% | 8.67% | 83 / 2400 |

每個種子共 800 個偏壓點，溫度 300.15 K。前三欄為 RMSE，電荷與電容為相對二範數誤差，各取三個種子的中位數。末欄合計三個種子中 $g_{ds} < -10$ pS 的點數，同一組 V1.1 參考點重複用於各種子。這個對照僅反映原版在標稱元件的表現。加入標稱監督後的精度和對製程變異的影響仍待驗證。

使用上節的 pilot 權重，在倉庫根目錄執行下列 Python。若沿用封存檔，將 `root` 指向解壓後的 `pilot` 目錄。

```python
from pathlib import Path
import numpy as np
import torch
from examples.mos_cvae import data, train, evaluate, d16_ratio
from examples.mos_cvae.d16_ratio_report import metrics

torch.set_num_threads(1)
root = Path("/tmp/mos-ratio/pilot")
x = np.linspace(0, 3.3, 25)
grid = [(g, d, .5, data.T0) for d in (.05, .7, 1.8) for g in x]
grid += [(2.5, d, .5, data.T0) for d in x]

def nominal(points):
    rows = []
    for g, (kind, w, length) in enumerate(data.DESIGNS):
        base = data.MOS(kind)
        card = data.card(g, base.reference, base.mu0)
        rows.append(dict(group=g, c=data.conditions(g), **data.labels(card, np.array(points))))
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}

obs, raw = nominal(data.OBS), nominal(grid)
query = train.inputs(raw, "cpu")
ref = evaluate.components(raw["y"], raw["j"])
assert ref.shape == (8, 100, 25) and (ref[..., 6] >= -1e-11).all()
for seed in d16_ratio.SEEDS:
    net, sc = d16_ratio.load(root / f"s{seed}", d16_ratio.preset("pilot", seed), "long")
    b = train.inputs(obs, "cpu", sc)
    with torch.no_grad():
        mu = net.encode(b["x"], b["c"])[0]
    for label, z in (("zero", torch.zeros_like(mu)), ("mu", mu)):
        pred = evaluate.predict(net, query, z)
        row = next(r for r in metrics(raw["c"][:, 0], ref, pred) if r["polarity"] == "both")
        print(seed, label, row)
```
