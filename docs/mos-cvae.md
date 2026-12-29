# MOSFET CVAE 首輪評估

後續已完成[第二輪分開訓練、單調性約束與 Newton 追蹤](mos-cvae-split.md)，這裡保留第一輪原始設定與結果。

[在 Colab 開啟](https://colab.research.google.com/github/sorrowful123/Electronic-device-X-circuit-Simulator/blob/compact-ml/examples/mos_cvae/MOS_CVAE.ipynb) · [筆記本](../examples/mos_cvae/MOS_CVAE.ipynb) · [原始碼](../examples/mos_cvae/) · [方案 B 公式與候選門檻](superpowers/specs/2026-12-27-mosfet-vae-design.md)

**先看結論**　CPU 小規模試跑中，Taylor 剪掉約三分之一的解碼器參數，三次的電流重建都退步。兩組都把新元件的變異放大，也都出現過負輸出電導及反相器求解失敗。**保留 Dense 當研究基準，兩者均未達電路使用條件。** 下列分布、網路大小、損失權重、剪枝量都是可重現的首輪試驗設定，還要用新資料驗證。

## 資料怎麼走

1. **造資料**　固定一組設計 $c$，每顆元件獨立抽一張 [V1.1 模型卡](../examples/bsim3_compare/compact.py)。用這一張卡掃各個偏壓和溫度，保留四端 $I,Q$ 與專案 Dual Number 計算的 $G,C$。
2. **訓練**　給 Encoder 這顆元件的 16 點觀測 $X$ 和設計 $c$。將輸出的兩個平均和兩個對數變異數轉成一組 $z$。Decoder 收到同一組 $z,c$ 和許多工作點，對照整顆元件的標籤。
3. **重建一顆已知元件**　只給 Encoder 這 16 點，取 $z=\mu$。用未參與編碼的曲線和隨機工作點打分。
4. **生成全新元件**　直接抽 $z\sim\mathcal N(0,I_2)$，搭配已知設計。每顆只抽一次，跨偏壓、溫度、Newton 迭代和時間步都沿用。這時不需要 Encoder、緊湊模型或 16 點觀測。比較獨立群體的分布，沒有逐顆配對的真值。

### 哪些參數可以變

| 類別 | V1.1 的名稱與物理意義 | 首輪做法 |
|---|---|---|
| 設計 $c$ | `kind`、`width`、`length` | 極性 N／P，$W=10,20$ μm，$L=0.55,1$ μm，共 8 種。Encoder 和 Decoder 都讀取 |
| 工作條件 | `temperature`、`evaluate(vg, vd, vb, vs)` | 同一顆可改變。溫度 260、300.15、380 K。端電壓的 SI 單位為 V |
| 個體差異 | `reference` 是參考閘壓 $V_R$，會位移轉移曲線 | 標稱 0.8405846781 V，加上 $0.010u$ V。與定電流法提取的閾值分開看 |
| 個體差異 | `mobility` 是低場遷移率 $\mu_0$，影響電流及跨導 | N／P 分別用 0.0662325092／0.0331162546 m²/(V·s) 乘 $\exp(0.05v)$ |
| 保留的高場參數 | `vsat` 速度飽和、`clm` 有效通道縮短、`dibl` 能障降低倍率 | 保留標稱效應。N／P 速度 67543.486／54034.7888 m/s，`clm` 為 50 nm/V，`dibl` 為 1。日後先檢查與遷移率或閘壓位移的可辨識性 |
| 可選外部支路 | `Extrinsic` 的 `resistance`、`overlap`、`junction`、`potential`、`isat`、`gate_a`、`gate_b`、`impact`、`impact_v` | 首輪 `extrinsic=None`。若加入漏電、接面、碰撞游離或串聯電阻，需重新定義支路電流、端電荷及內部節點 |
| 公式固定值 | 氧化層厚度、$C_{ox}$、$n,\gamma,\psi_r$、垂直場遷移率退化係數等 | 現有 `MOS` 建構式沒有提供獨立旋鈕。其中部分量互相推導，直接各自擾動可能破壞物理關係 |

$u,v$ 是每顆各抽一次的獨立標準常態。卡片參數只用來造資料、核對和作圖。使用者已知的設計差異由 $c$ 指定，同一設計中未知的差異交給 $z$。兩個潛在座標可旋轉或混合，無法假定 $z_1=V_R$、$z_2=\mu_0$。目前沒有量測支持這組變異量，也沒有晶圓、晶片共通偏移、空間相關、Pelgrom 縮放或老化。切換至真實製程前要取得跨晶片且可追蹤單顆的資料，按晶片分組。若只能量到電流或電容，須先檢查能否辨識端電荷與積分常數。

### Encoder 有 67 個輸入，Decoder 有 9 個

令 $s=+1$ 表示 NMOS，$s=-1$ 表示 PMOS。$c=(s,\ln(W/10\,\mu\mathrm m),\ln(L/1\,\mu\mathrm m))$ 是 3 維條件。以下的電容矩陣以大寫 $C$ 表示。

- Encoder 為 `67 → 128 → 64 → 4`。在 300.15 K 取 $sV_{GS}\in\{0.5,0.8,1.5,3\}$、$sV_{DS}\in\{0.05,1.8\}$、$sV_{SB}\in\{0,1\}$ V 的 16 種組合。每點依序取 $\operatorname{asinh}(I_D/1\,\mathrm{pA}),Q_G,Q_D,Q_B$。64 個觀測值按設計、欄位用訓練集標準化，再接上 $c$。不輸入器件編號、隱藏卡片或測試曲線。
- 訓練時 $z=\mu+\exp(\ell/2)\odot\epsilon$，其中 $\ell=\log\sigma^2$ 限在 $[-16,8]$，$\epsilon$ 為二維標準常態。
- Decoder 初始為 `9 → 64 → 64 → 64 → 4`。令 $V_m=(V_D+V_S)/2$、$d=s(V_D-V_S)/(1\,\mathrm V)$。輸入為 $z$ 的 2 項、$c$ 的 3 項、$T/(300.15\,\mathrm K)$ 和 $s(V_G-V_m)/(1\,\mathrm V),s(V_B-V_m)/(1\,\mathrm V),d^2$。保留相對電壓與源汲對稱性。兩個網路皆用全連接層、tanh、雙精度。沒有 Batch Normalization，避免讓同顆元件的輸出依賴同批其他偏壓。

### 電路需要什麼

網路產生四個數 $h,m,p,r$，令 $H=(1\,\mathrm{mS})\operatorname{softplus}(h)$、$M,P$ 分別為 $10\,\mathrm{fC}$ 乘上 $m,p$ 的 softplus，$\alpha=\operatorname{sigmoid}(dr)$。端點順序 G、D、B、S，電流流入為正。

$$
\begin{aligned}
I_D &= (V_D-V_S)H, & I &= (0,I_D,0,-I_D),\\
Q &= s\left(M+P,-\alpha M,-P,-(1-\alpha)M\right),\\
G_{ij} &= \partial I_i/\partial V_j, & C_{ij} &= \partial Q_i/\partial V_j.
\end{aligned}
$$

`decoder.stamp` 回傳 `[device,point,8]` 的 $I,Q$ 和 `[device,point,8,4]` 的 $G,C$。$g_m,g_{ds},g_{mb}$ 取 $I_D$ 對 G、D、B 的偏導，隨工作點更新。`CGD` 直接表示有號的 $\partial Q_G/\partial V_D$。微分時固定 $z,c,T$，不在每次 Newton 迭代重跑 Encoder。四次向量雅可比乘積取得獨立列，其餘由守恆得到。

這個表示法保證 $I_DV_{DS}\geq0$、零汲源偏壓時通道電流為零、四端電流與電荷守恆。$g_{ds}=H+(V_D-V_S)\partial H/\partial V_D$ 仍可能為負。這項檢查針對此處的 V1.1 適用域。具有 snapback 的元件需要另立物理模型與狀態。

在獨立反相器算例中，[局部轉接程式](../examples/mos_cvae/circuit.py)以 $y_0+J(V-\operatorname{value}(V))$ 將 PyTorch 的偏導傳入現有 Dual Number 的方向。DC 用 $I,G$，AC 用 $G+j\omega C$，後向 Euler 用電荷差除以步長和 $G+C/\Delta t$。這是局部一階微分試驗，未修改共用模擬器介面。

## 損失和剪枝

首輪採用導數監督。透過重建誤差學電性，另把守恆、源汲對稱等物理要求直接寫入輸出。此處有教師導數，尚未加入 Poisson 或連續方程殘差。

$$
\mathcal L =
L_{I,\mathrm{lin}}+L_{I,\mathrm{asinh}}+L_Q
+0.25L_G+0.25L_C+\beta D_{\mathrm{KL}}.
$$

| 項目 | 計算及理由 |
|---|---|
| 線性電流 | $I_D$ 的均方誤差，先除以訓練集 $I_D$ 的 RMS 再平方，保留導通電流的權重 |
| 跨量級電流 | 將兩邊的 $I_D$ 各除以 1 pA 再取 asinh，差值除以 4 後取均方。可處理零值及反向電流，4 是試驗的權重尺度 |
| $Q,G,C$ | 4 個端電荷、4 個 $I_D$ 偏導、16 個電荷偏導。各分量誤差除以自己的訓練集 RMS 再取均方。零電流列及重複的源極電流另以守恆檢查 |
| KL | $\frac12\sum_j(\mu_j^2+\exp(\ell_j)-1-\ell_j)$，每顆一次。$\beta$ 在共用訓練前 20% 線性增至 $10^{-4}$。驗證用固定最終權重與後驗平均，排除 16 個觀測點 |

每個資料項先平均元件內的各點和各分量，再平均整批。訓練時對電壓微分保留計算圖，導數誤差能更新模型權重和影響剪枝排序。對負 $g_{ds}$ 暫作獨立失敗檢查，以觀察其偏壓範圍。只用有限個觀測點處罰負值也無法保證整域單調。

**為何 gate 放在 tanh 後面**　令隱藏神經元輸出 $a_j=m_j\tanh(u_j)$，則 $\partial a_j/\partial m_j=\tanh(u_j)$。這個梯度反映直接移除整個輸出對下游的影響。若用 $\tanh(m_j u_j)$，在 $m_j=1$ 的導數為 $u_j(1-\tanh^2 u_j)$，飽和時會很小。兩者在歸零時都能關閉神經元，但一階排名會不同。

1. 共用未剪枝預訓練權重，取最低驗證損失的檢查點。Adam，批次 32 顆，起始學習率 0.002，餘弦衰減至一成，梯度範數上限 10。
2. **Dense** 不剪枝。**Taylor** 只在 Decoder 臨時放 $m_j=1$。訓練集中每種設計各作一個校準批次，取後驗平均，令 $S_j=\operatorname{mean}_{b}[(m_j\partial\mathcal L_b/\partial m_j)^2]$。這是批次梯度平方均值，包含 $G,C$ 的混合偏導。KL 對 Decoder gate 的梯度為零。這裡用自行實作的一階 gate 估計。
3. 在三層 192 個神經元中，按全域排名移除 38 個，每層至少保留 8 個。重建較小的矩陣，移除該列、偏置及下一層對應的欄。推論時無 gate。只評分一次。
4. 兩組各重設 Adam，初始學習率 0.0005，微調相同輪數、批次順序和重參數化雜訊。各取最低驗證損失。Taylor 額外校準的耗時見 `pruning.json`。用相同 $z$ 亂數抽樣比較兩組的先驗。

這個實驗能回答「用這個流程壓縮有何代價」。若要歸因給 Taylor 排名，還需同寬隨機剪枝、或同寬從頭訓練作對照。可另設 `wg=wc=0` 的獨立實驗量化導數監督的效益，並在新的輸出目錄執行。現有 `z=0` 對照僅檢查重建是否依賴潛在向量。

## 資料規模與操作

| 設定 | 每設計訓練／驗證／測試 | 每設計獨立參考 | 每顆點數 | 測試另加 | 共用輪數＋每組微調 |
|---|---|---|---|---|---|
| smoke | 4／2／2 | 8 | 48 | 2 × 11 | 3＋1 |
| pilot | 24／8／8 | 64 | 64 | 2 × 25 | 60＋10 |
| full | 160／32／64 | 1,024 | 104 | 2 × 41 | 160＋20 |

- [資料產生器](../examples/mos_cvae/data.py)依「資料種子、設計、分割、元件索引」抽樣。每顆含 16 個觀測點、8／24／64 個隨機點、16 個基板與源極短接的電源軌外偏壓，以及 8 個零汲壓、微小正反汲壓、弱反轉和源汲交換案例。隨機 $sV_{GS},sV_{DS},sV_{SB}$ 各取 0–3.3 V。反相器另涵蓋 $sV_{DS}$ 的 −0.1–0 V 和 3.3–3.4 V。生成失敗會帶出偏壓和模型卡，禁止補零。
- 轉移曲線固定 $sV_{DS}=0.7$ V，輸出曲線固定 $sV_{GS}=2.5$ V，兩者皆固定 $sV_{SB}=0.5$ V 和 300.15 K。掃描 0–3.3 V。只能評估已選設計的新個體，未確認新幾何、連續溫度或偏壓範圍外的泛化。
- 先驗在同一批保留掃描點檢查 $g_{ds}$，參考為該設計的獨立測試群。另在 300.15 K 的 $s(V_{GS},V_{DS},V_{SB})=(1.2,0.1,0),(2.8,2.5,0.5)$ V 與獨立 Monte Carlo 參考群比較分布。兩點皆保留同一顆的 $z$。後驗只與對應卡片比較。
- `smoke` 和 `pilot` 預設資料種子 137，各分割內的小樣本是大樣本的子集。`full` 預設 20261229，另外抽取全新資料。練習與正式評估分開，勿以測試集選輪數或權重。

**Colab**　由頁首連結開啟，選 GPU 或 CPU，先跑 `pilot`。第 3 節會更新訓練和驗證曲線，第 4 節可選元件與轉移／輸出曲線。第 5、6 節看分布和故障，第 7 節示範單顆推論，第 8 節可勾選 `DOWNLOAD` 下載結果。要保留斷線進度需在開始時開啟 `SAVE_TO_DRIVE`。標籤由 CPU 產生並分片快取。續訓會讀取相同目錄最近完成的五輪存檔或階段結尾。程式固定讀取 `compact-ml` 上的 `0c86d92`，資料版本 `v1p1-01`。

**本機重跑**　建議使用獨立的 Python 3.12 環境及 PyTorch 2.8。若已安裝 GPU 版 PyTorch，可沿用原有安裝。以下指令從儲存庫根目錄執行。

```sh
python -m pip install torch numpy scipy threadpoolctl matplotlib pandas
python -m examples.mos_cvae --root /tmp/mos-study --profile smoke --inverter
python -m examples.mos_cvae --root /tmp/mos-study --profile pilot --device cpu --train-seed 17 --pulse-ps 100
python -m examples.mos_cvae --root /tmp/mos-study --profile pilot --device cpu --train-seed 18 --inverter
python -m examples.mos_cvae --root /tmp/mos-study --profile pilot --device cpu --train-seed 19 --inverter
python -m unittest tests.test_mos_cvae tests.test_compact tests.test_compact_bench -q
```

### 怎麼讀結果

| 檔案 | 用途 |
|---|---|
| `config.json`、`runtime.json`、`history.csv`、`training.png` | 設定、裝置、各損失、驗證集分設計的彙總後驗矩。看潛在分布的平均值絕對值是否接近 0、標準差範圍是否接近 1 |
| `base.pt`、`dense.pt`、`taylor.pt`、`*-resume.pt`、`pruning.json` | 最佳權重及標準化量、續訓檔、各層排名與保留索引 |
| `summary.json`、`curves.csv`、`pruning.png` | $I_D$、四個電荷、四個電導、16 個電荷偏導的分組誤差和尾端。計時是批次 $I,Q,G,C$ 每點成本，排除搬移與電路組裝 |
| `predictions.npz`、`transfer.png`、`output.png`、`variation.png` | 重新繪圖所需的個體曲線、潛在向量和新元件分布 |
| `prior.csv`、`prior_errors.csv` | 每設計 $I_D,g_m,Q_G$ 的平均、標準差、5／50／95 百分位、跨偏壓相關性及與參考群的差距 |
| `screen.csv`、`negative.csv` | 各設計低於 −10 pS 的比例、最小值、可重查的問題工作點與五點差分。`sample` 在先驗為 `draw` 的索引，在後驗為元件 ID |
| `inverter.csv`、`inverter.png` | 選用的一對 CMOS 直流、小訊號和脈波試驗。記錄失敗、網路試探越界次數和最大越界量。叉號標示失敗位置，暫態失敗即停 |

筆記本的 ZIP 可解壓後傳目錄給 `examples.mos_cvae.plots` 的 `history_plot`、`device_plot`、`distribution_plot` 和 `export`，重畫時不用重訓。不同裝置或版本的權重、排名和計時可能略有差異。

## 三組 CPU 試跑

PyTorch 2.8.0+cpu、NumPy 2.3.5、雙精度。固定 `pilot` 資料種子 137，改變初始化及批次種子。每顆、每條曲線、每項電性先取 RMSE，再除以該條參考曲線的絕對峰值。對各設計與掃描類型先取元件中位數，再取 16 組的中位數。表中四項誤差皆為百分比。零峰值另報絕對 RMSE。負電導欄限後驗測試曲線，每列 64 顆 × 50 點，V1.1 的 3,200 點中都沒有低於 −10 pS 的值。

| 種子 | 模型 | Decoder 參數 | $I_D$ | $Q_G$ | $g_m$ | $g_{ds}$ | 負電導點 | 反相器 DC 失敗／33 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | Dense | 9,220 | 7.06 | 7.37 | 12.27 | 10.04 | 654 | 16 |
| 17 | Taylor | 6,018 | 8.32 | 11.95 | 14.75 | 9.52 | 962 | 14 |
| 18 | Dense | 9,220 | 3.96 | 8.03 | 13.54 | 8.65 | 462 | 0 |
| 18 | Taylor | 5,928 | 9.71 | 15.99 | 16.87 | 7.59 | 960 | 7 |
| 19 | Dense | 9,220 | 6.20 | 5.14 | 14.24 | 8.67 | 661 | 5 |
| 19 | Taylor | 6,100 | 9.25 | 13.43 | 16.84 | 10.54 | 1,097 | 16 |

**先看同一顆元件。** 種子 17，測試編號 120000，N 型 $W/L=10/1$ μm。$Q_G$ 看起來接近時，$\partial Q_G/\partial V_D$ 仍可能相差很大。三個種子的弱反轉電流對數誤差亦達 1.90–2.16 decade，計算範圍為轉移曲線 $|V_{GS}|\le0.7$ V，電流下限 1 fA。

![測試元件的轉移曲線、電荷與小訊號偏導](figures/cvae-pilot.png)

**再看新元件。** 每個模型以每設計 64 顆先驗樣本比較同規模的獨立緊湊模型群。對 8 設計 × 2 工作點的 $I_D$ 標準差比值取中位數，Dense 分別為 22.83、17.41、30.56 倍，Taylor 為 31.76、20.47、31.26 倍。理想值為 1。下圖上排是兩個工作點各自的電流累積分布。下排是同設計下測試個體的後驗平均，顏色是生成資料時的參考閘壓偏移。

![先驗預測分布與測試元件的潛在座標](figures/cvae-variation.png)

在種子 17 的 Dense 驗證集，各設計和潛在維度的彙總後驗標準差僅 0.055–0.245，平均值絕對值的平均約 2.01。若從標準常態抽樣，可能落在 Decoder 很少見過的區域。這提供可驗證的解釋，尚無法單憑此現象認定 KL 權重是唯一原因。

**電路仍有阻塞。** `summary.json` 的 `screened` 包含後驗掃描、後驗查詢、先驗兩工作點和先驗掃描，共 32,896 點／組，分母比上表大。所有低於 −10 pS 的預測均以 20 μV 步長的五點差分確認，同偏壓的 V1.1 參考未見這種負值。單對反相器用 3.3 V、0.5 pF、$L=1$ μm、$W_n/W_p=10/20$ μm。V1.1 的 33 個 DC 點全部收斂。種子 17 的 100 ps 脈波中，Dense 在初始 DC 失敗，Taylor 和參考各完成 121 個時間點。這無法證明延遲準確度，也未證明負電導是所有 Newton 失敗的原因。

### 建議的下一輪

1. 先以 Dense 找出弱反轉、負斜率與先驗錯位的來源。比較 KL 暖身與權重、分設計的彙總後驗矩，以及加入訓練集同設計樣本的跨偏壓統計誤差。一次只更動一項，以驗證集挑選，再使用獨立資料評估。避免拿同一份測試結果反覆調參。
2. 檢查導數權重和弱反轉電流尺度。若斜率仍錯，評估可微的單調電流表示或以物理基準加殘差，先重驗守恆、源汲對稱及偏導。暫不將異常 $g_{ds}$ 直接裁成零，這會讓電流與 Jacobian 失去一致性。
3. 等基準可靠後再比較壓縮策略和單點推論成本。原草案的 16 對重建與 128 對先驗反相器、三種暫態步長、切換點增益與延遲門檻都尚待驗證。後續才評估自洽 PB、元件模擬、實測或老化資料。
