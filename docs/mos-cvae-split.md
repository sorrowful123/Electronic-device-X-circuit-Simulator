# 分開訓練 NMOS、PMOS 能改善反相器收斂嗎？

[開啟第二輪 Colab](https://colab.research.google.com/github/sorrowful123/Electronic-device-X-circuit-Simulator/blob/compact-ml/examples/mos_cvae/MOS_CVAE_Split.ipynb) · [筆記本原檔](../examples/mos_cvae/MOS_CVAE_Split.ipynb) · [逐種子結果 CSV](mos-cvae-split-results.csv) · [第一輪與模型公式](mos-cvae.md)

**本輪建議保留 C 作研究基準。** 單獨分開 N、P 的模型 B 改善了電流重建，但反相器 DC 失敗次數從 136 增加到 143。再加單調性約束後，C 只剩 32 次失敗。加入 Taylor 剪枝後，D 的失敗增加到 216 次。C 的電荷表現亦有代價，仍不適合直接接入正式電路模擬器。

## 同一批元件的四組試驗

在同一批未老化的 V1.1 本徵 MOS 上，保留第一輪的八種設計、16 個觀測點、電壓對稱性和電流電荷守恆。`pilot` 改用全新資料種子 20261230。每設計各抽 24／8／8 顆訓練、驗證、測試元件，另抽 64 顆作獨立分布參考。訓練種子為 17、18、19。三次重用相同資料，可看出初始化與訓練隨機性的影響。

| 組別 | 極性與網路 | 導數監督 | 負斜率懲罰 | 兩種極性合計 Decoder 參數 |
|---|---|---|---|---:|
| A | 共用 | 有 | 無 | 9,220 |
| B | N、P 分開 | 有 | 無 | 18,312 |
| C | N、P 分開 | 有 | 後驗＋先驗 | 18,312 |
| D | 從 C 的預訓練權重剪枝 | 有 | 後驗＋先驗 | 11,301–11,909 |

- A 保留原始的 67 項 Encoder 與 9 項 Decoder 輸入。B、C、D 的極性只用來選網路、決定物理座標和符號，每個網路的條件只剩 $\ln(W/10\,\mu\mathrm{m})$ 和 $\ln(L/1\,\mu\mathrm{m})$。Encoder 為 66 → 128 → 64 → 4，Decoder 剪枝前為 8 → 64 → 64 → 64 → 4。單顆查詢只使用對應極性的 Decoder。
- 每個極性獨立估算訓練尺度與權重。A 批次 32 顆，分開後各 16 顆。每輪每個網路的更新次數相同，每顆資料出現一次。分開後兩個網路的總參數與最佳化步數增加，A 對 B 比較的是整套分開訓練方式。
- B、C 對應的 N 網路同初始化，P 網路用同一訓練種子加 10000。兩組批次與重參數化雜訊一致。額外先驗抽樣用獨立亂數序列。各組用自己的驗證目標挑選模型，跨組比較保留資料的電性。
- 各網路預訓練 60 輪，微調 10 輪。D 與 C 共用各極性預訓練最佳權重，微調前分別用四組訓練設計計算 tanh 後 gate 的梯度平方平均。排名含單調性項，每種極性剪去 38／192 個隱藏單元。D 有額外校準成本。

### C 與 D 的損失

保留第一輪線性電流、asinh 電流、端電荷、電導、電容與 KL 損失。令 $G_*$ 為該極性訓練集的 $g_{ds}$ 均方根，下限 1 pS。定義

$$
\begin{aligned}
P(g)&=\max(0,-g/G_*)^2,\\
g_{ds}&=\left.\frac{\partial I_D}{\partial V_D}\right|_{V_G,V_B,V_S,z,c,T},\\
\mathcal L_{\rm C,D}&=\mathcal L_{\rm original}
+\frac{\lambda}{2}\left(\mathbb{E}_{\rm post}P(g_{ds})+\mathbb{E}_{\rm prior}P(g_{ds})\right).
\end{aligned}
$$

試驗採 $\lambda=25$，這是預先選定的單一權重，尚未掃描最佳值。兩種極性一律使用流入端點為正的有號電流。後驗使用同顆元件的重建點。先驗每顆另抽一次 $z\sim\mathcal N(0,I_2)$，在 16 組 $s(V_{GS},V_{DS},V_{SB})$ 各分量均勻分布於 0–3.3 V、溫度為 260／300.15／380 K 的工作點求導，無需教師標籤。驗證時固定先驗抽樣，後驗使用平均值並排除 Encoder 的觀測點。

梯度可由 $g_{ds}$ 回傳至權重及 gate。推論時直接微分相同的 $I_D$，不裁切負值。這個平方懲罰偏重絕對值較大的負斜率，無法保證所有工作點都單調。此約束只適用於本輪 V1.1 的一般操作區，含 snapback 或負微分電阻的元件需另訂條件。

## 電性與分布

| 組別 | $I_D$ 誤差 | $Q_G$ 誤差 | $g_m$ 誤差 | $g_{ds}$ 誤差 | 後驗負斜率 | 先驗負斜率 | 生成／參考 $I_D$ 標準差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 6.36% | 6.98% | 13.24% | 8.32% | 19.74% | 36.23% | 21.24 倍 |
| B | 4.76% | 6.41% | 12.41% | 7.09% | 19.34% | 32.83% | 9.74 倍 |
| C | 4.09% | 8.49% | 11.93% | 6.85% | 13.03% | 12.18% | 4.28 倍 |
| D | 10.31% | 15.23% | 15.52% | 7.35% | 19.41% | 19.49% | 3.81 倍 |

- 曲線誤差沿用第一輪的逐條參考峰值正規化 RMSE，再取每設計與掃描類別的中位數、16 組中位數、三種子中位數。標準差比值先取 8 設計 × 2 工作點的中位數，再取三種子中位數，理想值為 1。
- 負斜率以 $g_{ds}<-10$ pS 判定。上表取三次合併的**保留掃描曲線**，後驗每組 9,600 點，先驗每組 76,800 點。另加入後驗查詢與先驗兩點後，每組共 98,688 點。A／B／C／D 依次有 32,128／29,280／11,585／18,035 點低於門檻，均經 20 μV 步長的五點差分確認。同偏壓 V1.1 參考未見低於門檻的斜率。
- 三個種子的 C 對 B 都改善 $I_D$，但 $Q_G$ 都退步。C 的弱反轉電流對數誤差中位數仍有 2.01 decade。D 雖然較小，切換點附近的斜率和 DC 求解仍需重新驗證。

## 反相器與 Newton 軌跡

測試用 3.3 V、0.5 pF 的反相器，$L=1$ μm、$W_n/W_p=10/20$ μm。按測試索引配成八對，每對掃 33 個輸入電壓。沿用既有 [Bench](../examples/bsim3_compare/bench.py)，每顆使用各自的固定後驗平均。沿掃描方向沿用上個解，失敗後下個工作點重新起始。三個訓練種子使用同八對元件，故每列是 792 次求解，只有 264 個不同的元件對與偏壓組合。

| 模型 | 種子 17 失敗 | 種子 18 失敗 | 種子 19 失敗 | 合計失敗／792 |
|---|---:|---:|---:|---:|
| V1.1 | 0 | 0 | 0 | 0 |
| A | 128 | 4 | 4 | 136 |
| B | 0 | 136 | 7 | 143 |
| C | 0 | 24 | 8 | 32 |
| D | 93 | 119 | 4 | 216 |

全部 527 次網路 DC 失敗都曾出現負的節點 Jacobian $J=g_{ds,n}+g_{ds,p}$，收斂案例沒有出現負 $J$。523 次失敗在最後六次試探中呈現兩點往返，判準為間隔兩次的電壓差小於 10 nV 且總跨度大於 1 μV。這是本測試台的觀察，仍無法推論所有電路都會因單顆負斜率而失敗。

下圖是種子 18、第 0 對、$V_{\rm in}=1.65$ V。C 在第 58 次評估時 $V_{\rm out}=2.4521$ V、$J=-15.31$ μS、殘差約 96.08 μA，原始 $-F/J$ 為 +6.28 V。測試台將更新限在 +0.25 V，下個點 2.7021 V 的 $J$ 變成 +39.41 μS，原始修正為 −2.43 V，再限為 −0.25 V。這一來一回讓殘差無法降到 1 pA 的停止門檻。

![同一輸入下各模型的輸出、殘差、節點斜率和實際更新量](figures/cvae-newton.png)

另以原始試跑權重重播第一輪的一對 DC 案例，原有 58 次失敗都可重現，均曾出現負 $J$ 和兩點往返。第二輪種子 17 第 0 對另試 100 ps 脈波，A 在初始 DC 失敗，V1.1、B、C、D 各完成 121 個時間點。尚未驗收延遲與增益精度。

## 如何重跑與查錯

[第二輪筆記本](https://colab.research.google.com/github/sorrowful123/Electronic-device-X-circuit-Simulator/blob/compact-ml/examples/mos_cvae/MOS_CVAE_Split.ipynb)預設執行 `pilot`、A/B/C、一對 DC。完整重現表格可打開 `INCLUDE_D`、`PAIRS=8`，分別設定 `TRAIN_SEED` 為 17、18、19。種子 17 另設 `PULSE_PS=100`。更改 `MONO_WEIGHT` 會改用不同結果目錄。需要跨執行階段續訓時，在第一次執行前開啟 `SAVE_TO_DRIVE`。開始前請重新啟動曾載入另一版本程式的執行階段。

從專案根目錄在 Python 3.12、PyTorch 2.8 CPU、NumPy 2.3.5、SciPy、threadpoolctl、matplotlib、pandas 環境執行下列指令。

```sh
python -m examples.mos_cvae.study --root /tmp/split-study --profile pilot --device cpu --prune --pairs 8 --train-seed 17 --pulse-ps 100
python -m examples.mos_cvae.study --root /tmp/split-study --profile pilot --device cpu --prune --pairs 8 --train-seed 18
python -m examples.mos_cvae.study --root /tmp/split-study --profile pilot --device cpu --prune --pairs 8 --train-seed 19
python -m unittest tests.test_mos_split tests.test_mos_cvae tests.test_compact tests.test_compact_bench -q
```

| 檔案 | 建議用途 |
|---|---|
| `study.json`、`runtime.json` | 核對配置、種子與裝置。`smoke`、`pilot`、`full` 預設資料種子分別為 137、20261230、20261229 |
| `A`、`Bn`、`Bp`、`Cn`、`Cp` | 訓練歷史、最佳權重、續訓檔。D 的 `taylor.pt` 與 `pruning.json` 分別保存在 `Cn`、`Cp`。降回 A/B/C 評估時以 `comparison.csv` 的列為準 |
| `comparison.csv`、`by_polarity.csv`、`curves.csv` | 依架構、極性、幾何和電性分量查看 NRMSE。原始檔比例乘 100 才是百分比。`comparison.csv` 的 DC 欄只看第 0 對 |
| `prior_errors.csv`、`screen.csv`、`negative.csv` | 先驗分布偏差，按設計與來源分列的負斜率，以及五點差分複核值。先驗使用獨立的同設計參考群 |
| `pair_trials.csv` | 所有要求的元件對及 33 點 DC，含兩顆元件 ID、狀態、迭代數、是否兩點往返、負節點斜率出現次數及最小值 |
| `inverter.csv`、`newton.csv`、`dc_trials.csv` | 第 0 對的求解結果、每次試探及每點診斷。其他對在 `pairs/<索引>/`。`applied_V` 是下一次試探與當次的實際電壓差，最後一列留空。暫態的 Jacobian 還包含電荷偏導除以步長 |
| `learning.png`、`comparison.png`、`newton.png`、`transfer.png`、`output.png` | 訓練與約束、跨組比較、第一對的迭代軌跡與單顆掃描。筆記本可另外切換元件、輸入電壓及分布圖 |

`full` 要使用獨立資料。這輪未執行完整訓練，亦未驗證實際製程。下一步建議先用訓練與驗證元件在基板短接、切換區及電源軌附近增加工作點，針對 C 的殘餘負斜率、$Q_G$ 和先驗散布逐項確認。只有在新資料上驗證偏導、收斂與電荷準確度後，才考慮部署或繼續提高壓縮率。保留原始 $I,Q$ 及一致的 Jacobian，不向求解器提供經裁切的電導。
