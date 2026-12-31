# 第十七輪 MOS ANN｜單顆元件的電流與斜率

[13 頁中文報告](figures/ann-heads/ANN-Heads.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_Heads.ipynb) · [訓練](../examples/mos_cvae/ann_heads.py) · [評估](../examples/mos_cvae/ann_head_report.py) · [第十四輪](mos-ann-sigmoid.md) · [第十六輪](mos-cvae-bias-maps.md)

**C 的整體電流及輸出電導誤差最小。E 保證汲極電流隨汲壓單調，在先前電流反向變化的區間也較準。** 兩者尚未同時達到整體精度、單調性和源汲互換對稱的目標。本輪只比較單顆 V1.1 合成 NMOS 的偏壓內插，沒有變更 V1.1 或電路求解器。

![固定閘壓的汲極掃描，左欄電流與電導監督，右欄僅電流](figures/ann-heads/drain.png)

## 用相同偏壓比較五種網路

沿用名目內在 NMOS，W/L = 10/0.55 µm、300.15 K。全程不使用 Encoder、抽樣、KL、電荷支路或負電導懲罰。三個電壓分量 $V_{GS},V_{DS},V_{SB}$ 各為 0 至 3.3 V，源極接地。端點間電壓可能超過 3.3 V，僅用於合成對照。

用 $d=V_D-V_S$、$V_M=(V_D+V_S)/2$。各組使用相同 128 × 9 Tanh 網路主體，首層後有四個兩層殘差區塊。保留第十四輪輸入中的四個零、兩個幾何常數與溫度比 1，以配對初始權重。A、B、C 使用同一個初始讀出向量，C 的初始電流及四端偏導經測試與第十四輪 II-D 一致。本輪另行訓練，移除不使用的讀出列，權重未沿用。數值以 V、A、S 表示。

| 組別 | 其餘三個輸入 | 電流函數 | 參數量 |
|---|---|---|---:|
| A 直接線性 | $V_G-V_M,V_B-V_M,d$ | $10^{-3}h$ | 133,633 |
| B Sinh | 同 A | $10^{-12}\sinh h$ | 133,633 |
| C 原 Softplus | $V_G-V_M,V_B-V_M,d^2$ | $10^{-3}d\,\mathrm{softplus}(h)$ | 133,633 |
| D 單調網路 | $V_{GS},V_{BS},0$ | 正權重汲壓路徑，扣除零偏壓輸出 | 138,433 |
| E 單調基底 | 同 D | 12 個中心與寬度可學習的 Tanh | 138,277 |

A、B 需自行學習過原點，故給有號 $d$。C 的係數對源汲交換不變。D、E 的條件網路排除汲壓，讓對 $V_D$ 微分時各係數固定，另將 $d$ 直接傳入以下函數。五組的偏壓座標、輸出尺度與約束均有差異，不能將結果歸因於單一激活函數。

### D 和 E 的單調性

兩組皆令 $I_D=G_0d+\sum_{k=1}^{12} A_k[f_k(d)-f_k(0)]$，其中 $G_0=2\times10^{-5}\,\mathrm{softplus}(h_0)$，$A_k=(10^{-3}/12)\,\mathrm{softplus}(h_k)$。$G_0$ 單位 S，$A_k$ 單位 A。

- D 用 $f(d)=\tanh[W\tanh(wd+b)+t]$。$W,w$ 由共享可訓練參數經 Softplus 逐項轉換，非負。偏置 $b,t$ 隨閘極及基板偏壓改變。每一層沿汲壓方向的導數皆由非負項組合而成。
- E 用 $f_k(d)=\tanh[(d-b_k)/s_k]$，其中 $s_k=0.02+\mathrm{softplus}(t_k)$，中心和寬度以 V 計。故 $g_{ds}=G_0+\sum_k(A_k/s_k)\,\mathrm{sech}^2[(d-b_k)/s_k]\ge0$。基底函數具有解析導數，訓練及測試都從電流自動微分。

兩式都保證 $I_D(0)=0$。限制僅作用於固定其他端點時的汲壓方向，未保證 $g_m$ 的正負。若量測確有負微分電阻，這個限制會排除該段行為。

## 取樣、監督與選模

- 原始組 pilot 為 1,024 個擾亂 Sobol 偏壓。加密組 dense 將同一序列延伸至 4,096 點，保留前 1,024 點，仍有四分之一限制閘壓至 1.5 V，另四分之一限制汲壓至 0.15 V。各組共用 192 個獨立驗證點。加密是看過第一批結果後追加的探索性對照。
- 兩種監督都使用線性電流誤差除以訓練集電流 RMS 後的 MSE，加上 $\mathrm{asinh}(I_D/10^{-12})$ 的 MSE 除以 16。IG 再加上 $\partial I_D/\partial(V_G,V_D,V_B,V_S)$ 四分量各自按訓練 RMS 正規化的平均平方誤差。I 的訓練及選模均不讀電導標籤。I 仍使用無噪聲模擬電流。
- 每個設定各用種子 21、22、23。每批 64 點，Adam 共 1,536 步，餘弦學習率 0.002 至 0.00002，梯度範數上限 5，每 32 步依該組驗證目標選一次，保留最低值。相同訓練點數與種子下，五種輸出和兩組監督的取樣次序相同。總更新數固定，兩種點數各相當於 96、24 遍，不能解讀成單獨改變局部密度。
- 測試 $V_{SB}=0,0.5,1.5$ V，每個平面 $V_{GS},V_{DS}$ 間距 50 mV，共 4,489 點。另列第十四輪四條各 129 點的掃描，與平面分開統計。模型以整顆固定元件的未見偏壓評估，測試偏壓不參與訓練或驗證選模。

## 主要結果

以下固定 $V_{SB}=0.5$ V，各自計算 4,489 點的 RMSE。電流再除以該平面 V1.1 電流絕對峰值。誤差取三種子中位數，負值次數統計 $g_{ds}<-10$ pS，分母各為 13,467。箭頭從原始取樣指向加密取樣。

| 監督 | 模型 | 電流 NRMSE (%) | 輸出電導 RMSE (µS) | 負電導次數 |
|---|---|---:|---:|---:|
| IG | A | 3.210 → 4.206 | 152.87 → 237.15 | 7,623 → 6,693 |
| IG | B | 0.202 → 0.223 | 104.79 → 67.98 | 853 → 886 |
| IG | C | 0.092 → 0.087 | 12.98 → 12.34 | 1,033 → 927 |
| IG | D | 0.343 → 0.315 | 39.98 → 40.72 | 0 → 0 |
| IG | E | 0.346 → 0.258 | 45.12 → 38.37 | 0 → 0 |
| I | A | 11.266 → 10.487 | 540.45 → 613.99 | 4,871 → 4,040 |
| I | B | 0.322 → 0.280 | 173.15 → 178.19 | 859 → 981 |
| I | C | 0.257 → 0.299 | 27.96 → 31.52 | 1,995 → 1,824 |
| I | D | 0.729 → 0.667 | 106.33 → 98.56 | 0 → 0 |
| I | E | 0.449 → 0.488 | 64.14 → 70.88 | 0 → 0 |

**轉折區仍有差距。** 固定 $V_{GS}=1.50$ V。加密 IG 組在 $V_{DS}=0.35$ V 的電導中位數為 C 176.12、D 211.02、E 151.21 µS，均高於 V1.1 的 101.91 µS。到 0.80 V，V1.1 為 15.32 µS，C 的三個種子分別為 −1.98、+1.70、−22.32 µS，E 為 14.02、7.99、14.83 µS。從 0.75 增至 0.85 V 的電流差，V1.1 為 +1.53 µA，C、D、E 的中位數分別為 −0.21、+2.40、+1.40 µA。

**電路限制。** 加密 IG 組在三個平面及三個種子中，A、B 於零汲壓的最大電流絕對值達 303.67、40.19 µA，C、D、E 為零。另在 $V_{DS}=0.05$ V、$V_{GS}>0.1$ V 的點互換源汲，計算交換前後電流相加的絕對峰值。C 為零，D、E 分別為 13.63、8.95 µA。反向偏壓屬訓練範圍外的結構檢查。尚未測試真實量測、PMOS、暫態或 ANN 電路收斂。

## 數據及重現

[原始平面](figures/ann-heads/pilot/scores.csv) · [加密平面](figures/ann-heads/dense/scores.csv) · [原始四條掃描](figures/ann-heads/pilot/sweeps.csv) · [加密四條掃描](figures/ann-heads/dense/sweeps.csv) · [原始數值檢查](figures/ann-heads/pilot/audit.csv) · [加密數值檢查](figures/ann-heads/dense/audit.csv)。每個目錄另有 history.csv。scores 的 id、gm、gds、gmb 是無因次比值，後綴 A 和 S 是 SI 值。signals.npz 保存在實驗輸出目錄，v 為 G、D、B、S，reference 及 IG_E_21 等陣列依序為電流、跨導、輸出電導、基板跨導。先依基板、汲極、閘極順序列三個平面，再列四條掃描。

環境需 PyTorch、NumPy、threadpoolctl、SciPy、Matplotlib 與 Noto Sans CJK 字型。下列指令會重用同目錄已完成的權重。需重新訓練時另選根目錄。兩份六頁圖表依序為合編報告第 2–7、8–13 頁，首張摘要另編。

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for profile in pilot dense; do
  python3 -B -m examples.mos_cvae.ann_heads --root /tmp/ann17 --profile "$profile" --workers 3
  python3 -B -m examples.mos_cvae.ann_head_report --root /tmp/ann17 --profile "$profile"
done
python3 -B -W error -m unittest tests.test_mos_ann_heads tests.test_mos_anchor_gm tests.test_mos_bias_maps tests.test_mos_single_device tests.test_mos_cvae tests.test_compact tests.test_compact_bench
```
