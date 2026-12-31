# 第十八輪 MOS ANN｜SiLU 對電流和電導擬合的影響

[10 頁中文圖表](figures/ann-silu/ANN-SiLU.pdf) · [Colab](../examples/mos_cvae/MOS_ANN_SiLU.ipynb) · [訓練與評估](../examples/mos_cvae/ann_silu.py) · [輸出公式與單調性推導](mos-ann-heads.md)

**同一套訓練設定下，E 組換成 SiLU 有助於降低整體輸出電導誤差，C 組則明顯變差。** 若以整個偏壓平面的誤差選模型，C 搭配 Tanh 仍最準。若要保證汲壓方向單調，值得保留 E 搭配 SiLU，同時檢查局部電導和源汲交換誤差。

## 只改九層隱藏層

沿用第十七輪單顆 V1.1 內在 NMOS，W/L = 10/0.55 µm，300.15 K。比較 $\tanh(x)$ 與 $\mathrm{SiLU}(x)=x\sigma(x)$。首層和四個兩層殘差區塊的激活函數一起換，殘差相加後不另加激活。保留相同的逐層初始權重、偏壓、批次次序、輸出式和訓練預算，未替任一激活函數單獨調參。每組均從同一個電流函數以自動微分得到四端偏導。

用 $d=V_D-V_S$。以下電壓以 V、電流以 A 表示。兩個模型都滿足 $I_D(0)=0$。

- **C，133,633 個參數**。用源汲中點相對電壓與 $d^2$ 預測 $G=10^{-3}\mathrm{softplus}(h)$，再取 $I_D=dG$。交換源汲時電流反號。因為 $g_{ds}=G+d\,\partial G/\partial V_D$，即使 $G>0$，第二項仍可能讓局部斜率變負。
- **E，138,277 個參數**。網路以 $V_{GS},V_{BS}$ 產生 $G_0,A_k,b_k,s_k$，參數對 $V_D$ 固定。輸出保留 12 個 Tanh 基底，$G_0,A_k,s_k$ 皆為正。即使隱藏層用 SiLU，仍有

$$
g_{ds}=G_0+\sum_{k=1}^{12}\frac{A_k}{s_k}
\operatorname{sech}^{2}\left(\frac{d-b_k}{s_k}\right)\geq 0.
$$

SiLU 本身光滑，在負半軸部分區域斜率為負。E 的單調性來自輸出結構。這個約束只適用於預期正向電流隨汲壓不減的元件區域，會排除真實負微分電阻。

## 如何解讀結果

三個電壓分量 $V_{GS},V_{DS},V_{SB}$ 各自取 0 至 3.3 V，部分端點壓差高於 3.3 V。pilot 取 1,024 個 Sobol 偏壓，dense 將同一序列延伸到 4,096 點。沿用[原本的取樣與損失](mos-ann-heads.md#取樣監督與選模)。I 用線性和 asinh 電流損失訓練與選模，IG 另加四端偏導依各自訓練 RMS 正規化的 MSE。電導未套用 asinh。

每批 64 點，Adam 共 1,536 步，餘弦學習率由 0.002 降至 0.00002，每 32 步在 192 個驗證偏壓選最低驗證損失。每個設定各用種子 21、22、23。新訓練 24 個 SiLU 模型，重讀第十七輪的 24 個 Tanh 模型，確認測試預測與原存檔相同。測試平面 $V_{SB}=0,0.5,1.5$ V 各有 67 × 67 點，間距 50 mV。另列四條各 129 點的獨立掃描。

下表採用 **4,096 點訓練、$V_{SB}=0.5$ V 測試**。每個誤差先對整個平面算 RMSE，再取三種子中位數。百分比以各參考量的平面絕對峰值正規化。負值統計三個種子合計 13,467 點中 $g_{ds}<-10$ pS 的次數。該平面 V1.1 的最小電導為正。

| 監督 | 模型 | $I_D$ (%) | $g_m$ (%) | $g_{mb}$ (%) | $g_{ds}$ RMSE (µS) | 負值次數 |
|---|---|---:|---:|---:|---:|---:|
| IG | C Tanh | 0.087 | 0.563 | 0.765 | 12.34 | 927 |
| IG | C SiLU | 0.222 | 1.141 | 1.070 | 29.08 | 1,608 |
| IG | E Tanh | 0.258 | 1.103 | 0.740 | 38.37 | 0 |
| IG | E SiLU | 0.174 | 0.751 | 0.755 | 23.93 | 0 |
| I | C Tanh | 0.299 | 1.766 | 1.878 | 31.52 | 1,824 |
| I | C SiLU | 0.494 | 2.861 | 2.869 | 47.64 | 2,408 |
| I | E Tanh | 0.488 | 2.811 | 3.050 | 70.88 | 0 |
| I | E SiLU | 0.408 | 2.624 | 3.360 | 66.26 | 0 |

**改善集中在哪裡？** IG 的 E 組換用 SiLU，整個平面的 $g_{ds}$ RMSE 下降 37.6%。按參考 $|g_{ds}|$ 分段，小於 1、1 至未滿 50、至少 50 µS 的誤差分別由 0.29、13.99、58.65 降到 0.19、11.14、36.48 µS。只用電流時，整體降幅約 6.5%，中間區段反而從 16.17 升至 16.34 µS。在 $V_{SB}=0$ V，僅電流的 E 組也由 82.41 略升到 82.84 µS。

**對種子敏感嗎？** 在 0.5 V 平面，IG 的 E 組三個種子依序從 29.31、38.37、50.11 降到 28.58、23.93、22.43 µS。1,024 點重複相同方向，E 的中位數由 45.12 降至 26.66 µS。合併兩種取樣，IG 的 E 六對均改善，C 六對均變差。僅用電流時 E 改善五對。兩種取樣有重疊，三個種子也代表同一顆合成元件，不能推論對實際製程的泛化。

## 整體誤差與局部斜率

![固定閘壓，汲壓掃描的電流及輸出電導](figures/ann-silu/drain.png)

固定 $V_{GS}=1.5$ V、$V_{SB}=0.5$ V，在灰帶內 $V_{DS}=0.8$ V 時，V1.1 的 $g_{ds}$ 為 **+15.32 µS**。共同監督下，E Tanh 為 +14.02、E SiLU 為 +21.90 µS。這一點 Tanh 更準。C Tanh 為 −1.98、C SiLU 為 −42.71 µS。汲壓從 0.75 升到 0.85 V 時，V1.1 電流增加 1.53 µA，而 C SiLU 減少 4.22 µA。

![固定汲壓，跨導與輸出電導對閘壓的變化](figures/ann-silu/transfer.png)

右下圖固定 $V_{DS}=1.8$ V。在 $V_{GS}=3.3$ V，V1.1 的 $g_{ds}$ 降至 62.02 µS，四個模型仍預測 95.92 至 102.99 µS。即使右上圖的跨導看來接近，這一段的汲壓偏導仍需改善。各圖逐點取種子中位數，不能把整條中位數曲線當成一顆訓練完的模型。

## 數值檢驗與限制

- 48 個模型各在 106 個偏壓以 20 µV 五點差分核對四端偏導，最大絕對差低於 $2.44\times10^{-13}$ S。零汲壓電流均為零。源汲互換檢查在 50 mV 切面進行，C 殘差為零，dense IG 的 E SiLU 最大殘差為 7.26 µA。反向偏壓在訓練範圍之外。
- 固定 $V_{SB}=0.5$ V，取 169 個內部網格點和兩個局部點。分別對閘壓與汲壓算 $|g(V+h)-g(V-h)|$。$h$ 從 10 mV 縮至 10 µV 時，48 個模型中最大的跨導差從 82.44 降至 0.083 µS，輸出電導差從 235.24 降至 0.237 µS。取樣範圍內的變化隨間距縮小。此檢查無法證明 Newton 收斂，也不能判定外插品質。
- 本輪只看單顆合成元件的偏壓內插，未加入量測噪聲、電荷或 CVAE。尚未決定部署模型。可另以固定模型和偏壓比較不同電導損失，持續檢查小電導、轉折區和高閘壓端。

## 重跑

程式版本 bf65829，PyTorch 2.8 CPU 雙精度。需要 NumPy、SciPy、PyTorch、threadpoolctl、Matplotlib 與一款 Noto Sans CJK 字型。Colab 預設單種子，勾選 THREE_SEEDS 以重現三種子設定。兩個 profile 各產生五頁，合訂版先列 dense 再列 pilot。

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B -m examples.mos_cvae.ann_silu --root /tmp/ann18 --profile dense --workers 3
python3 -B -m examples.mos_cvae.ann_silu --root /tmp/ann18 --profile pilot --workers 3
python3 -B -W error -m unittest tests.test_mos_ann_silu tests.test_mos_ann_heads tests.test_mos_anchor_gm tests.test_mos_bias_maps tests.test_mos_single_device tests.test_mos_cvae tests.test_compact tests.test_compact_bench
~~~

重跑會重用同一目錄中的完整權重。兩種激活各有獨立檔名，第十七輪缺少激活欄位的權重按 Tanh 讀取。結果保存在 heads01 下各規模的 silu-comparison 目錄。下載的權重包解壓後可指定該根目錄重建圖表。

[4,096 點數據](figures/ann-silu/dense) · [1,024 點數據](figures/ann-silu/pilot)。scores 與 sweeps 分列平面與額外掃描，summary 彙總 0.5 V 平面，history 列出訓練和驗證損失，bands 按電導分段，audit 與 continuity 保存導數檢查。原始電流與電導使用 A、S，欄名註明 µS 者除外。
