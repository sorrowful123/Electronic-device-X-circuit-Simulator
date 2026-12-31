# 第二十輪 MOS VAE｜輸出電導的損失係數設為 25

[七頁圖表](figures/curve-gds/MOS-gds25.pdf) · [Colab](../examples/mos_cvae/MOS_Curve_gds25.ipynb) · [訓練](../examples/mos_cvae/curve_gds.py) · [統計](../examples/mos_cvae/gds_report.py) · [第十九輪基準](mos-curve-vae.md)

**直接加權會退步。把初始電導調到 mS 量級後，在相同起點比較，係數 25 讓八條組未見掃描的輸出電導 RMSE 從 103.30 降到 51.41 µS。** 仍有局部負電導，不能保證單調性。

## 只對 ANN 加入電導監督

第十九輪只用電流標籤。沿用三維 VAE 後驗均值，固定同一顆元件的 $z$，保持 $30\times 2$ Tanh ANN 和 $I_D=V_{DS}10^y$。令 $y^*=\log_{10}(I_D^*/V_{DS})$，電流用 A，電壓用 V。新增項為

$$
L=\operatorname{MSE}(y,y^*)+0.005\,W_1(y,y^*)+
\lambda_{ds}\operatorname{mean}\left[
\left(\frac{\partial I_D/\partial V_{DS}-g_{ds}^*}{s_{ds}}\right)^2
\right].
$$

- 係數取 0 或 25。$g_{ds}^*$ 由 V1.1 四端自動微分取得。PyTorch 對 ANN 的電流求汲壓偏導，再將電導誤差反傳至參數。未加入跨導、單調性或電荷損失。
- $s_{ds}$ 使用各組訓練集參考 $g_{ds}$ 的 RMS，兩條組為 1.73504 mS，八條組為 1.44518 mS。驗證沿用訓練尺度與同一目標函數選模。25 乘在正規化後的 MSE 外。實際量測若只有兩條轉移曲線，需要另外取得汲壓方向的斜率資訊才能使用這項監督。
- 第十九輪起點的訓練電導 RMS 約為 0.87 至 1.53 S。以八條組種子 21 為例，更新前原始電流目標約 38.86，加權電導項約 1,100 萬。直接試驗後追加 mS 初始化對照，僅把最後一層的初始偏置減 3，因此起始 $I_D$ 和 $g_{ds}$ 都縮小至千分之一。偏置仍可訓練，推理公式不變。
- 兩種起點分別配對比較 0 和 25。沿用第十九輪 VAE 權重、原始電流基準及測試元件。其餘 ANN 從對應起點重新訓練，固定批次順序，每批 256 點，Adam 20,000 步，每 200 步驗證。種子為 21、22、23。對不同目標函數比較電性，不能直接比較損失值。

## 未見掃描

V1.1 合成 NMOS，W/L = 10/0.55 µm，300.15 K，零基板偏壓。160 顆訓練、32 顆驗證、64 顆測試、1,024 顆獨立生成參考。所有組別的 Encoder 均只看兩條轉移曲線。兩條與八條指 ANN 的訓練資料。測試採用[原有四條未見掃描](mos-curve-vae.md)，誤差取三種子中位數，電流與跨導以參考絕對峰值正規化。負電導比例合計每組 51,456 個測試位置，門檻為 −10 pS。掃描交點按各條曲線計入。

| ANN | 初始化 | 係數 | 電流 NRMSE | 跨導 NRMSE | 電導 RMSE (µS) | 負電導比例 |
|---|---|---:|---:|---:|---:|---:|
| 兩條 | 原始 | 0 | 5.697% | 12.92% | 242.97 | 38.94% |
| 兩條 | 原始 | 25 | 10.202% | 32.21% | 302.21 | 59.68% |
| 兩條 | mS | 0 | 4.773% | 11.91% | 219.90 | 41.51% |
| 兩條 | mS | 25 | 3.965% | 9.18% | 184.15 | 25.90% |
| 八條 | 原始 | 0 | 1.333% | 6.34% | 120.80 | 21.87% |
| 八條 | 原始 | 25 | 12.609% | 33.95% | 318.63 | 55.00% |
| 八條 | mS | 0 | 1.268% | 5.77% | 103.30 | 18.47% |
| 八條 | mS | 25 | 0.500% | 2.82% | 51.41 | 10.05% |

八條組在 mS 起點的三個種子，輸出電導 RMSE 分別從 92.37、103.30、129.69 降到 24.32、51.41、69.09 µS。扣除各偏壓的元件平均後，變異 R² 中位數由 0.9535 升至 0.9908。這是三個種子下的結果，未搜尋最佳係數。

![八條訓練曲線的跨導與電導](figures/curve-gds/transfer.png)

## 哪裡仍有負電導？

八條組在 mS 起點把係數由 0 調到 25，低於 −1 µS 的次數由 8,203 減到 3,560。以下門檻改回 −10 pS，每列各 12,864 次。

| 未見掃描 | 係數 0 | 係數 25 |
|---|---:|---:|
| 固定汲壓 0.7 V | 2,116 | 4,293 |
| 固定汲壓 1.8 V | 2,963 | 7 |
| 固定閘壓 1.5 V | 1,444 | 871 |
| 固定閘壓 2.8 V | 2,981 | 0 |

![逐偏壓負電導比例](figures/curve-gds/sign.png)

在 $V_{GS}=1.5$ V、$V_{DS}=1.2$ V，V1.1 的平均電導為 +24.39 µS，原始電流基準為 −18.03 µS。mS 初始化下由係數 0 的 −5.43 變成係數 25 的 +27.96 µS。這裡先取元件平均再取種子中位數。整體改善仍伴隨 0.7 V 汲壓切面的退步。另在觀測網格上，八條 mS 組的 RMSE 由 42.58 降至 14.77 µS，但負電導比例由 1.42% 升至 1.96%。誤差大小和符號應分別追蹤。

## 重跑

程式版本 40eeb0b，PyTorch 2.8 CPU 雙精度。環境需求同第十九輪。新目錄會先訓練原始基準，有原始權重則重用。第二條命令可直接使用解壓後包含 curves01 的根目錄重做評估。Colab 選 full、種子 21 並勾選 THREE_SEEDS 可跑完整比較。

~~~sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B -m examples.mos_cvae.curve_gds --root /tmp/gds20 --workers 3
python3 -B -m examples.mos_cvae.curve_gds --root /tmp/gds20 --evaluate-only
python3 -B -W error -m unittest tests.test_mos_curve_gds tests.test_mos_curve_vae tests.test_mos_ann_silu tests.test_mos_ann_heads tests.test_mos_anchor_gm tests.test_mos_bias_maps tests.test_mos_single_device tests.test_mos_cvae tests.test_compact tests.test_compact_bench
~~~

[原始表格](figures/curve-gds)的 offset 為初始化偏置調整量，weight 為電導權重。summary 彙總結果，scores 分種子，sign 另列低於 −1 µS 的數量和最小值，prior 為生成分布，history 為訓練與驗證損失，audit 為差分檢驗。未評估實測雜訊、PMOS、非零基板偏壓、電荷或電路收斂。
