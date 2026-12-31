# 第十六輪 MOS CVAE｜電流與電導的偏壓分布

[中文導讀與九張圖](figures/cvae-bias-maps/CVAE-Bias-Maps.pdf) · [各種子電導](figures/cvae-bias-maps/seeds-gds.png) · [數據](figures/cvae-bias-maps/maps.npz) · [前一輪權重的訓練方法](mos-cvae-anchor-gm.md)

**兩種 Decoder 在相近偏壓高估輸出電導，沿汲極掃描再轉為低估。** 固定 $V_{GS}=1.50$ V，九層模型在 $V_{DS}=0.35$ V 將平均電導從參考的 102.06 µS 估成 212.29 µS。到 0.80 V 時，參考值為 15.39 µS，預測值為 −39.07 µS。這兩個偏壓的電流偏差只有約 8.35、7.17 µA。平均電流接近仍需檢查局部斜率。

![固定閘壓的電流和導數](figures/cvae-bias-maps/drain-cuts.png)

## 怎麼讀圖

沿用第十五輪的 64 顆獨立合成 NMOS（抽樣種子 20270411），內在 V1.1，W/L = 10/0.55 µm，300.15 K，源極接地，$V_{SB}=0.5$ V。橫軸 $V_{GS}$、縱軸 $V_{DS}$ 各為 0 至 3.3 V，間距 50 mV，共 4,489 點。這是合成模型的測試範圍，實際製程適用性待確認。

固定 Encoder 觀測 $(V_{GS},V_{DS},V_{SB})=(1.5,1.8,0)$ V。V 只看電流，Vgm 在同點另看跨導。每顆以後驗平均 $z$ 查詢整片平面，微分保持 $z$ 不變。B 為 256 × 3 Tanh，D 為 128 × 9 殘差 Tanh。兩種觀測、兩個 Decoder、三個種子合計 12 組既有權重，沒有重訓。

![九層電流及跨導觀測組](figures/cvae-bias-maps/Vgm-D.png)

- 每一點取同顆 $e_i=y_{i,\mathrm{V1.1}}-\hat y_i$。前三圖為電流、跨導、輸出電導的元件平均殘差，再平均種子。藍色為高估，橘色為低估。最大偏差取**平均後**的絕對峰值。標準差圖用各種子 64 顆電流殘差的樣本變異數平均再開根號。
- [三層圖](figures/cvae-bias-maps/Vgm-B.png)和九層圖採共同色階。取各自 Vgm 組平均輸出電導殘差絕對值最大的 449 點，三個種子同號者分別有 449、428 點。這是描述性統計，種子共用測試卡。
- 在 (1.55, 0.55) V，九層平均電流殘差 −19.82 µA，元件間標準差 3.66 µA。在 (3.30, 0.55) V，平均 +5.62 µA，標準差 36.29 µA。共同加法修正只能移動平均值。
- [逐種子數據](figures/cvae-bias-maps/scores.csv)的 `bias_fraction` 是各偏壓的元件平均殘差平方加總，除以各偏壓的元件均方誤差加總。它含有限樣本的平均值波動。對固定模型而言，這個比例反映逐點加上該樣本平均殘差可消去的平方誤差，不能直接當作新元件改善率。

## 用驗證卡的電流檢查局部斜率

每個模型及閘壓分別計算八顆驗證卡的平均電流殘差。以 $h=50$ mV、$t=(V_{DS}-V_0)/h$，在 $t=-2,-1,0,1,2$ 擬合 $a+bt+ct^2$，對 64 顆測試卡的預測電導加上 $(b+2ct)/h$。擬合只用校準卡的電流。主網格用視窗中心，另外用 $V_0=1.50$ V 的多項式在未參與擬合的 1.525 V 評估。這些卡曾用於選模，結果屬於探索性校準。

| Vgm 觀測組 | 內部網格 RMSE (µS) | 1.525 V RMSE (µS) | 內部網格負電導次數 |
|---|---:|---:|---:|
| 三層 | 21.19 → 14.27 | 11.91 → 4.94 | 85,860 → 15,667 |
| 九層 | 24.69 → 14.63 | 18.90 → 3.58 | 81,024 → 25,350 |

[逐組校準結果](figures/cvae-bias-maps/local.csv)以每個種子的所有元件和工作點計算 RMSE，表列三種子的中位數。內部網格 $V_{DS}=0.10$ 至 3.20 V，每個種子 270,144 點。負值次數是三種子合計 810,432 次檢查中低於 −10 pS 的次數。留出線每種子 4,288 點。尚未把各視窗接成跨端電壓可微的電流函數，無法據此保證 Jacobian 一致或電路收斂。

## 舊散布圖的工作點

[兩個原偏壓的結果](figures/cvae-bias-maps/legacy.csv)區分後驗重建和先驗生成。先驗以種子 20270412 抽 4,096 個四維標準常態向量，同顆的兩點共用一個向量。只比較群體統計。舊圖的 (1.2, 0.1, 0) V 另行計算，不能從本次主圖直接讀取。

此處 V1.1 的電流平均與標準差為 65.57、3.85 µA。九層 Vgm 三種子的後驗重建平均為 64.30 至 65.42 µA，先驗生成的標準差卻達 11.09 至 18.55 µA。訓練、資料及模型版本和舊圖不同，無法將差異歸因於單一改動。

## 重跑

已有 NumPy、PyTorch、Matplotlib 及 threadpoolctl 的環境可直接從專案根目錄重畫，輸出九張圖的 PDF、PNG 及離線互動網頁。中文導讀另附於上方的合編 PDF。

```bash
mkdir -p /tmp/mos-maps16
cp docs/figures/cvae-bias-maps/maps.npz /tmp/mos-maps16/
python -B -c "from examples.mos_cvae.bias_map_plots import report; report('/tmp/mos-maps16')"
```

完整數值計算則使用第十五輪下載包的解壓根目錄，或先依前一輪指令產生相同權重。輸出目錄自行指定。

```bash
python -B -m examples.mos_cvae.bias_maps --root /tmp/mos-gm15 --out /tmp/mos-maps16 --workers 3
python -B -W error -m unittest tests.test_mos_bias_maps tests.test_mos_anchor_gm tests.test_mos_single_device tests.test_compact tests.test_compact_bench -v
```

`maps.npz` 中 `axis` 單位 V，`reference` 為 V1.1 的平均電流和兩項電導。每個模型以 `Vgm_D_21` 等名稱儲存，陣列維度依序為汲壓、閘壓、四個指標，順序與圖一致。數值採 A、S、S、A。[獨立有限差分檢查](figures/cvae-bias-maps/audit.csv)使用 20 µV 步距。
