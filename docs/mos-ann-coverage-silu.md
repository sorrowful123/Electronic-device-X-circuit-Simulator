# 第二十三輪　把單顆 NMOS 的 Tanh 換成 SiLU

[六頁比較圖](figures/ann-coverage-silu/ANN-Tanh-SiLU.pdf) · [Colab 筆記本](../examples/mos_cvae/MOS_ANN_Coverage_SiLU.ipynb) · [訓練](../examples/mos_cvae/ann_coverage.py) · [評估](../examples/mos_cvae/ann_coverage_report.py) · [繪圖](../examples/mos_cvae/ann_coverage_compare.py) · [配對測試](../tests/test_mos_ann_coverage_silu.py)

**現階段保留密集隨機取樣的 Tanh 作為基準。** SiLU 在僅有 48 個訓練偏壓時表現較好。增加到 4,096 個隨機點後，Tanh 的電流、跨導和輸出電導誤差都較小。SiLU 在網格及 Sobol 的小電導區有改善，但部分斜率仍然反號，尚未選定電路用模型。

## 同一顆元件，兩種隱藏層

三維測試集包含 4,096 個未參與訓練或選模的偏壓。前四個數值欄為各種子 RMSE 的中位數，末欄為三次合計 12,288 筆預測的次數。每個種子重複使用同一批測試點。V1.1 在這些點上沒有負輸出電導。

| 訓練偏壓 | 激活函數 | ID (µA) | gm (µS) | gds (µS) | gmb (µS) | gds < −1 µS |
|---|---|---:|---:|---:|---:|---:|
| 48 隨機 | Tanh | 3.368 | 12.39 | 11.56 | 5.71 | 674 |
| 48 隨機 | SiLU | 2.634 | 9.33 | 9.71 | 3.61 | 408 |
| 4,096 隨機 | Tanh | 0.877 | 4.08 | 5.34 | 1.08 | 58 |
| 4,096 隨機 | SiLU | 1.179 | 5.08 | 7.00 | 1.09 | 85 |
| 4,096 網格 | Tanh | 1.109 | 4.17 | 6.41 | 1.04 | 41 |
| 4,096 網格 | SiLU | 1.053 | 4.63 | 6.34 | 1.09 | 46 |
| 4,096 Sobol | Tanh | 0.996 | 4.23 | 6.15 | 1.13 | 57 |
| 4,096 Sobol | SiLU | 1.082 | 5.12 | 6.24 | 1.10 | 42 |

把三個密集組各自按種子配對，共 9 對。SiLU 在 3 對降低電流 RMSE、1 對降低跨導 RMSE、4 對降低輸出電導 RMSE。就密集隨機組而言，換用 SiLU 後這三個誤差的中位數分別增加 34.4%、24.5%、31.2%。48 點組的優勢沒有延伸到所有取樣方式。

![訓練與驗證損失](figures/ann-coverage-silu/loss.png)

## 為什麼要分開看斜率誤差和反號次數

固定 VDS = 0.7 V、VSB = 0.5 V 掃描 VGS。密集隨機組的 gds RMSE 從 7.26 升至 12.94 µS，同一條線上低於 −1 µS 的預測卻從 46 減至 20 次，每組各 795 筆。RMSE 衡量偏離幅度，反號計數關注負值出現頻率。小正值也可能離正確斜率很遠。

![密集隨機組的轉移特性](figures/ann-coverage-silu/transfer.png)

合計三個密集組與三個種子，再區分兩種負值門檻。−10 pS 略過近零的數值擾動，−1 µS 額外標出幅度較大的負值。兩者均為診斷門檻，未用於定義電路容許誤差。

| 評估範圍 | 每種激活函數的預測筆數 | Tanh < −10 pS | SiLU < −10 pS | Tanh < −1 µS | SiLU < −1 µS |
|---|---:|---:|---:|---:|---:|
| 0.7 V 轉移掃描 | 2,385 | 237 | 101 | 67 | 20 |
| 三維測試集 | 36,864 | 1,553 | 1,646 | 156 | 173 |

固定汲壓曲線上的反號變少，跨偏壓的整體反號仍略增。圖中的曲線是逐點中位數，不代表某次訓練的完整曲線。下圖另列每次訓練，避免中位數隱藏反號。

### 重看上輪出現負電導的那一次訓練

在密集隨機組的種子 22，固定 VGS = 1.375 V、VSB = 0.5 V，將汲壓從 0.69 V 掃到 0.71 V。電流以 µA 表示，最後一欄是中點的自動微分結果。

| 模型 | 0.69 V | 0.70 V | 0.71 V | 兩端電流變化 (nA) | 中點 gds (µS) |
|---|---:|---:|---:|---:|---:|
| V1.1 | 124.8166 | 124.9070 | 124.9974 | +180.81 | +9.041 |
| Tanh | 126.8642 | 126.8328 | 126.8063 | −57.84 | −2.893 |
| SiLU | 125.8320 | 125.8148 | 125.8015 | −30.52 | −1.526 |

SiLU 更接近參考電流，但沿汲壓方向仍在下降。在 0.7 V 兩側另取相距 1 mV 和 2 mV 的點，五點中心差分分別得到 −2.893302 和 −1.525845 µS，與兩種網路的自動微分一致。縮小電流誤差仍可能保留錯誤的局部斜率。

![四種取樣下逐次比較小電導區](figures/ann-coverage-silu/local.png)

### 小電導區還有哪些改善

在三維測試集選出 V1.1 輸出電導範圍為 1 ≤ gds < 50 µS 的 1,080 個偏壓。密集組共 9 對比較，SiLU 在 7 對降低了小電導 RMSE，其中網格和 Sobol 各有 3 對。網格中位數由 5.33 降到 4.48 µS，Sobol 由 5.57 降到 4.13 µS。但三個密集組在這個區間的負值次數合計仍從 250 增至 283 次，門檻為 −10 pS。

反過來看固定 VGS = 2.5 V、VSB = 0.5 V 的輸出曲線。密集隨機組的 gds RMSE 從 7.52 增至 9.95 µS。兩種網路在這條曲線上都未出現低於 −10 pS 的電導。

![密集隨機組的輸出特性](figures/ann-coverage-silu/output.png)

## 基板電荷與數值檢查

Sobol 種子 21 是前輪的異常案例。這次 SiLU 的基板電荷絕對值中位數為 21.0855 fC，V1.1 為 21.0859 fC。四端電荷相對二範數誤差從 73.05% 降至 0.0883%，電容矩陣從 30.92% 降至 1.61%。這一對的差別很大，另外兩個種子的 Tanh 四端電荷誤差原本就低於 0.1%。尚不能據此認定 SiLU 可防止電荷擬合失敗。

![逐次比較電荷、電容與小電導誤差](figures/ann-coverage-silu/diagnostics.png)

核對八份資料與 12 份 Tanh 權重均與第二十二輪相同。重算 Tanh 的電性、歷程、局部結果、診斷與守恆五份 CSV，逐位元組一致。重載所有 SiLU 權重，逐一核對最低驗證損失、電性和測試 RMSE。每個 SiLU 網路在 VSB = 0.5 V 平面抽 32 點，四端各用 20 µV 步距做五點中心差分，與自動微分的最大絕對差低於 9.73 × 10⁻¹⁴ S 及 1.80 × 10⁻²⁴ F。平面上零汲壓電流與端電荷總和均為零。電流偏導和、電容矩陣行列和的最大絕對值分別低於 8.68 × 10⁻¹⁹ S 和 6.32 × 10⁻³⁰ F。

若下一輪希望兼顧整體精度和局部方向，可用密集隨機 Tanh 為對照，固定 4,096 個點與更新預算，將部分點配置成小電導區的相鄰汲壓對。只從訓練資料選區域，最後另取一批獨立偏壓做驗收。

## 如何配對

實驗延續[第二十二輪的偏壓覆蓋設計](mos-ann-coverage.md#只改偏壓取樣)。重載當時的 12 份 Tanh 最佳權重，另訓練 12 份 SiLU 權重。程式版本 985a68b。使用相同的八份 V1.1 偏壓與標籤、同一種子的 Xavier 初值、批次順序和損失尺度。每次選擇驗證損失最低的一份權重。

| 項目 | 兩組共同設定 |
|---|---|
| 元件 | 單一標稱本徵 NMOS，W = 10 µm、L = 0.55 µm，300.15 K |
| 電壓 | VGS、VDS、VSB 各為 0 至 3.3 V，VS = 0，VB = −VSB。合成實驗範圍，實測須依製程額定值限制 |
| 取樣 | 稀疏隨機 48 點、密集隨機 4,096 點、16³ 格中心、4,096 個打亂的 Sobol 點 |
| 架構 | 128 × 9，第一層投影後接 4 個雙層殘差區塊。134,020 個可訓練參數。無 Encoder，四維潛在向量固定為零 |
| 訓練 | PyTorch 2.8 CPU，雙精度。種子 21、22、23。每次 6,144 步 Adam，每批 32 點，每 64 步用共同 256 點選模 |
| 監督 | 線性及 asinh 電流、四端電荷、四端電流偏導、0.25 倍電荷偏導損失、25 倍負輸出電導懲罰 |

九個隱藏層使用同一種激活函數。每個雙層殘差區塊計算

$$
x_{k+2}=x_k+\phi\bigl(W_{k+2}\,\phi(W_{k+1}x_k+b_{k+1})+b_{k+2}\bigr),
\qquad
\phi(u)\in\{\tanh(u),\ u\,\sigma(u)\}.
$$

相加後直接進入下一區塊。最後的線性層、電荷分配以及電流公式維持原狀。令 $G_0=10^{-3}\,\mathrm S$，則

$$
I_D=V_{DS}G_0\operatorname{softplus}(h),\qquad
g_{ds}=G_0\operatorname{softplus}(h)
+V_{DS}G_0\sigma(h)\frac{\partial h}{\partial V_D}.
$$

第一項為正，第二項仍可能是負值。兩種網路都從同一電流函數對電壓自動微分得到電導。單調性懲罰為 $25\,\mathrm{mean}\,[\max(0,-g_{ds}/s_{ds})^2]$，其中 $s_{ds}$ 由共同的 48 個偏壓估計。只有該批資料上的負斜率會被懲罰，換用光滑的 SiLU 仍無法保證全域單調。

偏壓資料與測試集各只有一套。三個種子改變權重初值和批次順序，無法估計重新抽樣偏壓造成的差異。此輪沿用前輪測試集做配對比較，沒有保留另一批全新的最終驗收資料。測試沒有涵蓋 PMOS、製程變異、實際量測雜訊、GPU 或電路收斂。

## 重跑

在倉庫根目錄執行。使用 Python 3.12、PyTorch、NumPy、SciPy、Matplotlib、threadpoolctl 與 Noto Sans CJK。以下會重跑兩種激活函數，已完成且符合設定的模型會沿用。也能將第二十二輪的 coverage01/pilot 資料夾複製到新的根目錄，保留原來的 Tanh 權重。

```bash
python -B -W error -m unittest tests.test_mos_ann_coverage_silu tests.test_mos_ann_coverage tests.test_mos_single_device -v
python -B -m examples.mos_cvae.ann_coverage --root /tmp/mos-silu23 --workers 4 --activation tanh
python -B -m examples.mos_cvae.ann_coverage --root /tmp/mos-silu23 --workers 4 --activation silu
python -B -m examples.mos_cvae.ann_coverage_report --root /tmp/mos-silu23 --compare
python -B -m examples.mos_cvae.ann_coverage_compare /tmp/mos-silu23/coverage01/pilot/comparison
```

小規模流程檢查可在兩項訓練與評估命令加上 `--profile smoke --seeds 21`，繪圖路徑的 pilot 改成 smoke。若在 GPU 訓練，將兩個 `--workers 4` 改成 `--device cuda --workers 1`。Tanh 與 SiLU 的逐點資料分別在 report 與 silu-report，配對結果在 comparison。權重用 single_device.restore 載入。

[完整配對資料](figures/ann-coverage-silu/paired.csv) · [分區摘要](figures/ann-coverage-silu/summary.csv) · [SiLU 逐次電性](figures/ann-coverage-silu/metrics.csv) · [小電導和基板電荷](figures/ann-coverage-silu/detail.csv) · [局部偏壓](figures/ann-coverage-silu/local.csv) · [訓練歷程](figures/ann-coverage-silu/history.csv) · [偏導與守恆](figures/ann-coverage-silu/checks.csv)
