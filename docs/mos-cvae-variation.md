# 同一筆電流，五種 MOSFET CVAE 訓練方法

2026-12-30 · `compact-ml` · [實驗程式](../examples/mos_cvae/variation.py) · [五頁圖集](figures/cvae-variation/report.pdf) · [Colab 筆記本](../examples/mos_cvae/MOS_CVAE_Variation.ipynb)

**保留原版，並列測試同批共用偏壓配 16 筆監督。** 在相同的 64 顆新測試元件上，這兩組的獨立掃描電流誤差中位數為 2.46% 和 2.30%。改成只在原工作點重建一筆，誤差超過 11%。本輪追加的電流變異損失也未改善固定後驗的掃描變異分數。

## 分清兩個改動

每一組的 Encoder 都只看自己這顆元件的一筆 $I_D$、量測偏壓、溫度和標稱幾何。**16 顆**是 batch 大小，**16 筆**是每顆元件供 Decoder 學習的標籤數。共用偏壓時一樣有 16 筆不同的實測或合成電流，分別送給 16 顆元件的 Encoder。兩極性分開訓練，每批仍混合四種尺寸。沿用[第六輪 E 前處理](mos-cvae-batch-bias.md#如何隔離抽樣的效果)，用訓練族群在同尺寸同偏壓的統計量標準化 asinh 電流。未知參數沒有送進 CVAE。

| 圖例 | 程式名稱 | Encoder 的觀測偏壓 | Decoder 每顆每輪 | 額外損失 |
|---|---|---|---|---|
| Original | `E` | 每顆隨機 | 16 筆其他偏壓與溫度 | 無 |
| Same | `E_same` | 每顆隨機 | 同點重建 1 筆 | 無 |
| Shared | `E_batch` | 同批共用 | 與 Original 相同的 16 筆 | 無 |
| Both | `E_same_batch` | 同批共用 | 同點重建 1 筆 | 無 |
| Both + L | `E_same_batch_var` | 同批共用 | 與 Both 相同的 1 筆 | 組內電流偏差 |

- Original 和 Shared 只改 Encoder 觀測偏壓的抽法。16 筆 Decoder 標籤和每顆元件的抽樣雜訊不變。
- Same 和 Both 同時改變 Encoder 與 Decoder 的偏壓，因為訓練目標必須跟著觀測點走。
- Both 和 Both + L 的唯一差別是下面的訓練損失。未採用「同點 1 筆加其他 15 筆」混合訓練。
- 1 筆和 16 筆之間同時改變標籤數及偏壓、溫度覆蓋，無法把差距全歸因於同點或異點。

## 電流和製程差異

| 方法 | 觀測點電流誤差 ↓ | 掃描電流誤差 ↓ | 觀測點差異分數 ↑ | 掃描差異分數 ↑ | 隨機 z 讀回電流 ↑ |
|---|---:|---:|---:|---:|---:|
| Original | 0.99% | 2.46% | 0.540 | 0.507 | 0.676 |
| Same | 3.05% | 11.87% | 0.318 | 0.306 | 0.381 |
| Shared | 1.00% | 2.30% | 0.497 | 0.525 | 0.630 |
| Both | 5.51% | 14.95% | 0.485 | 0.405 | 0.104 |
| Both + L | 5.87% | 13.63% | 0.045 | 0.040 | 0.148 |

電流誤差為峰值正規化 RMSE。觀測點重建測試涵蓋 16 個可觀測偏壓。獨立掃描在 $|V_{GS}|=1.5$ V、$|V_{DS}|=1.8$ V、$V_{BS}=0$、300.15 K 各取一次後驗平均，固定該向量再掃兩條各 25 點的曲線。差異分數在相同尺寸和查詢偏壓內，將真值與預測分別扣掉平均值，計算 $1-\sum(d-\hat d)^2/\sum d^2$。1 為完全吻合，0 相當於所有同設計元件都預測成一樣。

最後一欄另採用[凍結 Encoder 後的線性回歸](mos-cvae-batch-bias.md#如何看出-z-保留了什麼)。只使用固定觀測偏壓，計入抽樣的期望平方誤差，目標為 asinh 電流。直接從隨機向量讀回一筆電流和讓 Decoder 重建整條曲線的能力可以不同。

![電流誤差與變異分數](figures/cvae-variation/comparison.png)

| 種子 | Original 電流誤差 | Shared 電流誤差 | Original 差異分數 | Shared 差異分數 | Both 差異分數 | Both + L 差異分數 |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 2.73% | 2.78% | 0.507 | 0.531 | 0.423 | 0.374 |
| 18 | 2.02% | 2.30% | 0.586 | 0.525 | 0.357 | −0.075 |
| 19 | 2.46% | 2.25% | 0.391 | 0.468 | 0.405 | 0.040 |

上表只列獨立掃描。Shared 的電流誤差中位數較小，但只有種子 19 優於 Original。上一輪在另一批卡上，兩者的掃描差異分數為 0.417 和 0.520，這次排序交換。兩批測試使用同一批已訓練的對照權重，適合檢查結果是否依賴測試卡，無法當成六次獨立訓練。

## 額外的變異損失

同一批裡僅對相同設計、電壓和溫度的元件分組。以該極性訓練集的電流 RMS 為 $s_I$，定義 $e_i=(\hat I_{D,i}-I_{D,i})/s_I$。每組 $g$ 的樣本數為 $n_g$，整批為 $N$。本次先固定係數為 1。

$$
\bar e_g=\frac{1}{n_g}\sum_{i\in g}e_i,\qquad
L_{\mathrm{var}}=\frac{1}{N}\sum_g\sum_{i\in g}(e_i-\bar e_g)^2,
\qquad L=L_{\mathrm{base}}+L_{\mathrm{var}}.
$$

單顆組對這一項的貢獻為零。原本的線性電流平方誤差剛好可分解為

$$
L_{\mathrm{linear}}=L_{\mathrm{var}}+\frac{1}{N}\sum_g n_g\bar e_g^2.
$$

因此本次等於將線性電流誤差中「組內偏差」的權重加倍，其他損失照舊。它沒有額外提供製程資訊。與 Both 相比，三個種子的掃描差異分數均下降。這個結果限於目前選的尺度、權重和同點訓練方式。

## 電性與反相器

| 方法 | 跨導誤差 | 輸出電導誤差 | 閘極電荷誤差 | 負電導點數 | 先驗電流標準差比 |
|---|---:|---:|---:|---:|---:|
| Original | 5.81% | 4.99% | 1.04% | 5,512 | 3.32 |
| Same | 14.33% | 12.05% | 4.08% | 19,051 | 2.49 |
| Shared | 5.84% | 4.92% | 1.10% | 5,051 | 3.24 |
| Both | 18.83% | 9.95% | 11.18% | 16,454 | 3.00 |
| Both + L | 21.16% | 11.18% | 13.59% | 18,892 | 3.30 |

每組檢查 98,688 點。負電導指 $g_{ds}<-10$ pS 且經五點差分確認。先驗電流標準差比希望接近 1。所有組別仍有負輸出電導和先驗散布過大的問題。

[八對元件的逐點 DC 紀錄](figures/cvae-variation/pair_trials.csv)涵蓋同一組尺寸下八對不同合成卡。每對在 3.3 V 反相器上掃 33 點，三個種子共 792 次。下表為失敗數。圖集、`summary.csv` 和 Colab 預設只含第一對，另列在最右欄。各組的第一對已計入八對總數。

| 方法 | 種子 17 | 種子 18 | 種子 19 | 八對合計 / 792 | 第一對 / 99 |
|---|---:|---:|---:|---:|---:|
| V1.1 | 0 | 0 | 0 | 0 | 0 |
| Original | 0 | 0 | 67 | 67 | 8 |
| Same | 0 | 0 | 0 | 0 | 0 |
| Shared | 4 | 0 | 8 | 12 | 2 |
| Both | 0 | 0 | 0 | 0 | 0 |
| Both + L | 110 | 88 | 0 | 198 | 25 |

每次失敗都在 60 步內未達 KCL 收斂，最後六步顯示兩點往返。Original 的 67 次全在同一訓練種子，Shared 的 12 次分布於兩個種子。不同偏壓和重複使用的元件彼此有關，792 次不能視為獨立試驗。Same 和 Both 雖然全部收斂，但電流與導數誤差偏高。

**取捨。** 目前優先保留 Shared 和 Original 作研究對照。若以電路應用為目標，下次優先分辨切換區的局部斜率誤差和啟始點敏感性。Both + L 的變異分數與收斂都變差，暫不採用這個權重。這批結果沒有選定部署模型。

## 重跑

[Colab](https://colab.research.google.com/github/sorrowful123/Electronic-device-X-circuit-Simulator/blob/compact-ml/examples/mos_cvae/MOS_CVAE_Variation.ipynb) 預設 `pilot` 和種子 17，可開啟 `THREE_SEEDS`。從專案根目錄也能執行下列命令。

```sh
python -B -W error -m unittest discover -s tests -t . -p 'test_mos*.py' -v
python -B -m examples.mos_cvae.variation --root /tmp/mos-variation --profile pilot --seeds 17 18 19 --device cpu
```

- 此次 CPU `pilot` 以 20261230 產生訓練 192 顆、驗證 64 顆。另以 20270201 產生測試 64 顆、獨立先驗參考 512 顆。24 個既有網路保留原權重與訓練歷程，新增 6 個 Both + L 網路。從空目錄執行會重訓全部 30 個網路。兩極性各有四種幾何，四維後驗，128 × 9 殘差 Decoder。三階段 60、10、30 輪。每段使用相同驗證準則選權重，包含 48 筆網格外查詢，可能有利於多點監督。
- 個別指標先依[前輪定義](mos-cvae-same-bias.md#如何評分)在設計與適用的掃描內彙整，再取三個種子中位數。負電導及 DC 失敗數加總。三個種子共用相同測試卡，且逐輪亂數序列有重疊。沒有量測雜訊、老化或真實製程驗證。
- 要重現八對 DC，完成上面三個種子的實驗後，可執行結果壓縮包內的 `multidc.py`，例如 `PYTHONPATH=. python /tmp/multidc.py /tmp/mos-variation`。它沿用第一對紀錄，以 `circuit.inverter_check` 依序測試其餘七對，寫入各種子目錄和 `pilot/report/pair_trials.csv`。需有三個種子的完整資料與階段檢查點。
- [數據摘要](figures/cvae-variation/summary.csv) · [逐種子](figures/cvae-variation/seeds.csv) · [逐輪損失](figures/cvae-variation/loss.csv) · [損失圖](figures/cvae-variation/loss.png) · [線性回歸與電路檢查](figures/cvae-variation/diagnostics.png) · [NMOS](figures/cvae-variation/nmos.png) · [PMOS](figures/cvae-variation/pmos.png)
