# 第 35 輪　省去曲線重建 Decoder，聯合訓練 Encoder 和電流 ANN

[七頁圖集](figures/process-joint/Direct35.pdf) · [Colab](../examples/mos_cvae/MOS_Process_Joint.ipynb) · [彙整](figures/process-joint/summary.csv) · [逐種子評分](figures/process-joint/scores.csv) · [訓練紀錄](figures/process-joint/history.csv)

**P7 在四條掃描的電流與輸出電導改善最多，跨導與高閘壓轉折仍有代價。** P2 的整體誤差增加。P4 的電導小幅改善。三個種子都使用同一份元件切分，只能觀察訓練差異。

![各組的電流、電導與元件間差異](figures/process-joint/overview.png)

## 這次省去了什麼

對照沿用[第 33 輪](mos-process.md)的九組權重。先以 VAE 的獨立 Decoder 重建 162 個電流，訓練 2,000 步，再凍結 Encoder，將訓練集的 μ 逐維做 min–max 縮放，訓練電流 ANN。推論時也只需 Encoder 與 ANN。

新組直接從電性誤差更新 Encoder 與 ANN。省去整段曲線重建訓練，保留隨機編碼。沿用[第 26 輪的聯合方法](../examples/mos_cvae/curve_joint.py)，調整為第 33 輪的 30 × 5 ANN 和八條訓練曲線。這組比較也包含是否凍結編碼器、抽樣、縮放和 KL 權重的差異。無法把改善單獨歸因於移除 Decoder，也不代表單一偏壓推論需要更少參數。

1. 每顆的觀測為兩條轉移曲線，汲壓 0.05、3.3 V，閘壓各有 81 點。對電流取以 10 為底的對數，再以訓練集逐點標準化。
2. Encoder 使用 162 → 256 → 128 → 64 → 6，隱藏層為 Tanh，最後輸出三維 μ 及三維 log σ²。訓練時用 $z=\mu+\sigma\odot\varepsilon$，每個 batch 內同一顆元件的所有查詢共用一次抽樣。驗證與測試固定 $z=\mu$。
3. ANN 收到 $[0.1V_{GS},0.1V_{DS},0,0,0.5+z/6]$，兩個零是固定設計的尺寸欄位。五層各 30 個 Tanh 神經元，線性輸出 $h$。電流為 $I_D=V_{DS}10^h$，偏壓以 V、電導以 S 計。對相同電流做自動微分取得 $g_m$ 與 $g_{ds}$，固定編碼。Encoder 與 ANN 各有 83,270 與 3,991 個參數。
4. 每步隨機抽 256 組元件與偏壓。兩組 ANN 起始權重、抽樣序列、20,000 步更新、驗證間隔 200 步相同。Adam 搭配 cosine decay，聯合訓練 Encoder 的初始學習率為 0.001，ANN 為 0.005，終值 0.00002。依驗證集電性損失最低點選權重。

令 $t=\log_{10}(I_D^{ref}/V_{DS})$，$s$ 是訓練集 $g_{ds}^{ref}$ 的 RMS，$W_1$ 由同一批內排序後的平均絕對差求得。聯合訓練的損失為

$$
L=\mathrm{MSE}(h,t)+0.005W_1(h,t)
+25\,\mathbb E\left[\left(\frac{g_{ds}-g_{ds}^{ref}}{s}\right)^2\right]
+\beta D_{KL}(q(z|I_{obs})\parallel N(0,I)).
$$

前 4,000 步將 β 線性升至 0.0001。兩種方法的 ANN 電性損失相同，均未加入 Mono 或 $g_m$ 損失。驗證不含 KL。訓練總損失含不同項目，請比較下排驗證曲線。

![訓練與驗證](figures/process-joint/loss.png)

## 相同測試元件的電性

標稱 NMOS 10 × 0.55 µm、300.15 K、基板零偏壓。使用[同一份受限常態抽樣](figures/process/cards.csv)，每項相對偏差小於 5%。P2 改變參考電壓殘差與低場遷移率，P4 再加入寬度與長度，P7 再加入氧化層厚度、相對基板摻雜與飽和速度。網路看不到真實製程參數。每組 160 顆訓練、32 顆驗證、64 顆測試。

訓練汲壓為 0.05、0.1、0.25、0.5、1、1.5、2.5、3.3 V，每條閘壓 0 至 3.3 V 共 81 點。固定測試掃描為汲壓 0.7、1.8 V 掃閘壓，閘壓 1.5、2.8 V 掃汲壓，各 67 點。另對每顆元件在兩個電壓軸的 0 至 3.3 V 內取 512 個隨機偏壓。測試元件會提供兩條觀測曲線，評估目標為已觀測元件的其他偏壓。

各格由兩階段到聯合。每個種子先評分，再取 21、22、23 中位數。電流與跨導為 RMSE 除以該組參考絕對峰值。電導為 RMSE，單位 µS。

| 組別 | 電流 (%) | 跨導 (%) | 四條掃描電導 | 隨機偏壓電導 | 1.8 V 轉折區電導 |
|---|---:|---:|---:|---:|---:|
| P2 | 0.143 → 0.179 | 0.990 → 1.095 | 8.46 → 10.69 | 7.41 → 7.72 | 16.40 → 12.85 |
| P4 | 0.220 → 0.226 | 1.089 → 1.206 | 13.35 → 12.74 | 9.18 → 8.33 | 15.81 → 10.73 |
| P7 | 0.321 → 0.209 | 0.973 → 1.160 | 17.34 → 13.53 | 10.59 → 9.37 | 13.74 → 17.25 |

P7 四條掃描電導的三個種子分別為 14.62 → 13.53、17.61 → 14.99、17.34 → 10.20 µS。固定汲壓 0.7 V 時中位數從 29.06 降至 21.29 µS，固定 1.8 V 則從 7.14 增至 8.89 µS。

![電流與跨導](figures/process-joint/transfer.png)

![低汲壓及高閘壓](figures/process-joint/low.png)

## 轉折方向和平均曲線的偏差

![高閘壓轉折](figures/process-joint/turn.png)

[轉折表](figures/process-joint/turns.csv)在 $V_{DS}=1.8$ V，以 $g_{ds}(2.9)-g_{ds}(3.2)$ 量化閘壓上升時的降幅。正值表示下降。下表對各種子先算元件平均曲線的降幅。圖中取逐點中位數，兩處中位數的差可能與降幅中位數不同。

| 組別 | V1.1 降幅 (µS) | 兩階段中位數 | 聯合中位數 | 聯合種子 21、22、23 |
|---|---:|---:|---:|---|
| P2 | 39.18 | −3.42 | 4.33 | 2.08、4.33、16.64 |
| P4 | 39.20 | −2.46 | 9.33 | −3.95、13.69、9.33 |
| P7 | 38.95 | 3.26 | −6.02 | −7.77、9.89、−6.02 |

在每個相同偏壓 $v$，令 $e_i(v)$ 為第 $i$ 顆預測減參考電導。均方誤差可拆成元件平均誤差的平方以及各元件相對於平均的偏差。

$$
\mathbb E_{v,i}e_i(v)^2=\mathbb E_v\bar e(v)^2
+\mathbb E_{v,i}(e_i(v)-\bar e(v))^2.
$$

[誤差分解](figures/process-joint/error_parts.csv)顯示，P7 聯合模型在 2.5 至 3.3 V 的 17 個閘壓上，平均曲線一項占各種子 MSE 的 94.9%、88.7%、96.1%。下一步值得在轉折附近補入相鄰汲壓的訓練線，另保留從未用於挑選方案的驗證區域。未對每顆電壓都不同的隨機測試做此分解。

![轉折誤差分解](figures/process-joint/errors.png)

## 編碼能否分辨元件

固定每個工作點，預測和參考各扣除自身跨元件平均，再合併四條掃描計算[變異 R²](figures/process-joint/spread.csv)。P2 的電導從 0.948 到 0.974，P4 從 0.905 到 0.921，P7 從 0.835 到 0.960。這可以和平均曲線的誤差同時存在。

[逐維診斷](figures/process-joint/posterior.csv)按每次訓練的訓練集 KL 由小到大排序，避免假設同一索引在不同模型具有相同意義。依序將一維 μ 固定為訓練集該維均值，其餘兩維保留每顆的值，測量電導預測相對未固定前的 RMS 改變量。P7 最低 KL 維的測試平均 σ 中位數從 0.981 降到 0.258。聯合訓練後，固定此維造成 8.02、0.56、10.75 µS 的改變。種子間仍有明顯差異。此檢查描述固定網路對一維的敏感性，不能判定此維代表哪個物理參數，或移除後重訓的效果。

![逐維診斷](figures/process-joint/latent.png)

## 驗證與限制

[權重與導數檢查](figures/process-joint/checks.csv)重算每份權重的驗證分數與訓練集電導尺度，對每份模型的第一個訓練編碼抽查 39 個偏壓，固定編碼比較 AD 與四階中心差分，最大絕對差 2.61 × 10⁻¹³ S 以內。測試掃描的零汲壓電流均為零。原九組對照的 64 顆測試曲線逐值重現第 33 輪。

負值統計分兩種。negative 與 negative_pct 使用低於 −10⁻¹¹ S，below_minus_1uS 使用低於 −1 µS。四條固定掃描中兩組方法都沒有低於 −1 µS 的預測。隨機偏壓下 P7 低於 −1 µS 的點從 533 降至 492，低於 −10⁻¹¹ S 的點從 3,462 升至 4,117，每組分母 98,304。三個種子重複使用同一批測試點。未證明單調性、電路收斂、跨設計尺寸或真實製程泛化。

## 重跑

程式版本 f4e465b。CPU 雙精度使用 Python 3.12、PyTorch 2.8、NumPy、SciPy、threadpoolctl、Matplotlib 和 Noto Sans CJK JP。已有第 33 輪完整資料及權重時可直接用同一根目錄從第二步開始。若只訓練聯合模型，第二步會自動建資料。第三步產生包含兩組方法的圖集及可切換個別測試元件的 Direct35.html。

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python -B -m examples.mos_cvae.process_study --root /tmp/mos35 --workers 4
python -B -m examples.mos_cvae.process_joint --root /tmp/mos35 --workers 4
python -B -m examples.mos_cvae.process_joint_report --root /tmp/mos35 --out /tmp/mos35/results
~~~
