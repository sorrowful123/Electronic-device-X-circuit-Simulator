# 開發進度

更新日期 2026-12-29。M0 至 M3 的一維 CPU 基準與 [M4 固定網格二維靜電](#m4-固定網格二維靜電工作台)首版已完成。現可執行[二維矽 PN 穩態掃描](#二維矽漂移擴散)、[二維 nMOS 低汲壓對照](#二維-nmos)和[四端直流微分電導](#四端直流微分電導)。短期任務看[交接](DEVELOPMENT_HANDOFF.md)，設計狀態看[決策](decisions/README.md)。

**元件求解方法查表**　[28 個求解步驟](DEVICE_SOLVER_GUIDE.md)與 [18 則注意事項](decisions/scientific/SDR-0012-device-checks.md)按編號對照。基準 `device-solver@fc823b8` 僅整理文件。重跑 `python3 -B -W error -m unittest discover -q`（219 項）及 `python3 -B -W error -m tests.pn_convergence`（1 項整合驗收，78 個目標點）均通過，無失敗或跳過。沿線總電流密度峰對峰差最大 1.4069×10⁻¹¹ A/m²，詳見 [M3 數值表](#m3-一維矽-pn-接面)。M5 實機狀態未變。

**研究平台定位 · 2026-12-26**　已確認[研究者指定方法與保留失敗紀錄的原則](decisions/technical/TDR-0001-architecture.md#數值方法研究平台)。既有 [Krylov 比較](#跨案例-krylov-比較)可分辨成功、不適用與未收斂。本次僅更新文件，重跑 `python3 -B -W error -m unittest tests.test_krylov_compare -v`，3 項通過，涵蓋失敗保留成本且不回退至直接法。通用實驗設定介面與自動選法仍待研究。

## 二維 Poisson 對角線與插值

**2026-12-29 · device-solver**　[研究紀錄](decisions/scientific/SDR-0001-discretization.md#對角線與插值的交叉驗證)。CPU 使用同一個平滑製造解、控制面積上的三點積分、C 接縫與電位極差 10% 門檻，三次加密均獨立選格。線性求解為 Jacobi 預條件 CG，相對容差 10⁻¹⁰。表中步數不含初始網格的首次求解。兩種根格尺寸的初始求解各為 81、162 步。

| 對角線 | 普通方格中心初值 | 32 × 16 根格，三輪步數 | 64 × 32 根格，三輪步數 |
|---|---|---|---|
| 同向 | P1 | 133、224、407 | 241、406、763 |
| 交錯 | P1 | 83、140、253 | 154、255、482 |
| 同向 | 四角平均 | 82、139、253 | 154、255、482 |
| 交錯 | 四角平均 | 82、139、253 | 154、255、482 |

八組末輪結果分別為 11,243 點、RMS 約 0.108787 mV 及 44,161 點、RMS 約 0.033171 mV。大網格上從同向 P1 換成交錯 P1，或保留同向而改用四角平均，均可將末輪 CG 從 763 步降至 482 步。此結論受插值和求解器影響，不能直接套用到下節的 nMOS。

在倉庫根目錄執行下列程式可重跑四種組合，使用 [LocalBox](../device/local_stitch.py) 與[原實驗](../examples/poisson_local.py)相同的選格及殘差、電荷守恆檢查。

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -W error - <<'PY'
from device.local_stitch import LocalBox
from device.stitching import QuadTree
from examples.poisson_local import _density, _mark, _solve

for base in (16, 32):
    tree = QuadTree([['bulk'] * (2*base)] * base, 1/base)
    for direction in ('uniform', 'checkerboard'):
        for transfer in ('p1', 'bilinear'):
            box = LocalBox(tree, 'boundary', density=_density, diagonal=direction)
            phi, _ = _solve(box, box.stiffness(), None)
            counts = []
            for _ in range(3):
                change = box.refine(_mark(box, phi, .1, None))
                initial = change.prolong(phi, transfer)
                phi, row = _solve(box, box.stiffness(), initial)
                counts.append(row['iterations'])
            print(len(phi), direction, transfer, counts, row['rms_V']*1000)
PY
```

**收尾驗證**　2026-12-29 補齊報表欄位後，在上述單執行緒設定下執行 `python3 -B -W error -m unittest discover -q`，407 項通過，無失敗或跳過。重跑上方八組對照並逐格執行倉庫內的 [M5-Stitching 筆記本](../examples/M5-Stitching.ipynb)。筆記本八組 CPU 結果的頂點數與先前基準一致，RMS 差小於 10⁻¹² V。此主機的 GPU 狀態為 `unavailable`，尚無 CUDA 實測結果。離線報告與資料包 `M5-Scaling.html`、`nMOS-AMR-data.zip`、`nMOS-diagonals-data.zip` 留在工作區外層，未納入版本庫。

## 二維 nMOS 對角線比較

**2026-12-29 · device-solver**　[原實驗](#二維-nmos-動態細分)的初始網格採同向 AC。現在可選 `diagonal="checkerboard"`。每一層依方格座標奇偶決定 AC 或 BD，兩組都讓接縫模板處理帶懸掛中點的格子。初始 2,616 個普通方格有 1,308 格改向，另有 293 格維持接縫。見[原因及控制實驗](decisions/scientific/SDR-0015-nmos.md#普通方格的對角線方向)。

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_stitching tests.test_local_stitch tests.test_nmos_adaptive tests.test_m5_notebook -q
python3 -B -W error -m unittest discover -q
python3 -B -W error -m examples.nmos_diagonals --repeats 3 --out /tmp/nMOS-diagonals.json
python3 -B -W error -m examples.nmos_adaptive --diagonal checkerboard --repeats 1 --profiles /tmp/checker-profiles.json --out /tmp/checker.json
python3 -B -W error -m examples.nmos_adaptive_report /tmp/checker.json /tmp/checker-profiles.json --out /tmp/checker.html
```

三個閘壓、兩種策略、三次重複共 18 對獨立求解。初始加汲壓及三次改網共 72 對狀態，最大 Iᴅ 相對差 3.186e-14，最大電位差 3.886e-15 V。所有選格、接縫、傳輸邊、控制面積、Poisson 矩陣、同狀態的 Jacobian 和 Newton 步數均一致。 下表的頂點數、改向格數與 Iᴅ 取第三輪。兩種切法的電流列至七位有效數字相同。相對差為 |Iᴅ,交錯 / Iᴅ,同向 − 1|，沒有乘 100。秒數是各三次全程中位數。

| Vɢ (V) | 加密區 | 頂點 | 改向格 | Iᴅ (A/m) | 相對差 | 同向 (s) | 交錯 (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 0.5 | 首排 | 8,537 | 2,563 | 9.280389e-06 | 1.28e-14 | 12.11 | 9.63 |
| 0.5 | 20 nm | 15,046 | 5,724 | 8.89905e-06 | 8.22e-15 | 32.29 | 30.23 |
| 0.9 | 首排 | 10,673 | 2,721 | 2.631209 | 1.23e-14 | 13.01 | 13.48 |
| 0.9 | 20 nm | 17,698 | 6,224 | 2.538157 | 3.19e-14 | 17.86 | 27.86 |
| 1.2 | 首排 | 11,483 | 2,817 | 19.87698 | 0 | 18.31 | 14.23 |
| 1.2 | 20 nm | 25,197 | 9,655 | 19.68821 | 3.66e-15 | 34.99 | 27.72 |

**時序**　交錯的全程耗時在 18 對中有 9 對較短，配對耗時比（交錯／同向）中位數 0.990，範圍 0.762 至 1.657。 交替執行順序，單執行緒綁定同一邏輯核，其他核心同時執行驗證。包括建網、平衡態、偏壓求解、選格、轉移和重解，額外的配對核對、Jacobian 重算與輸出不計入。沒有穩定加速的證據。保留先前的同向預設。

**驗證**　首輪完整回歸 406 項通過。補上對角線模式的圖表輸出後，另跑專項 38 項通過。離線圖表和原始比較數據存於工作區外層 `nMOS-diagonals.html` 和 `nMOS-diagonals-data.zip`。附加的 1 次棋盤式網格掃描用於逐輪圖表，未計入配對計時。

## 二維 nMOS 動態細分

**2026-12-29 · device-solver**　[動態網格](../device/nmos_adaptive.py) 已接入既有 NMOS 全耦合 DC 求解器。以 0.5 µm 閘長、5 nm 氧化層、300 K、Vᴅ = 50 mV、Vₛ = Vʙ = 0 V 比較固定網格 L1 至 L3 與兩種動態策略。使用原有常遷移率、SRH、SG、解析 Jacobian 與稀疏直接法。[離散、限制和反例](decisions/scientific/SDR-0015-nmos.md#以解驅動的局部細分)及[狀態轉移](decisions/technical/TDR-0003-mesh.md#接縫網格與二維-nmos)分別記錄。

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_nmos_adaptive -v
python3 -B -W error -m unittest discover -q
python3 -B -W error -m examples.nmos_adaptive --repeats 3 --out /tmp/nMOS-AMR.json --profiles /tmp/profiles.json
python3 -B -W error -m examples.nmos_adaptive_report /tmp/nMOS-AMR.json /tmp/profiles.json --out /tmp/nMOS-AMR.html
```

**讀表方式**　每次都從建立元件開始，由平衡態直接加汲壓，動態法再依當前解最多細分三輪。首排與 20 nm 分別指嚴格門檻涵蓋的矽區，其餘區域仍會加密。頂點含氧化層。純求解欄合計平衡態及所有 Newton 重解。全程另含建網、選格、平衡、重接、轉移和全域重新組裝。排除額外截面查核、報表與輸出。每欄分別取三次中位數，括號為全程範圍。CPU 以單執行緒綁定同一邏輯核，先以 L1 暖機，第二次反序。共用主機的其他核同時有驗證工作，時間波動明顯。L3 是比較基準，ΔIᴅ 是相對差，Δψₛ 是通道中央表面電位差。

| Vɢ (V) | 方法 | 頂點 | 純求解 (s) | 全程 (s) | Iᴅ (A/m) | ΔIᴅ | Δψₛ (mV) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 0.5 | L1 | 1,887 | 1.51 | 1.72 (1.23–4.80) | 9.086941e-06 | +2.598% | +0.0142 |
| 0.5 | L2 | 7,373 | 7.50 | 9.23 (7.70–18.87) | 8.892655e-06 | +0.404% | +0.0020 |
| 0.5 | L3 | 16,459 | 21.33 | 24.99 (19.56–45.89) | 8.85688e-06 | +0.000% | +0.0000 |
| 0.5 | 首排 | 8,537 | 11.91 | 16.11 (10.41–29.78) | 9.280389e-06 | +4.782% | -0.0440 |
| 0.5 | 20 nm | 15,046 | 18.99 | 30.29 (15.35–37.19) | 8.89905e-06 | +0.476% | -0.0436 |
| 0.9 | L1 | 1,887 | 2.13 | 2.68 (2.65–3.55) | 2.580582 | +1.886% | -0.4809 |
| 0.9 | L2 | 7,373 | 11.55 | 14.59 (9.50–23.00) | 2.540591 | +0.307% | -0.0771 |
| 0.9 | L3 | 16,459 | 28.36 | 32.98 (25.99–41.69) | 2.532806 | +0.000% | +0.0000 |
| 0.9 | 首排 | 10,673 | 10.69 | 15.41 (15.04–19.46) | 2.631209 | +3.885% | -0.7808 |
| 0.9 | 20 nm | 17,698 | 13.67 | 21.02 (20.90–26.98) | 2.538157 | +0.211% | -0.0291 |
| 1.2 | L1 | 1,887 | 1.24 | 1.59 (1.36–2.58) | 19.90951 | +1.235% | -2.6428 |
| 1.2 | L2 | 7,373 | 10.68 | 12.09 (11.10–17.40) | 19.71668 | +0.255% | -0.4711 |
| 1.2 | L3 | 16,459 | 27.45 | 32.32 (29.12–44.37) | 19.66662 | +0.000% | +0.0000 |
| 1.2 | 首排 | 11,483 | 9.83 | 14.00 (12.37–26.46) | 19.87698 | +1.070% | -1.6107 |
| 1.2 | 20 nm | 25,197 | 20.35 | 30.95 (30.18–56.69) | 19.68821 | +0.110% | -0.1330 |

**收斂與效率**　0.9 V 採 20 nm 策略時，初始至第三輪電流相對 L3 的差距依序為 +6.19%、+1.94%、+0.44%、+0.21%。同電壓的首排策略在第 2 至第 3 輪由 2.6293 升至 2.6312 A/m，細分不保證端電流單調逼近 L3。20 nm 策略在 0.5、1.2 V 完成三輪後仍有 1,938、3,900 格超過門檻。未以此表宣告網格獨立。固定 L2 與 L3 的電流差在三點都小於 0.41%，可繼續作為這個規則平面元件的低成本基準。GPU、合併、暫態與跨工作點重用網格未計入。

**獨立查核**　共 45 次計時，99 組偏壓解。固定 L1 與 L2 共六組偏壓對照 tests/data/nmos-v1.json，Iᴅ、ψₛ 和兩種表面載子濃度相對差均低於 10⁻¹²。全程最大尺度化殘差 4.77 × 10⁻¹⁴ 以下，最大端電流和絕對值 2.59 × 10⁻¹⁴ A/m 以下，中央截面計入右半背接觸後最大電流差 2.92 × 10⁻¹³ A/m 以下。六個最終動態網格各自從平衡態重算，相對於轉移重解，最大電流相對差 2.687e-14，全域電位最大絕對差 3.775e-15 V。可用下列方式把每個最終的自適應網格凍結，獨立從平衡態重算。此額外求解不計入正式計時。

```python
import numpy as np
from examples.nmos_adaptive import run_case

def check(point, grid, step):
    if step == 3:
        d = point.device
        cold = d.solve(d.equilibrium(point.gate), point.gate, point.drain)
        print(point.gate, len(d.stack.points), abs(point.currents[0]/cold.currents[0]-1),
              np.max(abs(point.psi-cold.psi)), point.iterations, cold.iterations)

for gate in (.9, .5, 1.2):
    for method in ('layer', 'surface'):
        run_case(gate, method, capture=check)
```

**驗證**　[專項](../tests/test_nmos_adaptive.py) 7 項、全套 403 項通過，無失敗或跳過。離線 HTML 經 Chromium 核對三個閘壓、五種方法、初始與三輪網格、四個視窗、三種表面曲線及窄螢幕。原始計時、獨立重算、剖面、CSV、報表及說明另存工作區外層 `nMOS-AMR-data.zip`。

## CPU 局部更新與重解

**2026-12-29 · device-solver**　[LocalBox](../device/local_stitch.py) 已完成 CPU 局部細分、共邊 2∶1 平衡、鄰格重接、頂點沿用、受影響控制面積、體電荷、通量與稀疏矩陣列更新。既有 `plane.solve` 可用此網格處理材料界面和電極。[連續改網實驗](../examples/poisson_local.py) 以新電位初值重解，預設每輪用完整重建獨立核對。[方法與限制](decisions/technical/TDR-0003-mesh.md#cpu-局部網格更新)及[計時範圍](decisions/scientific/SDR-0001-discretization.md#局部改網與插值對照)已記錄。舊的 `examples.poisson_stitch` 和其 Colab 筆記本仍作為完整重建基準。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_local_stitch tests.test_stitching tests.test_plane tests.test_m5_notebook -q
python3 -B -W error -m unittest discover -q
python3 -B -m examples.poisson_local --mode boundary --transfer p1 --out /tmp/local.json
python3 -B -m examples.poisson_local --mode center --transfer bilinear --out /tmp/center.json
python3 -B -m examples.poisson_local --share .05 --no-check
python3 -B -m examples.local_study --base 32 --repeats 3 --out /tmp/local-study.json
```

**多輪對照**　用 32 × 16 根格，依各接法自身電位極差 10% 門檻連續細分三輪。接法 C 最後 11,243 點，三輪 P1 的 CG 次數依序 133、224、407，普通方格中心換用四角平均後為 82、139、253。O 最後 11,448 點，相應為 134、225、412 與 83、140、254。這次 O 自己選格，與上次重播 C 的分割有別。兩接法與兩種初值共 16 次重解，對完整重建的稀疏直接解最大電位差 1.96×10⁻¹⁰ V 以下。

**單次更新對照**　64 × 32 根格，每個比例均獨立從相同均勻格開始。各接法先暖機，取三次中位數。列出建網與組裝毫秒，含 CSR 封裝，排除物理求解與查核。倍率為重建中位數除以局部中位數。

| 指定比例 | 實際分割 | 僅重接 | C 局部 | C 重建 | C 倍率 | O 局部 | O 重建 | O 倍率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 21 | 25 | 12.76 | 89.92 | 7.05 | 14.58 | 103.73 | 7.12 |
| 5% | 103 | 56 | 42.18 | 107.87 | 2.56 | 48.23 | 112.12 | 2.32 |
| 20% | 410 | 64 | 127.59 | 199.52 | 1.56 | 157.51 | 197.44 | 1.25 |
| 50% | 1,024 | 64 | 406.03 | 289.97 | 0.71 | 418.91 | 348.13 | 0.83 |
| 90% | 1,844 | 44 | 853.93 | 470.72 | 0.55 | 772.63 | 450.01 | 0.58 |

30 次改網與直接解的電位差最大 3.29×10⁻¹⁰ V，矩陣元素最大差 8.89×10⁻¹⁶ F/m 以下。5% 的 C 案例只生成 468 / 2,357 個葉格的三角形，重算 558 / 2,494 列矩陣。局部化的額外成本在大比例細分時很明顯，待比較更大網格、跨輪使用與 GPU。保留手動指定方法，未依此設定自動切換門檻。

**驗證**　局部更新、接縫、平面與筆記本專項 33 項，全套回歸 396 項通過，無失敗或跳過。涵蓋 16 種遮罩、隨機多層、空更新、受影響區外物件沿用、源項失敗不套用、介面面電荷、數值初值及關閉重建驗證。舊基準筆記本同步共用來源後逐格執行通過 CPU 路徑。離線圖表核對兩種模板、五個比例與窄螢幕。

## 二維三角形接縫研究

**2026-12-29 · device-solver · Researching**　依 `bb9b2d0` 接續。[正方形四元樹](../device/stitching.py) 支援多輪 2∶1 共邊平衡、16 種接縫、兩種模板、葉格與三角形雙向索引與電位插值。接法 C 保留邊界中點，O 在接縫格加中心點。既有 Mesh2D 驗證幾何。新增[二維 Poisson 製造解](../examples/poisson_stitch.py)與[獨立 Colab](../examples/M5-Stitching.ipynb)。[積分與計時定義](decisions/scientific/SDR-0001-discretization.md#二維動態細分與源項積分)及[拓樸與限制](decisions/technical/TDR-0003-mesh.md#正方形四元樹與接縫網格)。

**可重跑命令**　在倉庫根目錄以 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` 執行。缺少 GPU 時仍保存 CPU 報告，加上 `--gpu required` 時會以狀態碼 2 結束。更改內嵌來源後以 `python3 -B examples/sync_m5_notebook.py` 同步。

```sh
python3 -B -W error -m unittest tests.test_stitching tests.test_m5_notebook -q
python3 -B -W error -m unittest discover -q
python3 -B -m examples.stitch_report --out /tmp/M5-Stitching.html
python3 -B -m examples.poisson_stitch --base 16 --audit --out /tmp/stitch16.json
python3 -B -m examples.poisson_stitch --base 16 --load vertex --fraction .5 --audit --out /tmp/vertex.json
python3 -B -m examples.poisson_stitch --base 16 --fraction .5 --audit --out /tmp/half.json
python3 -B -m examples.poisson_stitch --base 75 --rounds 0 --out /tmp/uniform.json
python3 -B -m examples.poisson_stitch --base 32 --audit --out /tmp/m5-stitch.json
```

**幾何與靜電**　先前 r = 1 案例以 C 重建，31 點、42 片，最小角 26.565°。3 × 3 根格遍歷兩種模板的 1,024 組排列，兩個線性場的合成殘差峰值低於 1.20×10⁻¹⁴，半餘切非負。多層細分另驗證兩材料帶電界面、局部電極、面積與電荷收支。專項含筆記本共 18 項通過，全套回歸 387 項通過，無失敗或跳過。HTML 已檢查桌面和窄螢幕、同步縮放、切換案例、輪次及場值。獨立筆記本逐格執行完畢，CPU 的 8 個 RMS 與命令列完全一致，無 CUDA 時狀態為 unavailable。

**小型案例**　HTML 使用 32 × 16 根格，控制區積分與極差門檻 10%。單位 mV，控制面積加權 RMS。

| 細分輪次 | 葉格 | 接縫格 | C 頂點 | C 誤差 | O 頂點 | O 誤差 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 512 | 0 | 561 | 0.7117 | 561 | 0.7117 |
| 1 | 1,004 | 32 | 1,088 | 0.2895 | 1,120 | 0.2534 |
| 2 | 2,996 | 96 | 3,152 | 0.1931 | 3,248 | 0.1584 |
| 3 | 10,940 | 244 | 11,243 | 0.1088 | 11,487 | 0.0898 |

將均勻格的 `--base` 依次設成 64、74、75、128，零輪細分，頂點及 RMS 分別為 8,385 / 0.04427、11,175 / 0.03311、11,476 / 0.03224、33,153 / 0.01107。均勻格在本例近似同頂點數時更準。固定 dual，將門檻換成 50%，C、O 第三輪為 0.7299、0.5967 mV。另有頂點取樣後加密反而變差的[反例](decisions/scientific/SDR-0001-discretization.md#二維動態細分與源項積分)。選格應再與殘差或通量跳躍指標對照。

**較大案例**　筆記本預設 64 × 32 根格，三輪後 C、O 各 44,161、44,705 點，RMS 各 0.03317、0.02980 mV，八次 CPU 求解的主機相對殘差都小於 9.78×10⁻¹¹，全域電荷不平衡低於 4.49×10⁻¹¹ C/m。一次獨立 CPU 報告（x86_64、Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、單執行緒 BLAS）四層合計 C、O 分別估計 4.95、4.90 s，其中建網與驗證 3.48、3.25 s，線性階段 0.504、0.538 s。若只消除線性階段，理想上限約 1.11、1.12 倍。計時隨主機負載改變。此環境未提供 NVIDIA 裝置，實機 CUDA 加速比待 Colab 回傳，尚未採用任何預設模板。

**CPU 規模對照**　另用原同向 P1、完整重建、三輪細分，將 `examples.poisson_stitch` 的 `--base` 依序設為 32、45、72、102，搭配 `--rounds 3 --repeats 3 --gpu off`。以下取自當日 `M5-Scaling.json`，時間為末輪純 CG 中位數，排除建網、組裝及插值。首列匯集三次獨立執行共九筆樣本，其他各三筆。

| base | C 頂點 | C 步數 | C 時間 (s) | O 頂點 | O 步數 | O 時間 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 44,161 | 763 | 0.430 | 44,705 | 766 | 0.450 |
| 45 | 87,084 | 1,244 | 1.092 | 87,816 | 1,246 | 1.467 |
| 72 | 222,942 | 1,501 | 5.666 | 224,142 | 1,503 | 5.523 |
| 102 | 447,815 | 1,986 | 20.021 | 449,483 | 2,047 | 20.370 |

這組測量只涵蓋線性 Poisson，最末列的頂點數約為首列十倍，CG 次數與單步成本均增加。二維 nMOS 含三場重解，時間應另外比較。

## 電導與遷移率對照

2026-12-27 · 延續下節的對齊組。TCAD 的端點次序為 D、S、B、G，取 `conductance(point)[0, [3, 0]] * 20e-6`，從 S/m 轉成 S。PB 模型依 G、D、B、S 排列，取汲極電流的前兩欄導數。各工作點保持源極及基板接地，汲壓取 5、25、50 mV。表內為相對固定遷移率 TCAD 的絕對百分比誤差中位數，舊電荷及 PB 電荷使用相同低場積分。恢復 θ 的一列只改 PB 遷移率。

| 模型 | L4 弱反轉 6 點 gm / gds | L2 強反轉 18 點 gm / gds |
|---|---:|---:|
| 舊電荷、固定遷移率 | 23.36% / 25.77% | 3.16% / 1.02% |
| PB 電荷、固定遷移率 | 6.60% / 6.81% | 1.98% / 0.81% |
| PB 電荷、θ = 0.7048746518 V⁻¹ | 32.47% / 32.32% | 40.78% / 36.33% |

弱反轉取閘壓 0.55、0.65 V，另求 L4 電導，25 mV 兩點的直接與伴隨法最大相對差 3.2×10⁻¹²。強反轉取 1.0 至 1.5 V，每 0.1 V 一點。42 組低汲壓的 PB 微分與 10 µV 中央差分最大相對差低於 2.5×10⁻⁸。

**L3 局部散射試算**　固定汲壓 25 mV。電流單位 µA，兩個電導單位 µS。此處只更動電子通量。與上表的固定遷移率對照分開解讀。

| 閘壓 | 電子遷移率 | ID | gm | gds |
|---|---|---:|---:|---:|
| 0.65 V | 固定 | 0.047813 | 1.27571 | 1.16396 |
| 0.65 V | 加入 Lombardi 表面散射 | 0.027450 | 0.72951 | 0.66826 |
| 1.30 V | 固定 | 11.55316 | 23.06971 | 446.76990 |
| 1.30 V | 加入 Lombardi 表面散射 | 6.14581 | 11.60545 | 237.80507 |

L2 的散射版以 20 和 10 µV 擾動重解，兩種差商相對差低於 6.8×10⁻⁸。從 L2 到 L3 的電導變化可達 4.17%，仍需加密。ngspice 44.2 的 42 點原卡與 C 卡試驗將各點有效遷移率固定後重算，電流相對差均低於 1.3×10⁻¹⁴。參閱[散射實驗與 BSIM3 解析](decisions/scientific/SDR-0015-nmos.md#局部遷移率與模型校準)。

**重跑**　工作區獨立包 `PB-mobility.zip` 內執行 `python3 -B summary.py` 從保存數據重算統計，`python3 -B bsim.py` 重跑兩張卡（另需 libngspice 44.2）。`l4.py` 和 `surface.py` 可重解 2D，見包內說明。下節的 PB 模型及凍結輸入另已放入版本庫，無需此外部包。

## 長通道 PB 電荷版

2026-12-27 · `device-solver@f5b5ebb` 上新增[可選的四端研究模型](pb-channel.md)，沿用 `compact-ml@746ce39` 的本徵端點約定，未更新另一分支。參閱[物理與驗證限制](decisions/scientific/SDR-0015-nmos.md#自洽-pb-電荷與端點分配)。可用下列指令重建兩張數據表。

```bash
python3 -B -W error -m examples.pb_channel --out /tmp/pb-results
python3 -B -W error -m unittest tests.test_pb_channel -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -W error -m unittest discover -q
```

重用保存的 TCAD 資料。兩組各 42 點 L4 平衡總面電荷相對誤差最大值為 0.0888%（原始等效材料）、0.0887%（對齊）。兩組另各有 L2、L6 的 7 個對照點，合計 112 筆。對齊組 54 筆低汲壓資料含 L2 的 42 點和 L3、L4 各 6 點。比較 0.55、0.65 V 閘壓各搭配 5、25、50 mV，固定同一低場輸運，電流絕對百分比誤差中位數如下。

| 網格 | 舊電荷 | 新 PB 電荷 |
|---|---:|---:|
| L2 | 29.47% | 11.83% |
| L3 | 26.49% | 8.10% |
| L4 | 25.36% | 6.69% |

11 項新增測試及全套 371 項回歸通過，無失敗或跳過。另對 42 組偏壓、兩組輸運設定核對密集及稀疏 AD 與 2 μV 中央差分，電流與電荷 Jacobian 最大絕對差分別為 1.45×10⁻¹⁴ S、1.30×10⁻²² F 以內。27 筆既有弱反轉積分值與新舊對照一致。取 `746ce39` 的 Bench 接 50 mV 電源和 500 kΩ，閘極 0.65 V 時汲極 26.98035 mV，與獨立負載線相差小於 2 pV。另測三頻交流及五步後向歐拉的介面。工作區有 `PB-channel.html`、圖表與 CSV。

## 弱反轉剖面實驗

2026-12-27 · 沿用 `device-solver@f5b5ebb`、`compact-ml@746ce39` 及下節實驗輸入。獨立包 `nMOS-Weak.zip` 含 36 個二維解和 [PB 對照與替換檢查](decisions/scientific/SDR-0015-nmos.md#弱反轉的空乏電荷與剖面)。L2 取 0.50 至 0.70 V、每 50 mV 一點。L3、L4 各取 0.55 與 0.65 V。每組 VDS 為 0、5、25、50 mV。15 個非零偏壓的原自研電荷積分相對關閉退化的電流最大差 0.0005% 以內。27 個非零解各取中央 40%、60%、80% 以同垂直網格電荷積分回算，81 次相對差均低於 0.00016%。從解壓副本執行 `analyze.py`、`build.py` 後電流、剖面、窗口表與 HTML 相同。桌面和手機各 24 組切換檢查通過。未調整模型或正式求解器。

## BSIM3 三方試配

2026-12-27 · `device-solver@f5b5ebb` 及 `compact-ml@746ce39`。依[共用輸入與三張試配卡](decisions/scientific/SDR-0015-nmos.md#bsim3-研究卡三方對照)完成 L2 網格 154 點。VGS 以 0.50、0.60、0.70、0.80、1.00、1.20、1.40 V 訓練，另留 0.55、0.65、0.75、0.90、1.10、1.30、1.50 V。每組 VDS 取 0、5、25、50、100、200、300、400、550、750、950 mV。下表是相對 TCAD 的絕對百分比誤差中位數，排除零汲壓，單位 %。

| 模型 | 低汲壓 21 點 ID / gm / gds | 較高汲壓 49 點 ID / gm / gds |
| --- | --- | --- |
| 原卡 | 25.31 / 30.96 / 27.38 | 32.23 / 37.31 / 82.57 |
| A 固定 VTH0 | 4.03 / 5.88 / 4.01 | 3.87 / 6.48 / 260.56 |
| B 對齊表面電位交點 | 3.86 / 9.04 / 7.15 | 5.61 / 10.84 / 278.99 |
| C 加重小電導 | 3.96 / 7.96 / 3.76 | 4.97 / 6.49 / 27.69 |
| 自研模型對齊組 | 38.78 / 41.52 / 38.71 | 38.58 / 40.37 / 70.38 |

較高汲壓 gds 平均絕對誤差由原卡 19.19 µS 降至 C 的 3.13 µS。TCAD 最大端電流和絕對值 1.18×10⁻¹⁹ A。兩個 25 mV 點的 gm、gds 與兩個 950 mV 點的 gds 差商相對差均低於 7×10⁻⁷。VDS = 25 mV 下，VGS = 0.65、1.30 V 兩點的 L2 電流較 L4 分別高 5.81%、0.60%。未全面驗證高汲壓網格收斂。

工作區的獨立實驗包 `nMOS-BSIM3.zip` 隨附 README、掃描程式、原始數值與卡片。從解壓副本依序重跑 `ours.py`、`fit.py`、`audit.py`、`ablation.py`、`mechanism.py`、`report.py`，CSV、統計表及 HTML 逐位元組相同。桌面和手機尺寸互動及下載檢查通過。原有 `python3 -B -W error -m unittest tests.test_nmos_long -v` 通過 6 項。

## 長通道參數對照

2026-12-27 · `device-solver` 從 `5c95f64` 接續。依 [5 µm 長通道參數表](nmos-long.md)比較 `compact-ml@12657ae` 的本徵 nMOS 和 [二維元件](../device/nmos.py)。以不可變的 `NMOSParameters` 傳遞氧化層、受體濃度、平帶電壓、熱電壓、電子遷移率與 SRH 開關。網格中閘長 5 µm，寬度換算 20 µm。保留舊版 0.5 和 1 µm 預設值。這是獨立算例，尚未升格為跨分支的共用介面。

下表皆為 25 mV 汲壓、第 3 級網格。括號為二維電荷估算組相對緊湊結果的差異。兩組程式共用低場遷移率、退化係數與物理輸入，各自由電荷決定有效遷移率。

| VGS | 模型 | ID (µA) | gm (µS) | gds (µS) |
|---|---|---:|---:|---:|
| 1.2 V | 緊湊 | 5.87765 | 13.55869 | 225.73718 |
| 1.2 V | 二維固定 μ₀ | 9.27737 | 22.32139 | 356.17627 |
| 1.2 V | 二維電荷估算 | 5.94329 (+1.12%) | 13.04163 (−3.81%) | 228.56183 (+1.25%) |
| 0.7 V | 緊湊 | 0.10339 | 2.52652 | 2.63413 |
| 0.7 V | 二維電荷估算 | 0.14489 (+40.14%) | 3.29482 (+30.41%) | 3.77789 (+43.42%) |

**網格與偏導**　分別用 `python3 -B -W error -m examples.nmos_long --level 1` 和 `--level 2` 跑六點。第 3 級以 `--level 3 --single` 檢查 1.2 V，另對 `ref = reference()` 設 `ref["points"] = ref["points"][:1]` 後執行 `compare(ref, 3)` 檢查 0.7 V。共 14 組，無失敗。L2 到 L3，1.2 V 三個電荷估算量的最大相對變化為 0.31%，0.7 V 為 2.36% 以內。固定 μ₀ 的 Jacobian 與 ±10 µV 重解最大相對差 1.82 × 10⁻⁸。另在 L1 兩個工作點用 ±50 µV 和各擾動點的 μeff 從頭重解，四個斜率相對差均低於 4 × 10⁻⁷。這些檢查不證明弱反轉已對準。

**回歸**　由原始提交重建的六點 JSON 與參考檔逐位元組相同。`python3 -B -W error -m unittest discover -q` 360 項通過，含 6 項新測試。依 [README](../README.md#二維-nmos) 執行 v1 快速回歸 32 點，零差異。本次未重跑 v1 全部 200 點。

## 嵌套式 DC 負載線

2026-12-27 · `device-solver` 的 `a65918b`、`b9e69a1`。在[單一自由汲極範例](../examples/nmos_load.py)用 50 mV 電源、串聯電阻、固定閘壓與接地源極及基板。給定試算汲壓 v，模型回傳 I、gds，電路用 `Circuit.dc_sweep` 把 I 當成流向地的電流源，求出 `Vload = VDD − R I`。以 `(Vload − v)/(1 + R gds)` 更新 v。超出括住根的區間、切線無法解析或重複試算點時改取中點。中間的 Vload 可超出電源範圍，送入元件的汲壓限於 0 至 50 mV。

**換模型驗證**　以雙精度運算。TCAD 用固定網格與直接靈敏度，電流和電導各乘一次寬度。另一條路徑唯讀取用 `compact-ml@6665946` 的 `examples/bsim3_compare/model.py`、`body.py` 及套件初始化檔。使用 `dc` 的 `id` 和 `gds`，以該分支 `tests/test_bsim3_dc.py` 的 BOOK 電性參數與預設修正改用本實驗 L、W。範例本身不依賴另一分支。快速模型與 TCAD 未做電性校準，亦未使用離線 tail 研究模型。

12 組條件含兩種閘長、兩級網格、四種閘壓，2 個模型各從 0 和 50 mV 起算，48 次全部收斂。另用 Brent 法直接求 `I(v) − (VDD − v)/R = 0`，TCAD 每次都從平衡解起算，這條驗證路徑不用電路 MNA 或電導。下表取第 2 級 TCAD，寬度 1 µm。

| 閘長 (µm) | Vg (V) | 負載 | TCAD 汲壓 (mV) | 快速模型汲壓 (mV) |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.9 | 20 kΩ | 22.19446 | 8.31956 |
| 1 | 0.9 | 20 kΩ | 34.25311 | 14.34561 |
| 0.5 | 0.5 | 4 GΩ | 24.89414 | 0.00056495 |
| 0.5 | 1.2 | 20 kΩ | 5.30893 | 5.26140 |

- 對各自的負載線，TCAD、快速模型最大電壓差依序為 4.194e−13、1.353e−13 V，最大 KCL 殘差 1.283e−19、3.523e−17 A。更新最多 5 和 11 步。兩套模型各自通過寬度加倍且負載減半的等電壓檢查。
- 從 0 V 起算的 24 個收斂點再用電流差分核對 gds。步距 1 µV，靠近區間端點時採三點單邊差分。相對回傳電導的最大差分別為 9.96e−9 和 4.36e−10。未驗證全電導矩陣的跨模型替換。
- 第 1 行若直接將 Vload 當作下次汲壓，局部誤差倍率 `−R gds` 分別約 −1.047 和 −4.955，交點附近的誤差會放大。電導修正後從零開始只需 4 和 3 次更新。此結論依負載、模型及工作點而異。

**獨立審查與高阻補測**　當 `1 + R gds` 抵銷至雙精度捨入量級，電壓殘差可能在離根數 mV 處變成零。加入拒絕假收斂及兩點來回振盪測試。回呼若只提供 float32 電流，也可能因量化停滯。另測第 1 級短閘、Vg = 1.2 V、R = 1 TΩ、起點 50 mV。沿用前次解時 30 步超限，放寬次數後仍停滯，KCL 約 −1.61e−24 A，乘電阻後超過 1 pV。改用 `--seed equilibrium`，相同停止條件下 16 次更新到 116.784 pV，與 Brent 解相差 1.84e−20 V。保留兩種初值策略，不自動切換。

**驗收**　[重跑指令](../README.md#nmos-串聯電阻的嵌套式-dc-實驗)。`python3 -B -W error -m unittest tests.test_nmos_load -q` 共 9 項、`python3 -B -W error -m unittest discover -q` 共 354 項，皆無失敗或跳過。另以伴隨法從 50 mV 重跑第 1 行，電壓差小於 1e−15 V。工作區 `nMOS-Mixed.zip` 內附原始資料、固定提交的取用方式和重跑腳本。獨立審查修正後，以儲存的電流和斜率在電路重播 223 筆紀錄，逐值相同。離線瀏覽器核對這些步驟與五種視窗寬度。

## 四端直流微分電導

2026-12-27 · `device-solver` 從 `348d398` 延伸至[四端偏壓](../device/nmos.py)及[四種微分方法](../device/nmos_dc.py)。以流入為正，列為電流、欄為被改變的電壓，順序皆為 D、S、B、G。每次 `solve` 省略的源極和基板均接地。[執行範例](../README.md#四端直流微分電導)與[推導和審查紀錄](decisions/scientific/SDR-0015-nmos.md#四端直流微分電導)可分開查閱。

**工作點**　Vd = 25 mV，第 2 級網格，閘長 0.5 和 1 µm 各測 Vg = 0、0.5、0.9、1.2 V。另取短閘的 Vg = 0.5 與 0.9 V，分別改為第 2 級零汲壓、第 1 級 25 mV，共 12 組。下表為短閘第 2 級的部分直接靈敏度結果，I 用 A/m，電導用 S/m。

| Vg (V) | Vd (mV) | Id | gds | gm | gmb |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0 | 0 | 3.83384e−4 | 0 | −3.53935e−10 |
| 0.5 | 25 | 6.2929e−6 | 1.55324e−4 | 2.14298e−4 | 1.68729e−5 |
| 0.9 | 0 | 0 | 73.5214 | 0 | −3.25612e−10 |
| 0.9 | 25 | 1.53378 | 49.9507 | 22.8663 | 1.11592 |

**數值核對**　12 × 4 種算法得到 48 個完整矩陣。以同網格直接靈敏度為對照，伴隨法、中央差分（h = 0.05 mV）、五點三次擬合（h = 0.5 mV）逐項最大絕對差依序為 1.156e−9、3.482e−6、2.039e−8 S/m。逐項容差採 `1e−13 S/m + r × |參考值|`，伴隨法 r = 1e−7，兩種取樣法 r = 1e−5，全部通過。直接法最大列和、欄和絕對值為 6.746e−10、2.586e−9 S/m。未人工調整矩陣總和。

**同一步距比較**　另在各工作點只改變汲壓，以 h = 5、0.5、0.05 mV 左右各取兩步。零點亦保留負向取樣。短閘第 2 級 Vg = 0.5 V、Vd = 25 mV 下，中央差分的 gds 相對偏差依序為 +0.5561%、+0.005551%、+0.00005551%，局部三次擬合為 −0.003947%、−3.929e−7%、−4.071e−9%。同一工作點從第 1 級改到第 2 級，直接法 gds 相差約 2.19%（以第 2 級為分母）。導數算法相符仍需另驗網格。

**關閉狀態補測**　Vg = 0 V、Vd = 25 mV，短、長閘各跑 `level=1,2,3`。重跑時用 `conductance(p)[0,2]` 取得 gmb，再以同一 p 對基板 ±0.05 mV 重解，比對電子和電洞電流之和的中央差分。三級短閘為 +1.6015、+1.5270、+1.5181（×10⁻¹⁰ S/m），長閘為 −4.6146、−4.9449、−4.9581（×10⁻¹¹ S/m）。此符號只描述本模型的特定工作點。

**重跑及驗收**　`0d8f5a8` 加入四端電導，`23cd510` 修正低精度輸入與重疊取樣。修正後以下 10 項專項、345 項全套測試均通過，無失敗或跳過。第 3、4 行重跑的 v1 基準 200 點無差異。另重算 12 組電流與直接、伴隨矩陣，並重算短閘第 2 級 0.9 V / 25 mV 的兩種取樣矩陣，26 個矩陣逐值等於修正前的雙精度實驗資料。工作區實驗包含 `study.py`、`off.py`、`verify.py`、JSON、CSV 及離線圖表。Chromium 離線載入文件內容，核對 48 個矩陣、選格、寬度換算、三種步距及五種視窗寬度。

```sh
python3 -B -W error -m unittest tests.test_nmos_dc -q
python3 -B -W error -m unittest discover -q
python3 -B -W error -m examples.nmos /tmp/nmos-g-full --jobs 3
python3 -B -W error -m examples.nmos_compare tests/data/nmos-v1.json /tmp/nmos-g-full/nmos.json
```

## 二維 nMOS 輸出特性

2026-12-26 · 使用 `device-solver@a09554f` 現有求解器及 [v1 端點](../tests/data/nmos-v1.json)進行[低汲壓實驗](superpowers/plans/2026-12-26-nmos-output.md)。源極、基板接地，閘壓固定，汲壓每步 5 mV。第 1、2 級各兩種閘長、四個閘壓、11 個汲壓，正反兩次共 352 筆。無失敗或跳過。第 2 級正掃的汲電流如下，單位為 µA/µm，各欄依序為短閘 0.5 µm、長閘 1 µm。

| 閘壓 (V) | 5 mV | 25 mV | 50 mV | 中點高於兩端連線 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3.5210e−12 / 1.9472e−12 | 1.3169e−11 / 7.5204e−12 | 1.9595e−11 / 1.1622e−11 | 34.41% / 29.42% |
| 0.5 | 1.7515e−6 / 3.7146e−7 | 6.2929e−6 / 1.3157e−6 | 8.8927e−6 / 1.8270e−6 | 41.53% / 44.03% |
| 0.9 | 0.35485 / 0.14738 | 1.53378 / 0.62261 | 2.54059 / 1.00137 | 20.74% / 24.35% |
| 1.2 | 2.10544 / 1.09960 | 10.23033 / 5.32153 | 19.71668 / 10.20297 | 3.77% / 4.31% |

全部曲線的汲電流隨汲壓單調增加。關閉時，汲壓從 5 增至 50 mV，短閘的基板分流比從 29.38% 升至 36.46%，長閘從 59.90% 升至 66.97%。零汲壓不定義此比例。見[中點偏差與弱反轉對照](decisions/scientific/SDR-0015-nmos.md#低汲壓輸出特性與初值)。

- 176 對正反掃描與 64 筆端點比對通過。兩個方向各對照相同的 32 筆 v1 值。非零汲壓最大汲電流相對差 6.601e−14，分母取正掃。回到零汲壓，最大端電流絕對值 4.729e−27 A/m。
- 兩級網格間的非零汲壓最大汲電流相對差 2.185%，分母取第 2 級，出現在短閘、閘壓 0.5 V、汲壓 50 mV。網格敏感度與掃描方向差異分開計算。
- 最大無因次殘差 3.3382e−14，最大更新量 5.448e−9。最大端電流和絕對值 1.251e−14 A/m，中央截面差 5.131e−14 A/m，自由節點失衡絕對值之和 9.220e−10 A/m。三個接觸與右半背面改以邊積分重算，最大差 3.553e−15 A/m。

以下程式在專案根目錄可重現每個工作點。回到零汲壓使用 `solve`，不覆寫為平衡解。

```python
from device.nmos import NMOS

for level in (1, 2):
    for length in (0.5, 1.0):
        d = NMOS(length, level)
        for gate in (0.0, 0.5, 0.9, 1.2):
            eq = d.equilibrium(gate)
            for start, stop, step in [(0, 55, 5), (50, -5, -5)]:
                point = eq
                for mv in range(start, stop, step):
                    if mv or step < 0:
                        point = d.solve(point, gate, mv / 1000)
                    print(level, length, gate, step, mv, point.currents)
```

執行 `python3 -B -W error -m unittest tests.test_nmos tests.test_nmos_example -q`，12 項通過。另交付 `nMOS-Output.zip`，含 `sweep.py`、`verify.py`、離線 HTML、PDF、CSV 和 JSON。驗證程式拒絕 12 類故意破壞的資料。離線 Chromium 核對 352 筆結果、96 組圖表狀態、切換、下載及窄螢幕。獨立複核通過。未修改正式求解器或 v1。

## 電極設定與基板分流

2026-12-26 · `device-solver@bcc7db6`。將 [GSS 的線段、電極區域與電源設定](decisions/technical/TDR-0005-gui.md#gss-電極設定參考)留作設計參考。沿用 CAD 吸附、局部電極與 nMOS 固定接觸，兩條求解路徑仍各自獨立。重跑 `python3 -B -W error -m unittest tests.test_plane tests.test_plane_api tests.plane_browser tests.test_nmos -q`，24 項通過，無失敗或跳過。

從 [v1 資料](../tests/data/nmos-v1.json)選 `Vd=0.05` 的成功點，按閘壓排序，另看 `abs(Ib)` 和 `abs(Ib/Id)`。閘壓 0 至 0.30 V 間，第 2 級網格短閘的基板電流大小由 7.14 升至 8.85 pA/m，長閘由 7.78 升至 9.54 pA/m。汲電流成長更快，所以兩者的基板占比都下降。第 1、2 級首次觀察到占比低於 1% 的閘壓均為短閘 0.25 V、長閘 0.30 V。取樣間距 50 mV，這些數值僅代表取樣點，不能當成臨界電壓。此處僅重讀原掃描，未改動求解器或基準。

## 二維 nMOS

2026-12-26 · `device-solver@eb467d4`。在 300 K 下使用顯式氧化層、矽內 Box / SG 與 SRH，採全耦合阻尼 Newton 和解析 Jacobian。[模型、準費米參考修正與容差](decisions/scientific/SDR-0015-nmos.md) · [呼叫方式](ARCHITECTURE.md#二維-nmos)。

閘壓 0 至 1.2 V，步距 50 mV。每個閘壓先求熱平衡再加 50 mV 汲壓。短閘 0.5 µm、長閘 1 µm，第 1、2 級網格共 200 點。第 3 級僅重跑下表四個閘壓及其平衡對照，共 16 點。各級格數為短閘 50×36、100×72、150×108，長閘 70×36、140×72、210×108。

| 閘壓 (V) | 第 2 級短閘 Iᴅ (µA/µm) | 第 2 級長閘 Iᴅ (µA/µm) | 第 2→3 級相對差，短 / 長 |
| ---: | ---: | ---: | ---: |
| 0 | 1.95948e−11 | 1.16220e−11 | 0.278% / 0.157% |
| 0.5 | 8.89266e−6 | 1.82699e−6 | 0.404% / 0.322% |
| 0.9 | 2.54059 | 1.00137 | 0.307% / 0.310% |
| 1.2 | 19.71668 | 10.20297 | 0.255% / 0.226% |

上表固定汲壓 50 mV，分母取第 3 級電流絕對值。八組差異都比第 1→2 級小。閘壓 0 V 時，短閘、長閘的 |Iʙ/Iᴅ| 分別約 36.5%、67.0%。加總右半區方程後，須用汲極加右半基板驗算中央截面。這組資料限於低汲壓和固定遷移率。

216 點全數收斂。最大無因次殘差 5.951e−14，最大更新量 9.199e−9。最大端電流和絕對值 1.251e−14 A/m，最大截面差 3.523e−14 A/m，自由節點失衡絕對值之和最大 2.229e−9 A/m，均通過逐點門檻。另從 6 份 NPZ 核對所有接觸中性、沿電極電流、平衡邊電流和積分結果。

```sh
python3 -B -W error -m unittest discover -q
python3 -B -m examples.nmos /tmp/nmos --jobs 2
python3 -B -m examples.nmos_compare tests/data/nmos-v1.json /tmp/nmos/nmos.json
python3 -B -m examples.nmos /tmp/nmos-quick --quick --jobs 2
python3 -B -m examples.nmos_compare tests/data/nmos-v1.json /tmp/nmos-quick/nmos.json --quick
python3 -B -m examples.nmos /tmp/nmos-fine --quick --levels 3 --jobs 2
python3 -B -m examples.nmos_report /tmp/nmos
python3 -B -W error -m tests.nmos_browser /tmp/nmos
```

Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。335 項回歸及 1 項離線 Chromium 驗收通過，無失敗或跳過。瀏覽器以文件內容載入，核對 200 點電流與中央電位、場量切換、JSON 比較、320 至 1100 px 版面及無網路請求。完整掃描保存在 [v1 JSON](../tests/data/nmos-v1.json)。另以預設解法及 SuperLU `MMD_AT_PLUS_A` 排序各重跑 32 點，比對均無超限，替代排序非零汲電流最大相對差 3.91e−14。替換方式見[實測程式](../tests/test_nmos_example.py)。上述檢查未比較速度，亦未對外部量測驗證。

## 瀏覽器內的 MOS 求解展示

2026-12-26，基準 `device-solver@201c924`。新增[單檔產生器](../examples/mos_live.py)與[求解核心](../examples/mos_live.js)。可離線調整閘壓（−0.500 至 +1.200 V，步距 1 mV）、四種閘長和四級網格，重播 Newton，取樣節點、展開程式、重算 C–V 與下載 JSON。範圍限於二維理想 MOS 電容的熱平衡與準靜態靈敏度。既有 207 組報告和 Python 正式求解器保持原樣。

```sh
python3 -B -m examples.mos_live /tmp/MOS-Solver.html
python3 -B -W error -m unittest discover -q
python3 -B -W error -m tests.mos_live_comparison -v
python3 -B -W error -m tests.mos_live_browser -v
```

- 完整回歸 323 項通過，無跳過。內含 [5 項核心測試](../tests/test_mos_live.py)，涵蓋逐點電位、電荷守恆、靈敏度、回溯、格距和失敗處理。缺少 Node.js 時這 5 項會跳過，跨語言驗收也需要 Node.js。
- [跨語言驗收](../tests/mos_live_comparison.py) 1 項通過。每種閘長在標準網格全掃 35 點，其餘三級各取 7 點，共 224 組。與相同網格的 Python 解相比，最大閘電荷差 1.05×10⁻²² C/m，微分電容最大相對差 3.10×10⁻¹³ 以下，中央表面電位差 2.06×10⁻¹⁴ V 以下。同網格對照只能驗證實作一致性。[獨立的格距檢查](decisions/scientific/SDR-0014-mos2d.md#閘極端點對齊格點後還要檢查兩側格距)促成 0.75 µm 閘極的局部加密。
- [離線操作驗收](../tests/mos_live_browser.py) 5 項通過，需要 Playwright 與 Chromium。含快速切換、回溯重播、電荷差分驗算、下載、窄螢幕，並覆蓋獨立審查後修正的放大取樣、平帶說明和無 Worker 掃描狀態。此環境管理政策封鎖 `file://`，驗收由 `set_content` 直接載入相同 HTML，瀏覽器設為離線。未驗證其他瀏覽器或從檔案總管啟動的路徑。

## 二維 MOS 電容

2026-12-26，基準 `device-solver@c555bc2`。沿用[一維理想電容](#一維-mos-電容)參數，橫向 2 µm、背接地、兩側和未覆蓋的氧化層頂面為零法向通量。三種閘長各 69 點，在同一張非均勻矩形網格計算。解析度參數 s = 12，橫向 8s 段，矽在深度方向 10s 段，氧化層 s/2 段。x = ±250、±500 nm 均為實際格線。靠近端點和矽表面加密。

- 207 組二維與一維配對全部成功。全覆蓋時相同深度格線的電位最大差 7.43e−14 V，面電容最大差 3.87e−16 F/m²。所有工作點的電荷不平衡最大 1.96e−22 C/m。這項比對只檢查降維一致性。
- 0.5 µm 閘極在 0.675 V 和 0.9 V 的面電容相對一維分別變化 +62.24% 和 −17.51%。[分區電荷的微分](decisions/scientific/SDR-0014-mos2d.md#何時邊緣讓面電容增加)解釋了方向差異。將兩側各加寬 1 µm 並保留全部舊格線，兩種有限閘長在這兩個偏壓的電容相對變化最大 1.15e−8。
- 下面固定 0.5 µm 閘極、+0.9 V。最後一次加密時總電容變化約 0.034%，氧化層頂邊最大橫向場增加約 46%。理想混合邊界的格邊峰值不適合估算崩潰。

| 橫向 × 深度 | C′（nF/m） | 中央表面電位（V） | 介面最大橫向場（MV/m） | 頂邊最大橫向場（MV/m） |
| --- | ---: | ---: | ---: | ---: |
| 48 × 63 | 1.390341 | 0.797398 | 14.893 | 83.183 |
| 96 × 126 | 1.390326 | 0.797501 | 14.728 | 125.591 |
| 192 × 252 | 1.389854 | 0.797522 | 14.639 | 183.092 |

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_mos2d tests.test_mos2d_example
python3 -B -W error -m examples.mos2d /tmp/mos2d --refine
python3 -B -W error -m tests.mos2d_convergence -v
python3 -B -W error -m unittest discover -q
```

318 項回歸（含 8 項新增測試）及 2 項獨立研究驗收均通過，無失敗或跳過。獨立審查後已區分一維參照與二維主解失敗。刻意用 s = 2、4 次迭代上限，0.5 µm 閘極 +0.85 V 時二維成功、一維失敗，掃描保留來源且同向停止。用 Chromium 核對 207 點的顯示值，另檢查 390 和 320 px 寬的剖面、縮放與失敗點清空。尚未驗證高頻、實測或二維源汲極輸運。

## 一維 MOS 電容

2026-12-26，基準 `device-solver@5bd5f96`。[一維理想電容](decisions/scientific/SDR-0013-mos.md)從平帶分向 −0.5 V 與 +1.2 V 掃描，步距 25 mV。300 K 的 P 型矽厚 2 µm，受體濃度 10²² m⁻³，5 nm 氧化層均分 5 段。矽靠近介面加密。四級各 69 點全部成功，無失敗或跳過。表中為完整網格相對半無限矽的最大絕對差，電容差另除以固定的 Cₒₓ = 0.00690627 F/m²。

| 矽段數 | 表面電位（µV） | 閘極電荷（nC/m²） | 電容（F/m²） | 電容差 / Cₒₓ |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 129.132 | 891.82 | 4.1408e−6 | 6.00e−4 |
| 256 | 32.436 | 224.01 | 1.0463e−6 | 1.51e−4 |
| 512 | 8.119 | 56.07 | 2.6228e−7 | 3.80e−5 |
| 1024 | 2.030 | 14.02 | 6.5614e−8 | 9.50e−6 |

- 加密一倍，三項最大誤差各約減至四分之一。在 512 段，完整與等效邊界的表面電位、閘極電荷及電容最大差為 2.78e−17 V、3.69e−18 C/m²、7.20e−17 F/m²。兩者共享矽離散誤差，不能以這三個差值代表物理準確度。
- 512 段各偏壓的 |閘極 + 矽 + 背電極電荷| 最大 3.69e−18 C/m²。另對每點加減 10 µV 重解電荷，中心差分與 Jacobian 靈敏度的最大差約 6.04e−12 F/m²。最低取樣電容為 0.03632 µF/cm²（0.675 V），強反轉判準為 0.78483 V，至 1.2 V 回升到 0.59053 µF/cm²。只適用準靜態。
- 改變矽厚度的檢查用 0.55 V。厚度 0.1 µm、128 段時背電極電荷達 −4.15e−4 C/m²，表面電位比半無限解低 24.73 mV。厚度 2 和 4 µm 分別取 1024 和 2048 段，背電極電荷絕對值皆小於 3e−23 C/m²，表面電位相差 0.072 µV。段數也跟著改變，後一數字同時含網格與有限厚度誤差。

```sh
python3 -B -W error -m unittest tests.test_mos tests.test_mos_example
python3 -B -W error -m examples.mos /tmp/mos
python3 -B -W error -m unittest discover -q
```

15 項 MOS 測試及含前述測試的 310 項回歸通過，無失敗或跳過。開啟 `/tmp/mos/mos.html` 查看[剖面及誤差表](ARCHITECTURE.md#一維-mos-電容)。Chromium 在 1280、390、320 px 寬各核對 69 個位置的電位、壓降、電荷與電容，並檢查切換電場、曲線選點及失敗點清空。刻意用 `--max-iterations 0` 時每級只有平帶成功，兩個方向各失敗一次，其餘 66 點跳過，退出碼 1。另以 4 次迭代上限檢查 512 段的部分收斂情況，34 點成功、2 點失敗、33 點跳過。獨立審查後補驗近平帶暖啟動、含絕對容差的 CG 與半解析求根精度，修正前後預設 69 點的表面電位、電荷及電容逐點相同。未做高頻、非理想效應、二維 MOS 或量測驗證。

## 里程碑

目前 M 系列涵蓋共用數學核心與元件模擬器。[M4 與 M5 起點已確認](decisions/technical/TDR-0003-mesh.md#m4-與-m5-的順序)。後續工作尚未逐項編號。

| 里程碑 | 實作與驗證 | 尚缺 |
| --- | --- | --- |
| M0 自動微分 | 已完成 · [25 項](#m0-驗證基準)。獨立 ADContext、DenseAD、SparseAD、數值函數 | 舊版與一般次方差異見文末 |
| M1 Mesh、Field、DOF | 已完成 · [20 項](#m1-一維驗證)。一維非均勻網格、場、局部與全域編號 | [分區、材料側拆分及二維擴充](decisions/technical/TDR-0003-mesh.md)待設計 |
| M2 共用組裝與一維 Poisson | 已完成 · [30 項](#m2-一維驗證)。[方案 C](decisions/technical/TDR-0002-math.md)、固定電荷、兩端定電位，三路均達二階 | 正式 AD 效能未定，獨立分區實驗見 M5 |
| M3 一維 PN 接面漂移擴散 | 已完成 · [熱平衡、正逆偏掃描、SRH、守恆和網格驗收](#m3-一維矽-pn-接面) | [基準假設](decisions/scientific/SDR-0002-pn.md)未用量測校準，尚未接入電路 |
| M4 固定網格二維靜電與 CAD | 首版完成 · [直邊 CAD、固定體電荷、局部電極、面電荷與重建網格](#m4-固定網格二維靜電工作台) | GUI 尚未接曲邊、斜邊、取樣手繪或三角建網 |
| M5 先驗一維 GPU 加速 | 進行中 · [百萬段 CPU 基準、分區、Ghost Cell 圖解與 Colab](#m5-一維分區與-ghost-cell)。[65,536 段 FGMRES 與 Block Jacobi](#m5-分區預條件器重用)已通過 CPU 和 Tesla T4 數值驗證 | 百萬段全域前綴和的 GPU 驗證及端到端加速比仍待測 |
| 二維後續 · 編號待定 | [二維矽漂移擴散](#二維矽漂移擴散)可用 Python 解整邊與局部接觸。靜電已驗固定非鈍角三角形及一組混合接縫。[矩形四元樹與 CPU／實體 GPU 比較](decisions/scientific/SDR-0005-rectangular-poisson.md)仍在 MVP 範圍 | 動態細分、自動三角化及[接縫適用範圍](decisions/scientific/SDR-0001-discretization.md#接縫模板與格心通量的適用範圍)分開驗證 |
| GUI 圖形使用者介面 | [PN 接面工作台](decisions/technical/TDR-0005-gui.md#一維-pn-接面工作台)、[一維 Poisson](#一維-poisson-操作介面)，[三種網格模式](#三種網格模式)、實體區間與端點著色、求解、比較及匯出。[一維函數編輯器](#一維函數編輯器原型)與[二維 CAD、填色建網和邊界條件](#cad-點選與邊界條件)可分別試用，支援[剖面提取與自訂範圍](#剖面影像與自訂畫布)、[畫布縮放與平移](#二維畫布縮放與平移) | 函數源項接入 M2、二維任意公式、曲邊格面與對應的物理條件組裝，其他分支與長期平台待定 |

**其他方向**　[電路模擬器、緊湊模型與神經網路、元件模擬器](decisions/technical/TDR-0001-architecture.md)同等重要，頂層為 Mixed-Mode Simulation。電路已有獨立版，[製程變異與 PyTorch 模型](decisions/scientific/SDR-0003-variation.md)由另一分支負責，尚未耦合。[雪崩崩潰](decisions/scientific/SDR-0002-pn.md)留作 MVP 後的進階挑戰。

## 二維矽漂移擴散

**2026-12-26 · `device-solver@4747558` 後續**　[Python 求解器](ARCHITECTURE.md#二維矽漂移擴散)在固定網格聯立 Poisson、電子和電洞連續方程。[PN 範例](../examples/pn2d.py)用 4 × 1 µm 矽片，比較左端整邊和只接下半邊，右端整邊接地。開啟 SRH，從平衡分別掃至 −0.20 V 和 +0.40 V，每步 0.05 V。下表為 +0.40 V 的陽極電流及整邊接觸的跨維度檢查。

| 網格 | x、y 分段 | 整邊（µA/m） | 下半邊（µA/m） | 整邊電流除以高度與同 x 分段 M3 的最大差，含全部 13 點（A/m²） |
| --- | ---: | ---: | ---: | ---: |
| 矩形 | 40 × 10 | 235.5060 | 218.2753 | 8.88×10⁻¹⁶ |
| 交錯三角形 | 40 × 10 | 235.4989 | 217.9615 | 7.06×10⁻³ |
| 矩形 | 80 × 20 | 234.8575 | 216.3469 | 1.99×10⁻¹³ |
| 交錯三角形 | 80 × 20 | 234.8567 | 216.1878 | 8.36×10⁻⁴ |

**觀察**　細矩形網格縮短接觸後，順偏電流降 7.88%，電流線在接觸端點附近集中。逆偏 −0.20 V 時兩組依序為 −2.5500×10⁻¹⁰、−2.4923×10⁻¹⁰ A/m。+0.40 V 下，局部接觸的矩形網格加密後，垂直邊上的最大 |Jy| 從 569 增至 839 A/m²。整邊細網格的最大 |Jy| 小於 6×10⁻¹³ A/m²。應分開檢查端電流、固定區域的平均值及端點峰值。上表只驗離散解的一致性，未證明峰值收斂或製程準確度。詳見[模型及驗收門檻](decisions/scientific/SDR-0002-pn.md#二維矽漂移擴散)。

**驗證**　4 組網格 × 2 組接觸 × 13 個工作點共 104 點全數通過。無因次殘差最大 5.05×10⁻¹⁷ 以內。陽極與接面截面電流差、兩端電流和的絕對值均 ≤ 1.63×10⁻¹⁹ A/m，自由頂點不平衡量的絕對值之和 ≤ 3.03×10⁻¹⁷ A/m。以解析導數、稀疏 AD、有限差分交叉檢查 Jacobian。獨立審查後加入偏壓改變時至少一次 Newton 修正與極小偏壓回歸，重跑四份 JSON 內容一致。全套 295 項含新測試 13 項，另有 1 項一維整合驗收（78 點），均通過，無失敗或跳過。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest discover -q
python3 -B -W error -m tests.pn_convergence
for nx in 40 80
do
    python3 -B -W error -m examples.pn2d --nx "$nx" --ny "$((nx/4))" > "rect-$nx.json"
    python3 -B -W error -m examples.pn2d --nx "$nx" --ny "$((nx/4))" --triangles > "tri-$nx.json"
done
```

## 局部接觸的網格加密實驗

**2026-12-26 · `device-solver@53bb204` 後續**　沿用[二維矽 PN 接面](#二維矽漂移擴散)的下半邊接觸與 SRH。每組從平衡以 0.05 V 掃至 +0.40 V。下表為終點，按單位出平面深度報告電流。平均區域固定在電極端點右上方 200 × 200 nm。峰值為所有垂直邊上 |Jy| 的最大值。最後一欄為穿過峰值所在對偶面的電流，該面會隨加密縮短。[取樣方法與解析對照](decisions/scientific/SDR-0002-pn.md#局部歐姆接觸的網格敏感度)。

| 網格 | 格距 h（nm） | 陽極電流（µA/m） | 平均（A/m²） | 峰值（A/m²） | 單面電流（µA/m） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 矩形 | 100 | 218.2753 | 252.499 | 568.894 | 28.4447 |
| 矩形 | 50 | 216.3469 | 247.503 | 838.990 | 20.9748 |
| 矩形 | 25 | 215.5149 | 243.706 | 1211.231 | 15.1404 |
| 矩形 | 12.5 | 215.1310 | 241.525 | 1730.589 | 10.8162 |
| 交錯三角形 | 100 | 217.9615 | 244.300 | 592.480 | 22.2180 |
| 交錯三角形 | 50 | 216.1878 | 243.525 | 871.303 | 16.3369 |
| 交錯三角形 | 25 | 215.4344 | 241.986 | 1256.230 | 11.7772 |
| 交錯三角形 | 12.5 | 215.0904 | 240.799 | 1793.745 | 8.4082 |

**觀察**　最後一次格距減半，兩種網格陽極電流各下降 0.178%、0.160%，平均各下降 0.895%、0.490%，峰值各升高 42.88%、42.79%。以最後兩級計算 log₂(細峰值/粗峰值)，得到 0.515 與 0.514。上升幅度接近理想等電位與絕緣交界的局部 Laplace 解。最細網格的兩組端電流相差 0.019%。這些是相鄰層級及兩種離散方式的差異，連續 PN 解的誤差仍未知。

**對照與驗證**　將兩區都改為 10²¹ m⁻³ 的 P 型矽，前兩級矩形網格的無因次電位與電流對同網格 Laplace 解的絕對差皆低於 3×10⁻¹⁴。四級 Laplace 幾何因子相對解析值的誤差依序為 0.813%、0.413%、0.208%、0.104%。另以 80 × 20 矩形網格重跑整邊 PN 接觸，最大 |Jy| 小於 6×10⁻¹³ A/m²。局部接觸的 64 個順偏點均成功。加驗 +0.40 V 的各垂直截面，截面與陽極電流差、兩端電流和的絕對值均 ≤ 3.26×10⁻¹⁹ A/m。

[獨立收斂測試](../tests/pn2d_convergence.py)包含手算取樣、均勻矽對照、矩形及交錯三角網格，耗時較長，與一般回歸測試分開。4 項獨立驗收與 295 項一般回歸均通過，無失敗或跳過。這組案例用最後兩級的端電流相對變化 < 0.5%、平均相對變化 < 2% 及峰值倍率與 √2 相差 < 0.10 作為回歸檢查。求解器的驗收門檻維持原值。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m tests.pn2d_convergence -v
python3 -B -W error -m unittest discover -q
```

## 跨案例 Krylov 比較

**2026-12-26 · `device-solver@04005d6` 後續**　[實驗](../examples/krylov_compare.py)用同一個 [CPU 線性入口](ARCHITECTURE.md#共用線性求解與時間積分)，比較直接法、CG、BiCGSTAB 和 FGMRES。四個案例各列十組。29 組通過（含四組直接法）、3 組未完成、8 組因 CG 適用條件略過。[方法與限制](decisions/scientific/SDR-0011-m5-solvers.md#二維靜電與一維-pn-交叉比較)。

下表列出**矩陣向量乘法次數**，含迭代器與共用入口的殘差驗算、未完成嘗試。每個 PN 欄位累計整份掃描，未完成者標出實際通過點數。直接法只作基準，沒有把它的分解工作換算成乘法次數。

| 方法 | 預條件器 | 完整電極 | 半寬電極 | PN 20 段 | PN 40 段 |
| --- | --- | ---: | ---: | ---: | ---: |
| CG | 無 | 87 | 92 | 略過 | 略過 |
| CG | Jacobi | 19 | 77 | 略過 | 略過 |
| CG | ILU | 略過 | 略過 | 略過 | 略過 |
| BiCGSTAB | 無 | 127 | 133 | 9,364（1/13） | 9,494（1/13） |
| BiCGSTAB | Jacobi | 38 | 118 | 5,588 | 11,096 |
| BiCGSTAB | ILU | 5 | 4 | 416 | 436 |
| FGMRES | 無 | 89 | 130 | 7,473 | 4,836（1/13） |
| FGMRES | Jacobi | 20 | 105 | 3,721 | 7,689 |
| FGMRES | ILU | 5 | 5 | 529 | 548 |

- 完整與半寬電極的全部適用組合通過。每米電容相對誤差 ≤ 1.74×10⁻⁹，電荷不平衡絕對值 ≤ 2.52×10⁻¹⁹ C/m，與直接法的電位差 ≤ 6.18×10⁻¹⁰ V。完整電極的電容比解析解，半寬電極比同網格直接法。
- 完成 13 點的 PN 組合中，最大無因次殘差 ≤ 2.47×10⁻¹⁶，總電流密度峰對峰差 ≤ 5.69×10⁻¹³ A/m²，與直接法的電流密度最大差 ≤ 6.26×10⁻¹³ A/m²。三組失敗都只完成平衡點，正反向偏壓重試合計各 18 次，降至最小步距仍無法前進。
- `cases` 中每列的 `work` 提供 `iterations`、`matvecs`、`applications`、`builds` 和 `projection_pairs`。無預條件器時套用的是恆等函數。先核對 `status` 與 `accepted_targets`，失敗案例的誤差只涵蓋有解的目標點。詳見 `failed_targets` 和 `retries`。本輪沒有估算耗時或 GPU 加速比。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m examples.krylov_compare > krylov-comparison.json
python3 -B -W error -m unittest tests.test_krylov tests.test_krylov_compare -v
python3 -B -W error -m unittest discover -q
python3 -B -W error -m tests.pn_convergence
```

Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。新增 11 項測試，全套 282 項通過，無失敗或跳過。另用原預設直接法跑 PN 整合驗收，200、400、800 段分別開關 SRH，78 個目標點通過。獨立審查後補測自訂預條件器失敗時的計數、CG 拒絕非對稱矩陣後的紀錄與快取。修正前後的四案例 JSON 逐位元組相同。

## M5 尺度化與殘差修正

**2026-12-26 · `device-solver@97ef630` 後續**　[CPU 研究範例](../examples/poisson_scaling.py)重現 65,536 段一維 Poisson 的三個係數突變點。固定 α = 0 的 Block Jacobi，分別解 α = 0.5、0.501、0.51。每一點從零開始，表中迭代次數依此順序排列。最終驗收同時核對未縮放 CSR 與物理通量差，詳見 [SDR-0011 的推導與限制](decisions/scientific/SDR-0011-m5-solvers.md#尺度化殘差修正與乘積捨入)。

| 實驗組 | 上限 128 通過 | 上限 256 通過 | 上限 256 實際迭代數 |
| --- | ---: | ---: | --- |
| 原始 CSR | 0/3 | 3/3 | 177、177、179 |
| 對稱對角尺度化 | 0/3 | 1/3 | 177、162（拒收）、172（拒收） |
| 尺度化並換算內部容差 | 0/3 | 3/3 | 177、167、177 |
| CSR 加一次殘差修正 | 0/3 | 3/3 | 每點 87 + 88 |
| 尺度化加一次殘差修正 | 0/3 | 3/3 | 每點 87 + 88 |
| 只提高加總精度 | 0/3 | 3/3 | 每點 177 |
| 提高整個 CSR 乘積精度 | 3/3 | 3/3 | 94、94、95 |
| FP64 通量差 | 3/3 | 3/3 | 每點 94 |
| FP64 通量差加已儲存的對角差額 | 3/3 | 3/3 | 每點 94 |
| 原始 CSR 改用當前係數重建分解 | 3/3 | 3/3 | 62、64、65 |

共 60 次對照，40 次通過。18 次用完 128 輪，另 2 次通過縮放後的內部容差但原 CSR 殘差超標。通過點的最大絕對電位誤差 ≤ 7.75×10⁻¹⁰ V、介面電荷誤差 ≤ 1.25×10⁻⁹ C/m²、全域電荷不平衡絕對值 ≤ 1.19×10⁻⁸ C/m²。相同乘積下的尺度化幫助有限。改寫乘積可保持原有儲存係數，仍在原預算內通過三點。未測耗時、GPU、PN、多維或非均勻網格，也未改共用求解器。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m examples.poisson_scaling > m5-scaling.json
python3 -B -W error -m unittest tests.test_poisson_scaling -v
python3 -B -W error -m unittest discover -q
```

Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。若 `longdouble` 精度與 FP64 相同，重跑時會少兩組。JSON 的 `stages` 與 `matvecs` 分別記錄各階段迭代數與 FGMRES 內部乘積總數，另列 `csr_checks`，均不含物理驗收或建構成本。`last_inner_relative` 只對應最後一次內部求解，`csr_relative` 對應最近已完成階段的未縮放解。以 `accepted` 判斷最終是否通過。[5 項針對性測試](../tests/test_poisson_scaling.py)與全套 271 項均通過，無失敗或跳過。

## 共用預條件器與試步回復

**2026-12-26 · `device-solver`**　接續 `6574b37` 的共用線性入口與 `421d46c` 的重用策略。PN、Poisson、二維靜電與電路可直接傳入 [CPU 管理器](ARCHITECTURE.md#共用線性求解與時間積分)。Newton 失敗、物理驗收失敗、SDIRK2 第二階段失敗及 VSVO 拒步均可回復。估計誤差的半步和輸出取樣不會改寫正式步的快取。保留預設直接法、原時間公式及獨立 Colab 實驗。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_linear tests.test_preconditioner -v
python3 -B -W error -m unittest discover -q
python3 -B -W error -m tests.pn_convergence
```

相較 244 項基準新增 22 項。線性入口與預條件器 30 項、全套 266 項均通過，無失敗或跳過。另用預設直接法通過 1 項 PN 整合驗收，含 78 個目標點，最大總電流密度峰對峰差 1.4069×10⁻¹¹ A/m²。

**獨立審查後的回歸測試**　用最終 FP64 解檢查殘差，拒收溢位的容差及非有限稀疏係數。舊分解運算溢位可觸發一次按需重試。保留直接法收到的非正規 CSR／CSC 儲存位置，另驗 COO 和未標明型別的純算子。7 項新增測試先重現錯誤，修正後全部通過。重跑下方 M5 的 32 組配置，與修正前紀錄一致。

**電路 VSVO**　沿用[共用線性入口的整流器對照](#共用線性求解入口)，改傳架構範例的按需 ILU 實例。401 點輸出與直接法最大差 4.89×10⁻¹⁵ V，最大 KCL 殘差 5.20×10⁻¹² A。兩者均接受 BDF1 6 步、BDF2 134 步，拒絕 16 步。共求解 1,833 次，建立 953 次，沿用 880 次，FGMRES 2,497 輪，含拒步與取樣。

**PN 與 ILU**　按架構範例，每種策略建立新實例，`Junction(200, srh=True)` 各跑一次 `sweep`。每列均通過 13 個目標偏壓，最大無因次殘差 ≤ 1.09×10⁻¹⁵。建立少的策略不一定省迭代。此處只計操作數。

| 策略 | 建立 | 沿用 | FGMRES 輪數 | 最大總電流密度峰對峰差 (A/m²) |
| --- | ---: | ---: | ---: | ---: |
| 每次重建 | 115 | 0 | 383 | 2.96×10⁻¹² |
| 按需 60 輪 | 10 | 105 | 3,985 | 2.07×10⁻¹² |
| 按需 60 輪或係數變化超過 10% | 103 | 12 | 462 | 2.56×10⁻¹² |

**M5 與 Block Jacobi**　[重跑程式和差異調查](decisions/scientific/SDR-0011-m5-solvers.md#通量差與-csr-乘積的對照)。FP64、16 區，FGMRES 重新啟動長度 112、上限 128、相對容差 10⁻⁸。兩種順序只交換第 2、3 步，α = 0、0.001、0.01、0.5、0.501、0.51。每格的兩數分別為原順序和換序，單數表示兩者相同。建立含初建，迭代含失敗嘗試。電位誤差取兩序所有通過點相對於全域前綴和解的最大絕對差。

| 段數與乘積 | 策略 | 每序通過 | 建立次數 | FGMRES 輪數 | 電位誤差 (V) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4,096 CSR | 每次重建 | 6/6 | 6 | 204 | 7.15×10⁻¹² |
| 4,096 CSR | 固定 | 6/6 | 1 | 342 | 6.77×10⁻¹¹ |
| 4,096 CSR | 按需 60 | 6/6 | 2 | 276 | 4.20×10⁻¹¹ |
| 4,096 CSR | 按需 60 或 10% | 6/6 | 2 | 245 | 2.07×10⁻¹¹ |
| 65,536 通量差 | 每次重建 | 6/6 | 6 | 219 | 1.77×10⁻¹⁰ |
| 65,536 通量差 | 固定 | 6/6 | 1 | 421 | 2.49×10⁻¹⁰ |
| 65,536 通量差 | 按需 60 | 6/6 | 2 | 323 | 2.49×10⁻¹⁰ |
| 65,536 通量差 | 按需 50 | 6/6 | 2／3 | 277／311 | 2.49×10⁻¹⁰ |
| 65,536 CSR | 每次重建 | 6/6 | 6 | 358 | 7.75×10⁻¹⁰ |
| 65,536 CSR | 固定 | **3/6** | 1 | 606 | 7.01×10⁻¹⁰ |
| 65,536 CSR | 按需 60，加 10% 也相同 | 6/6 | 5 | 385／386 | 7.75×10⁻¹⁰ |
| 65,536 CSR | 按需 128 | 6/6 | 2 | 590 | 7.01×10⁻¹⁰ |
| 65,536 CSR | 按需 128 或 10% | 6/6 | 2 | 462 | 7.01×10⁻¹⁰ |

65,536 段通量差的輪數與[原獨立實驗](#m5-分區預條件器重用)相同。每個成功解額外做一次驗算乘積。CSR 固定重用在兩序的最後三點都未達標，拒收結果，按需 128 則在第 4 步失敗後重建重試成功。加入 10% 變化判準可提前重建，省下失敗的 128 輪。各配置通過點的全域電荷不平衡絕對值 ≤ 8.12×10⁻⁹ C/m²。這次僅驗 CPU，未測新管理器在 GPU 上的效能。

## 共用線性求解入口

**2026-12-26 · `device-solver@bca2133` 後續**　Python 的一維 Poisson、PN、二維靜電與電路改用 [`assembly.solve_linear`](../assembly/linear.py)。[使用範例](ARCHITECTURE.md#共用線性求解與時間積分)及[約定](decisions/technical/TDR-0002-math.md#共用線性求解入口)。預設保留 CPU 稀疏直接法。尚未共用時間積分或切換 GUI 求解選項。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_linear -v
python3 -B -W error -m unittest discover -q
python3 -B -W error -m tests.pn_convergence
```

- 新增 8 項，含不顯式組裝矩陣的四節點 Poisson、錯誤解保護、FGMRES 搭配 ILU 的 PN 掃描、矩形及三角形電極電荷與 RC 自適應步進。全套 244 項通過，無失敗或跳過。另以預設直接法跑 PN 整合驗收，SRH 開關各 3 種網格、合計 78 個偏壓目標點通過。沿線總電流密度峰對峰差最大 1.4069×10⁻¹¹ A/m²。
- 另以 [半波整流器](../examples/rectifier.py) 含電容的同一電路，在 `Circuit` 傳入範例的 `iterative`，與 `examples.vsvo.rectifier_run(1e-4, cycles=2)` 比較。401 個取樣點、間隔 100 µs，VSVO 的 `rtol=1e-4`、`atol_v=1e-5`、`max_step=1/1200` s。兩者接受 BDF1 共 6 步、BDF2 共 134 步，拒絕 16 步，線性求解各 1,833 次。輸出電壓最大差 5.77×10⁻¹⁵ V，迭代法最大 KCL 殘差 5.19×10⁻¹² A。這是 CPU 數值對照，未測加速比。

## M5 分區預條件器重用

**2026-12-26 · device-solver**　從 `c1fd805` 新增[可獨立執行的筆記本及命令列](../README.md#一維-fgmres-與預條件器重用)。比較相同線性系統由 FGMRES 套用每次重建、固定重用與按需更新的 Block Jacobi。完整求解不使用參考解作初值。原有 GUI、PN 與前綴和求解路徑未改。[SDR-0011](decisions/scientific/SDR-0011-m5-solvers.md#分區預條件器的重用實驗)記錄操作數與驗收條件。

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.test_poisson_krylov tests.test_poisson_reuse tests.test_m5_notebook -q
python3 -B -W error -m examples.poisson_reuse --edges 65536 --width 4096 --threshold 60 --gpu required --out m5-reuse.json
python3 -B -W error -m examples.poisson_reuse --edges 65536 --width 4096 --threshold 50 --gpu off --out early.json
```

本機全套 236 項通過，含第二條的 18 項，無失敗或跳過。另以 nbformat 驗證並用 nbclient 執行筆記本，CPU 合計 18 個目標點通過。本機缺少 NVIDIA 裝置和 CuPy，第三條的 CPU 報告可用，狀態碼 2。門檻 50 的比較另以相同機器跑 CPU。區寬對照見 README。修改內嵌程式後以 `python3 -B -m examples.sync_m5_notebook` 同步兩份筆記本。

**Colab 實機驗收 · `bca2133`**　負責人回傳的 `m5-reuse.json` 與第三條配置一致。七份內嵌原始碼與倉庫相符，指紋前綴 `c04254f420e4`。Tesla T4 的 `gpu.status` 為 `verified`。逐筆核對 Colab CPU 和 CUDA 各 18 次求解，均一次通過。另在本機 CPU 重跑兩種順序、兩個門檻、三種策略，共 72 次求解均通過。原順序門檻 60 的每步工作量與兩個 Colab 後端一致。見 [SDR-0011 誤差及順序對照](decisions/scientific/SDR-0011-m5-solvers.md#colab-t4-驗收與掃描順序)。

## M5 一維分區與 Ghost Cell

**2026-12-25 · 研究交接**　從 `device-solver@961c3a3` 接續，補充 [SDR-0011](decisions/scientific/SDR-0011-m5-solvers.md) 的操作數、局部迭代與介面消去推導。只改文件。重跑下方單元測試 219 項通過，無失敗或跳過。未新增 GPU 實測。

**Proposed · 討論用編號**　以下為本輪提出的研究項目，順序與編號均待確認。正式里程碑仍為 M5。

| 暫編 | 研究題目 |
| --- | --- |
| M5.1–M5.3 | 一維 Poisson 操作成本、GPU 分區與 Ghost Cell、局部矩陣與 Block Jacobi |
| M5.4–M5.6 | Schur 補與 Cyclic Reduction、Krylov 預條件器、多重網格 |
| M5.7–M5.9 | 一維動態改網與守恆轉移、非線性 PN 求解對照、端點縮減與電路耦合 |

2026-12-24 · `device-solver@23fb1f0`　[操作](../README.md#一維-poisson-與-ghost-cell) · [區界歸屬](decisions/technical/TDR-0003-mesh.md#m5-一維分區實驗) · [守恆、數值誤差及 CPU 實測](decisions/scientific/SDR-0010-poisson-gpu.md)

基準 `3baff0f` 有 205 項單元測試。新增 14 項，分別核對前綴和與 M2、跨區殘差和 Jacobian、非均勻網格與材料跳變、尾區、單例及批次、GPU 不可用時的報告、筆記本內嵌原始碼。另有獨立的瀏覽器測試。

```sh
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.ghost_browser -q
python3 -B -W error -m unittest tests.test_poisson_scan tests.test_poisson_benchmark tests.test_m5_notebook -q
```

前兩條分別通過 219、2 項，無失敗或跳過。第三條是重跑新增項目的方式。瀏覽器使用 Playwright 和 Chromium。筆記本以 nbformat 驗證並用 nbclient 逐格執行，在 Jupyter 產生 CPU 報告與圖表，另在 Chromium 操作其內嵌圖解。若更新圖解、網格或實驗程式，執行 `python3 -B -m examples.sync_m5_notebook` 同步內嵌檔並清除輸出。

無實體 GPU，測試覆蓋了 `--gpu required` 保留 CPU 報告並回傳 2。離線以 NVIDIA NVRTC 12.9.86 編譯 `device/poisson_ghost.cu`，選項 `--fmad=false`、`-DGHOST=0` 或 `1`，目標 `compute_75`、`compute_80`、`compute_90`，六組皆產生 PTX。另在工作區用 C++ 分兩階段模擬載入與運算，30 組 CPU 索引檢查通過。未測裝置執行、硬體同步、效能與 Colab 下載。待在實體 GPU 以相同指紋回傳報告。

## M4 固定網格二維靜電工作台

2026-12-24 · `device-solver`　[操作](../README.md#二維靜電與-cad) · [設計](superpowers/specs/2026-12-24-m4-geometry-design.md) · [網格選擇及 GSS 對照](decisions/technical/TDR-0003-mesh.md#m4-的實體線段和跨網格物理) · [數值依據](decisions/scientific/SDR-0005-rectangular-poisson.md#m4-固定網格與局部電極)

以 `12e7dce` 的 195 項測試為基準。固定網格與物理 `2cb2003`、CAD 轉換與積分 `8daa22c`、工作台與實體邊鏈 `c1e42a9`、獨立審查後修正 `633bd6c`。回歸包含匯出對照實際求解請求、無效模型載入還原、復原幾何保留物性、輪廓切換以及單位換算的浮點端點。已定位的兩端點須精確對應。Python 直接按座標查詢時，若無精確頂點，只允許每個分量四個浮點間距內的唯一解。

```sh
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.test_plane tests.test_plane_api tests.plane_browser -q
python3 -B -W error -m unittest tests.region_domain_browser -q
python3 -B -W error -m tests.gui_browser
```

單元測試 205 項通過，其中新增核心 6 項、轉換器 4 項。第二條 19 項含重跑前述 10 項與新增瀏覽器 9 項。原繪圖頁 117 項通過，線寬修正後再單獨重跑 precise、reedit 的 9 項。原一維 Poisson 瀏覽器腳本通過。無失敗或跳過。瀏覽器測試使用 Playwright 與 Chromium。另從下載包解壓重跑 10 項，瀏覽器重現 15.625 nm 的中央一半電極。未做 GPU、動態改網、載子轉移、Mixed-Mode 或跨瀏覽器驗收。

## M4 設計階段的基準核對

2026-12-24 · `device-solver@2f6b2d6`　既有平板及鏡像法以 `python3 -B -W error -m unittest tests.test_parallel_plate tests.test_image_plane -q` 重跑 20 項通過，無失敗或跳過。另以有理數核對[正方形模板與長方形反例](decisions/scientific/SDR-0001-discretization.md#接縫模板與格心通量的適用範圍)。兩套各 512 種正方形排列通過線性場及面積檢查。將西側單中點模板伸長至寬高比 1∶4，單片對對邊的半餘切權重可變負。這輪只更新設計與研究紀錄，尚無 M4 通用求解器或 M5 加速結果。

## M3 一維矽 PN 接面

2026-12-24 · `device-solver@e148c80`　[操作與匯出](../README.md#一維矽-pn-接面) · [方程與收斂判定](decisions/scientific/SDR-0002-pn.md#一維矽接面基準) · [計畫](superpowers/plans/2026-12-24-pn.md)

4 µm 矽，左 P 右 N，摻雜各 10²¹ m⁻³，300 K。理想中性接觸下，零偏內建電位為 `2 VT asinh(10²¹/(2 nᵢ))`，數值解與解析值 0.5952642933 V 相符至 10⁻⁹ V。平衡時電子、電洞電流及淨復合率為零，np/nᵢ² 在 1 ± 5×10⁻¹⁵ 內。局部通量和全域 Jacobian 用中心差分核對，三組內點方程各自的方向導數相對誤差小於 10⁻⁵。

從 0 V 往兩側每隔 0.05 V 取點，右端接地。下表電流密度向右為正。每列的最大差指該次 13 個偏壓中，總電流密度沿接面全長的最大峰對峰差值。

| SRH | 段數 | J(−0.2 V) (A/m²) | J(+0.4 V) (A/m²) | 最大差 (A/m²) |
| --- | ---: | ---: | ---: | ---: |
| 關 | 200 | −5.7994673×10⁻⁵ | 234.176337 | 3.18×10⁻¹² |
| 關 | 400 | −5.7987225×10⁻⁵ | 234.150530 | 5.46×10⁻¹² |
| 關 | 800 | −5.7985363×10⁻⁵ | 234.144077 | 1.41×10⁻¹¹ |
| 開 | 200 | −2.5498564×10⁻⁴ | 234.676836 | 3.10×10⁻¹² |
| 開 | 400 | −2.5498470×10⁻⁴ | 234.651015 | 6.25×10⁻¹² |
| 開 | 800 | −2.5498447×10⁻⁴ | 234.644559 | 1.38×10⁻¹¹ |

78 個目標點全數收斂，無補點、失敗或跳過。最大無因次殘差 5.27×10⁻¹⁵ 以內，最大更新 1.93×10⁻⁹ 以內。以 800 段為分母，400 段的兩端偏壓電流密度相對差均小於 0.00322%，通過 10⁻⁷ A/m² 加細網格絕對值 2% 的驗收門檻。這項比較只檢查網格敏感度，尚未和實測元件比對。

在 200 段、−0.2 V，加入中能隙 SRH 後，接面附近淨產生使逆偏電流絕對值約為關閉時的 4.40 倍。同樣開啟 SRH，單獨把受體或施體濃度加倍，分別得到 −2.14653×10⁻⁴ 與 −2.33639×10⁻⁴ A/m²。兩側遷移率不同。四組非對稱掃描（兩側分別加倍，SRH 開／關）另計 52 個目標點，全部成功。

```sh
python3 -B -W error -m unittest discover -q
python3 -B -W error -m tests.pn_convergence
python3 -B -W error -m unittest tests.pn_browser
python3 -B -W error -m unittest tests.schematic_browser
python3 -B -W error -m unittest tests.circuit_browser
python3 -B -W error -m tests.gui_browser
```

依序通過 195 項自動測試、1 項[完整網格驗收](../tests/pn_convergence.py)、Chromium 的 2 項 PN、8 項電路圖及 1 項電路操作測試，以及 Poisson 瀏覽器腳本。無失敗或跳過。另查核桌面與窄螢幕。審查後補測切換頂點與邊中點時探針不累積位移、對稱接面中心的淨摻雜恰為零，以及大逆偏電流完整落在 SVG 圖內。此輪未跑其他獨立的二維繪圖瀏覽器套件。

## VSVO 自動步長與階數

2026-12-24 · `device-solver@e9a225b`　[操作](../README.md#試用-vsvo)與[誤差估計](decisions/scientific/SDR-0009-circuit.md#vsvo-誤差控制)。沿用下節的 50 Hz 半波整流與 47 µF 負載，模擬 200 ms，每 100 µs 輸出一次，內部步長上限 1/1200 s。電容電壓的絕對容差取 rtol/10 V。BDF1／2 欄只統計接受步。漣波取末週期，最大差取全部 2001 個輸出點與獨立 DOP853 解的比較。

| rtol | BDF1 | BDF2 | 拒步 | 最短接受步 (µs) | 漣波 (V) | 最大電壓差 (mV) | 最大二極體電流差 (µA) | 線性求解次數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10⁻⁴ | 35 | 537 | 81 | 18.736 | 0.8635964 | 3.70824 | 35.3846 | 8583 |
| 10⁻⁵ | 32 | 943 | 106 | 7.5557 | 0.8652839 | 0.870099 | 8.3729 | 9992 |
| 10⁻⁶ | 36 | 1836 | 139 | 3.9379 | 0.8657629 | 0.203847 | 1.9620 | 13193 |

最大 KCL 殘差 ≤ 5.96 × 10⁻¹² A。三組皆到達 833.33 µs 上限。標準容差共接受 975 步，其中 32 步是一階。初始工作點及額外取樣共用 5200 次線性求解。下節 100 µs 的固定 BDF2 用 5475 次就有相近的最大電壓差。密集取樣成本會影響結果，尚未量測牆鐘時間。

LC 沿用下節激發訊號，第一個週期末指定轉折點。每週期輸出 40 個間隔，內部上限 T/24，rtol = 10⁻⁵，絕對容差 10⁻⁶ V 與 10⁻⁸ A。十個自由週期後能量保留 99.952644%，相位落後 0.6618°。一階 4 步、二階 3205 步、拒步 5 次，步長 0.12141–1.1811 µs，線性求解 7337 次。

```sh
python3 -B -W error -m examples.vsvo
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.schematic_browser -q
python3 -B -W error -m unittest tests.circuit_browser -q
python3 -B -W error -m tests.gui_browser
```

單元測試 180 項、電路圖 Chromium 8 項、原電路範例 Chromium 1 項及 Poisson 瀏覽器驗收通過，無失敗或跳過。獨立審查的五個問題均已加入回歸。涵蓋 10 ns 充電、轉折後極近的取樣點、正弦整週期漏取樣、最小步長和累加捨入。另驗證 RC／RL 解析解、變步歷史回放、Newton 拒步成本、兩種輸出間隔共用相同試步，以及 1440 和 390 px 的連動探針。未重測二維繪圖與靜電原型、實體手機及其他瀏覽器。

## 四種暫態積分法

2026-12-24 · `device-solver@fa9cc88`　[操作](../README.md#選擇暫態積分法)與[數值假設](decisions/scientific/SDR-0009-circuit.md#積分法比較)。RC 用 1 kΩ、1 µF，電源在 1 ms 線性上升至 1 V，40 步比較末值與 exp(−1) V。理想 LC 用 1 mH、1 µF，每週期 40 步，先激發一週期，再觀察十個自由週期的能量比與相位落後。半波整流沿用下節的 47 µF 電路，100 µs 步長，共十週期。漣波及導通峰值取末週期，最大電壓差取全部 2001 個輸出點與獨立降維 ODE 參考解的絕對差。

| 方法 | RC 末值誤差 (mV) | LC 能量保留 (%) | 相位落後 (°) | 整流漣波 (V) | 峰值 (mA) | 整流最大電壓差 (mV) | 整流線性求解次數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BE | 4.551183 | 0.005831 | 29.178 | 0.862975 | 15.5480 | 18.504286 | 5483 |
| 梯形法 | 0.019162 | 100.000000 | 7.375 | 0.865510 | 15.6217 | 0.236937 | 5475 |
| BDF2 | 0.097394 | 89.113343 | 28.669 | 0.864617 | 15.6223 | 0.909940 | 5475 |
| SDIRK2 | 0.009320 | 99.821699 | 3.585 | 0.865803 | 15.6215 | 0.039353 | 10495 |

線性求解次數含初始 DC、各階段與收斂檢查。RC 單階段 81 次、SDIRK2 161 次。LC 單階段 881 次、SDIRK2 1761 次。整流步長減半至 50 µs 時，最大電壓差依表序為 9.293、0.0607、0.2386、0.0109 mV。比較等輸出步長和等成本時結論可能不同。本例的梯形法在 50 µs 用了 10520 次線性求解。以上為數值驗證，不含元件模型對量測的偏差。

```sh
python3 -B -W error -m examples.transient_methods
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.schematic_browser -q
python3 -B -W error -m unittest tests.circuit_browser -q
python3 -B -W error -m tests.gui_browser
```

獨立審查後補測受理想源約束的梯形起步和超大時間尺度下的 BDF2 權重。163 項單元測試、7 項編輯器瀏覽器測試、1 項舊版電路報告測試與 Poisson 操作驗收均通過，無跳過。未重跑二維原型的獨立瀏覽器測試。舊 JSON 預設 BE，未啟用自動步長、切換階數或拒步重算。

## 半波整流與電路圖編輯器

2026-12-24 · `device-solver@cfb559a`　[電路圖與子電路](decisions/technical/TDR-0005-gui.md#電路圖與子電路)可在本機服務的 `/circuit` 操作。使用 [5 V 峰值、50 Hz 半波整流](decisions/scientific/SDR-0009-circuit.md#正弦半波整流與濾波)。第 6 週期與前一週期的最大輸出差約 3.19 mV（50 µs 步長），因此延長到 10 週期。下表為末週期的取樣值。峰值指二極體電流，漣波指負載電壓峰對峰。

| 濾波 | 步長 (µs) | 漣波 (V) | 峰值 (mA) | 與上週期最大差 (V) |
| --- | ---: | ---: | ---: | ---: |
| 無 | 50 | 4.0256892 | 4.0256892 | 3.131 × 10⁻¹⁴ |
| 47 µF | 200 | 0.8594378 | 15.4753287 | 8.015 × 10⁻⁶ |
| 47 µF | 100 | 0.8629746 | 15.5479791 | 7.379 × 10⁻⁶ |
| 47 µF | 50 | 0.8645135 | 15.5889718 | 7.067 × 10⁻⁶ |
| 47 µF | 25 | 0.8653483 | 15.6071328 | 6.916 × 10⁻⁶ |

最細兩次的漣波相差約 0.835 mV，峰值相差約 18.2 µA。各組最大 KCL 殘差低於 5.5 pA，末週期電荷收支誤差低於 1.4 × 10⁻¹⁵ C。這是電路數值比較，未校準真實二極體。

```sh
python3 -B -W error -m examples.rectifier
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.schematic_browser -q
python3 -B -W error -m unittest tests.circuit_browser -q
python3 -B -W error -m tests.gui_browser
```

152 項單元測試、6 項[編輯器瀏覽器測試](../tests/schematic_browser.py)、1 項舊版電路報告測試與 Poisson 操作腳本皆通過，無跳過。獨立審查後補測未接元件的孤立導線、內部節點隔離、識別碼衝突、編輯即清除舊結果、無效數值禁止執行和過粗步長下的顯示範圍。未跑二維繪圖與靜電原型的獨立瀏覽器套件。

## 獨立電路的 DC 與暫態

2026-12-24 · `device-solver`　[獨立 MNA](decisions/technical/TDR-0006-circuit.md) 初版 `8ec2a36`、審查修正 `9cdff9f`、[實驗報告](../examples/circuit_demo.py) `3f3d474`。電源 1 V 串接 1 kΩ 與[簡化二極體](decisions/scientific/SDR-0009-circuit.md)時，接面電位 0.516928208 V、電流 0.483071792 mA。下表比較 8 ms 脈衝算例，KCL 欄為兩個暫態案例所有非接地節點的最大絕對殘差。

| 步長 (µs) | RC 在 1 ms 的電壓 (V) | RC 最大絕對誤差 (mV) | 並聯二極體的峰值 (V) | KCL (A) |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 0.598122428 | 33.998131 | 0.516928208 | 1.072 × 10⁻¹² |
| 50 | 0.623110517 | 9.010042 | 0.516928208 | 8.891 × 10⁻¹³ |
| 10 | 0.630288788 | 1.831771 | 0.516928208 | 1.052 × 10⁻¹² |

```sh
python3 -B -W error -m unittest discover -q
python3 -B -W error -m unittest tests.circuit_browser -v
python3 -B -W error -m examples.circuit_demo --report ../Circuit-Lab.html
```

- 141 項單元測試（含 [17 項電路](../tests/test_circuit.py)與 [1 項算例](../tests/test_circuit_demo.py)）及另跑的 [1 項瀏覽器測試](../tests/circuit_browser.py)全部通過，無跳過。雲端 Chromium 禁用 file 導覽，改以 Playwright 離線載入輸出檔內容，檢查探針、步長切換、CSV 及手機寬度。另執行 [README 範例](../README.md#電路-dc-與暫態)。
- 獨立審查後補測深逆偏電流抵消、無有限解、電壓源閉環、微小充電量與 NumPy 迭代上限。另用 0.5 pA 驅動 1 GΩ 並聯 100 pF，10 µs 分 1,000 步，末值 49.9975 nV。
- 本次未跑既有繪圖與靜電實驗室的獨立瀏覽器套件，未接入端點草案。下節為先前的介面討論紀錄。

## 端點模型介面的前置核對

2026-12-24 · `device-solver@e180df0`　[優先順序及第一版能力](decisions/technical/TDR-0001-architecture.md#優先建立端點模型介面)已確認。[設計草案](superpowers/specs/2026-12-24-terminal-model-design.md)待 `compact-ml` 審閱，暫緩實作。現有組裝器以 `python3 -B -W error -m unittest tests.test_assembly tests.test_assembly_ad -v` 重跑 12 項，全部通過。`8c41ebd` 以 `python3 -B -W error -m unittest discover -q` 跑完 123 項，全部通過，已包含上述 12 項。尚無端點 API 或電路求解測試。

另在記憶體手動送入一個非對稱的四端區塊，供兩個分支核對列欄。依 (G,D,S,B) 順序取 V = (1,0.2,0,0) V。令 Iᴅ = 2 mS × (Vɢ − Vₛ) + 0.5 mS × (Vᴅ − Vₛ)，Iₛ = −Iᴅ，閘極與基體電流為零。這是線性受控源算例，未模擬 MOSFET。

以 `Assembly(4).add_block` 的列欄各取 0 至 3，汲極列填 (2,0.5,−2.5,0) mS，源極列反號，其餘為零。組裝後 I = (0,2.1,−2.1,0) mA，總和 0 A。各端電位一起增加 1 V 時電流不變。逐欄以 ±10⁻⁶ V 做中心差分，與組裝矩陣最大差 4.64 × 10⁻¹⁴ S 以內，轉置後約 2 × 10⁻³ S。此案例能檢出只用對稱電阻矩陣容易漏掉的轉置。

## 二維繪圖與靜電算例的收尾驗證

2026-12-23　在 `work@da9525c` 核對從 `69ff7e5` 接續的繪圖、網格匯出、平板與鏡像法算例。收尾僅整理文件。正式 GUI、M2 與 M3 進度不變。[窄間隙](decisions/technical/TDR-0003-mesh.md#窄間隙備忘)維持暫緩。

| 在倉庫根目錄執行 | 本次結果 |
| --- | --- |
| `python3 -B -W error -m unittest discover` | 123 項通過 |
| `python3 -B -m unittest tests.region_domain_browser` | 117 項中首次 109 項通過。7 項載入頁面、1 項點選「邊界條件」超過 3 秒。單獨重跑這 8 項全數通過 |
| `python3 -B -m unittest tests.function_editor_browser` | 5 項通過 |
| `python3 -B -W error -m unittest -v tests.image_lab_browser` | 10 項中首次 9 項通過。橘點位置測試等候頁面就緒超過 15 秒。單獨重跑整套 10 項全數通過 |
| `python3 -B -m tests.gui_browser` | 正式一維 Poisson 操作流程通過 |

四套 unittest 共 255 項。首次執行時兩套二維瀏覽器測試有重疊，合計 9 項逾時。分開複驗後，255 項均有通過紀錄，無未解決的失敗、錯誤或跳過。未修改逾時設定。正式 GUI 操作另計。瀏覽器僅驗 Chromium，未測實體手機。

數值複核沿用[雙層平板](#雙層平板的二維驗證)和[圓周比較](#固定網格的圓周比較)的參數。`python3 -B -W error -m examples.parallel_plate` 在 +20 μC/m² 得介面電位 0.856037 V，最大電位誤差 4.88 × 10⁻¹⁵ V。`python3 -B -W error -m examples.image_plane --circle` 的四對結果與下表相符。`python3 -B -W error -m examples.poisson_1d` 的三路正弦解末次收斂階均為 2.002087。

## 雙圓導線與偏心電纜

**獨立試算 · 2026-12-26 · `device-solver@550a6ca`**　用 [M4 固定網格靜電核心](../device/plane.py)解兩種圓形電極配置。下表使用 7.8125 µm 核心格距、半徑 0.25 mm 的導線、εᵣ = 2.25、1 V 電位差。雙線中心距 D，方形外框半寬 32 mm。電纜屏蔽內半徑 1 mm，圓心偏移 e。詳見[模型、解析式及限制](decisions/scientific/SDR-0005-rectangular-poisson.md#雙圓導線與偏心電纜)。

| 剖面 | 階梯 C′（pF/m） | 交點 C′（pF/m） | 解析 C′（pF/m） | 交點 C′ 偏差 | 交點間隙 Eₓ（V/mm） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 雙線 D = 1 mm | 47.00947 | 47.51295 | 47.52359 | −0.0224% | 1.75378 |
| 同心 e = 0 | 89.35059 | 90.29117 | 90.29333 | −0.0024% | 1.15421 |
| 偏心 e = 0.5 mm | 115.43790 | 117.33892 | 117.34258 | −0.0031% | 3.84285 |
| 偏心 e = 0.625 mm | 150.99988 | 155.08887 | 155.09518 | −0.0041% | 7.85587 |

**邊界與格距分開測**　雙線 D = 1 mm、格距 15.625 µm，外框半寬依次取 2、4、8、16、32、64 mm，交點電容相對無界解偏差依序為 −5.5867%、−1.4990%、−0.3852%、−0.1004%、−0.0288%、−0.0108%。外框半寬 64 mm 時階梯法仍偏低 2.2392%。固定半寬 32 mm，交點法從 15.625 加密至 7.8125 µm，偏差僅從 −0.0288% 變為 −0.0224%。此例須同查外框與導體幾何。

**驗證**　十種幾何 × 四級格距 × 兩種圓周處理，另加五種外框 × 兩種處理，共 90 組。最細格距下的十種交點案例，電容及間隙中點場相對解析解的絕對偏差均小於 0.05%。全部算例的兩極電荷和除以正極電荷，絕對值最大 6.82×10⁻¹¹。高斯面與反應電荷的相對差 ≤ 1.30×10⁻¹⁴，能量與反應電荷所得電容的相對差 ≤ 3.41×10⁻¹¹。重跑 `python3 -B -W error -m unittest discover -q`，295 項通過，無失敗或跳過。

**重跑**　試算腳本和原始場值收於工作區的 `Cable-Lab.zip`，未併入正式求解器。解壓後可直接以 `python3 -B -W error verify.py` 重算各項檢查，再以 `python3 -B build.py` 重建互動報告。將 `PYTHONPATH` 指向本倉庫根目錄後，執行 `python3 -B rerun.py` 可從方程重新試算。離線頁面查閱預先計算的電位圖及誤差表。

## 固定網格的圓周比較

2026-12-23　從 `work@4855665` 接手。`664bd6a` 在 [Python 算例](../examples/image_plane.py)和[單檔實驗室](../prototypes/Device-Lab-image-lab.html)加入[圓周交點對照](decisions/scientific/SDR-0005-rectangular-poisson.md#圓周交點對照)。同一對解共用所有頂點、自由度和外框，僅修正跨圓周格邊的電極距離。[二維加密的三種依據](decisions/technical/TDR-0003-mesh.md#二維加密的三種依據)列為研究方向。正式網格、CAD、四元樹與 GPU 均未變動。

執行 `python3 -B -W error -m examples.image_plane --circle`，或依[操作步驟](../README.md#在瀏覽器親手做實驗)另跑「圓周比較」。[畫面](figures/circle-comparison.png)中橘點標出套用電極電位的位置。8 × 4 μm，三側解析電位，底邊接地，V₀ = 1 V、εᵣ = 3.9。基準 C′ = 197.491657 pF/m，Eᵧ(0, 0.25 μm) = −1.94184368 V/μm。每欄為**階梯 → 交點**，百分比以（數值解 − 解析值）／解析值計算。

| 格距 (nm) | 圓外最大電位誤差 (mV) | 每米電容偏差 (%) | 間隙場偏差 (%) |
| ---: | ---: | ---: | ---: |
| 250 | 154.4724 → 6.3476 | −8.8464 → −0.2793 | +2.9949 → +2.9949 |
| 125 | 114.1011 → 2.2323 | −6.0273 → −0.0718 | −3.9054 → +0.7326 |
| 62.5 | 81.1241 → 0.7604 | −4.6624 → −0.0201 | −5.3794 → +0.1679 |
| 31.25 | 48.8315 → 0.2503 | −2.2703 → −0.0055 | −3.5890 → +0.0385 |

62.5 nm 時，交點解的最大電位誤差約為階梯解的 1/107。250 nm 時，中心差分取用兩個固定電位，兩解的間隙場同為 −2 V/μm。這組圓心與格線對齊，尚未測偏移圓心或一般曲面。

- `python3 -B -W error -m unittest discover` 通過 123 項。含[局部方程、矩形高斯面、基準保持及命令列](../tests/test_image_plane.py)。四對圓柱解最大電荷不平衡 6.10 × 10⁻²³ C/m，最大自由列殘差 3.11 × 10⁻²⁵ C/m 以內。獨立審查另解直線與圓的二次式重算通量，與反應電荷最大差小於 1.77 × 10⁻²³ C/m。審查後 `bec2dfd` 移除不使用的線電荷求解，計數確認 `--circle` 只呼叫 8 次 `spsolve`。
- `python3 -B -W error -m unittest -v tests.image_lab_browser` 通過 10 項。[離線 Chromium](../tests/image_lab_browser.py)核對原 28 次求解和 4 個交點解。對 Python 全域基準，逐格電位與圓外最大電位誤差的差值各在 10⁻⁹ V 內，間隙場在 10⁻⁸ V/μm 內，電荷在 10⁻⁶ pC/m 內。另查橘點位置、第二次求解中止時保留前一筆、成對匯出、切換與回看、共用色階、360 px 寬度。另在 5 V、εᵣ = 20 試遍 8 種格距，通過電荷收支與殘差檢查。
- 上述 133 項零失敗、錯誤或跳過。另以 `python3 -B -W error -m examples.image_plane --report image-plane.html` 與 `python3 -B -m tests.image_plane_browser image-plane.html` 重建並驗證舊報告的 28 次求解、圖表及四種視窗寬度。審查修正前後重建的報告逐位元組一致。未重跑未修改的 CAD 與函數編輯器瀏覽器套件，未驗實體手機或其他瀏覽器。

## 單檔靜電實驗室

2026-12-23　從 `work@adeeb6b` 接手。`443b421` 新增[離線 HTML](../prototypes/Device-Lab-image-lab.html)和[瀏覽器測試](../tests/image_lab_browser.py)。瀏覽器使用[對稱半域與迭代求解](decisions/scientific/SDR-0005-rectangular-poisson.md#瀏覽器半域對照)，不載入預先求解的資料。原有 Python 基準與 CAD 均保持原樣。見[操作說明](../README.md#在瀏覽器親手做實驗)、[實際畫面](figures/image-lab.png)與[操作流程的取捨](decisions/technical/TDR-0005-gui.md#單檔靜電實驗室)。

- 在根目錄執行 `python3 -B -W error -m unittest -v tests.image_lab_browser`，使用離線 Chromium、Playwright、NumPy 和 SciPy。逐一核對[原始 28 次求解](#鏡像法的兩組對照)。半域全體頂點電位與圓外最大電位誤差各在 10⁻⁹ V 內，間隙場差在 10⁻⁸ V/μm 內，電荷差在 10⁻⁶ pC/m 內。10R 圓柱的解析邊界和接地結果分別為 193.20493 與 198.92230 pF/m。
- 另驗 13R、電壓與介電常數縮放、源點奇異提示、讀取格點、手動與整組求解、停止、回看、CSV、輸入保護與窄畫面。原先 50 nm 格距時，(0.45, 1.85) μm 在圓周上卻算得 0.982736 V，改用整數格數判圓並補測，恢復 1 V。獨立審查後補驗取消第一筆與更正輸入時的提示狀態。
- 本輪執行上述 7 項、`python3 -B -W error -m unittest discover` 120 項及 `python3 -B -m unittest tests.function_editor_browser` 5 項，共 132 項通過，零失敗、錯誤或跳過。另驗 `python3 -B -m tests.gui_browser` 和 `python3 -B -m tests.image_plane_browser /workspace/Device-Lab-image-plane.html`。未重跑未修改的 CAD 瀏覽器套件，未驗實體手機或其他瀏覽器。

## 鏡像法的兩組對照

2026-12-23　從 `work@9955a32` 接手。`eda1a39` 在[平板](../examples/parallel_plate.py)和[鏡像法](../examples/image_plane.py)兩個 CPU 算例間共用[矩形 Box 組裝](../examples/_box.py)。`73e1747` 補強報告。新算例自行建網，限定[均勻介質與平移對稱剖面](decisions/scientific/SDR-0005-rectangular-poisson.md#鏡像法與有限畫布)。未變更 CAD 匯入契約、正式 GUI、M2 或 M3。

在根目錄執行下列指令。見[操作](../README.md#用鏡像法檢查畫布大小)與[實際畫面](figures/image-plane.png)。線電荷 λ = 197.491657 pC/m，另以圓柱 1 V 驗證每米電容，解析值 197.491657 pF/m。兩者在間隙中央的解析場均為 −1.94184368 V/μm。

```sh
python3 -B -W error -m unittest -v tests.test_image_plane tests.test_parallel_plate
python3 -B -W error -m examples.image_plane --report image-plane.html
python3 -B -m tests.image_plane_browser image-plane.html
```

**固定 8 × 4 μm，三側套用解析電位，底部接地。** 電位誤差取圓周及圓外的最大絕對值。

| 格距 (nm) | 線電荷誤差 (mV) | 圓柱誤差 (mV) | 線電荷 Eᵧ (V/μm) | 圓柱 Eᵧ (V/μm) | 圓柱電容偏差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 22.2123 | 154.4724 | −2.044425 | −2.000000 | −8.8464% |
| 125 | 5.0981 | 114.1011 | −1.964025 | −1.866006 | −6.0273% |
| 62.5 | 1.0965 | 81.1241 | −1.947050 | −1.837384 | −4.6624% |
| 31.25 | 0.2657 | 48.8315 | −1.943129 | −1.872151 | −2.2703% |

圓柱的局部場誤差從 125 nm 到 62.5 nm 增大。獨立五點差分得到同一結果。診斷時保持相同自由格點，將階梯邊緣的 1 V 改為該格點的解析電位，兩組 Eᵧ 變成 −1.957707、−1.945932 V/μm。這是檢查幾何近似影響的輔助試算，原始圓柱仍採等電位。

**固定 6 × 3 μm 觀察窗內的 31.25 nm 格距，擴大求解域。** L 為半寬和高度，R = 0.75 μm。每個尺寸都在完全相同的網格計算接地與解析邊界兩組。外框影響以接地解減解析邊界解，除以無界解析值。

| L | 接地 C′ (pF/m) | 解析邊界 C′ (pF/m) | 接地電容總偏差 | 電容外框影響 | 線電荷 Eᵧ 外框影響 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5R | 220.21572 | 192.96599 | +11.5063% | +13.7979% | −5.774714% |
| 10R | 198.92230 | 193.20493 | +0.7244% | +2.8950% | −1.435545% |
| 20R | 194.63229 | 193.25607 | −1.4478% | +0.6969% | −0.358519% |
| 50R | 193.48810 | 193.27011 | −2.0272% | +0.1104% | −0.057358% |
| 100R | 193.32643 | 193.27200 | −2.1091% | +0.0276% | −0.014340% |

10R 時解析邊界下的電容偏差 −2.1706% 與接地影響 +2.8950% 部分抵消。20R 是這五組中第一個外框影響低於 1% 的尺寸。更換幾何、介質、觀測量或容差需重新檢查。28 次求解的最大電荷不平衡 7.42 × 10⁻²³ C/m，最大自由列殘差 6.20 × 10⁻²⁵ C/m。

- [單元測試](../tests/test_image_plane.py) 9 項涵蓋源點通量、反應電荷、邊界、近場格距和取樣、報告與錯誤處理。獨立審查以 Kronecker 組裝重算 28 組，電荷與 Eᵧ 最大差各為 4.47 × 10⁻¹¹ pC/m、3.50 × 10⁻¹³ V/μm。審查後修正不完整報告和偏差分解文字。
- [Chromium 驗收](../tests/image_plane_browser.py)在 320、390、768、1280 px 檢查電位圖、圓周位置、滑桿、兩種模型及邊界、表格與偏差，無外部請求。未測實體手機。
- `python3 -B -W error -m unittest discover` 120 項，`python3 -B -m unittest tests.region_domain_browser` 117 項，`python3 -B -m unittest tests.function_editor_browser` 5 項，共 242 項通過，零失敗、錯誤或跳過。另跑 `python3 -B -m tests.gui_browser`、`python3 -B -W error -m examples.poisson_1d` 和 `python3 -B -W error -m examples.parallel_plate` 均通過。三路正弦收斂階均為 2.002087，雙層平板介面電位 0.856037 V。

## 雙層平板的二維驗證

2026-12-23　從 `work@026dfe4` 接手。`dabcc2d` 的[獨立 CPU 算例](../examples/parallel_plate.py)讀取[二維原型](../prototypes/Device-Lab-regions.html)實際匯出的[矩形網格](../examples/parallel_plate.json)。[操作與重跑指令](../README.md#用雙層介電質平板驗證二維網格)可產生離線互動報告，見[實際畫面](figures/parallel-plate.png)。使用 [Box 法與解析解](decisions/scientific/SDR-0005-rectangular-poisson.md#雙層平板的介面電荷)驗證平板限定條件，未變更正式 M2、M3 或二維繪圖工具。

在 3 × 2 μm 畫布，以 y = 0 分出下層 SiO₂、上層 Si₃N₄，各厚 1 μm。下方 0 V、上方 1 V，法向 +y。執行 `python3 -B -W error -m examples.parallel_plate --report plate.html`，24 × 16 格共 425 頂點。表中 E 取介面兩側法向邊，誤差為所有頂點中的最大絕對差。

| σₛ（μC/m²） | 介面電位（V） | 下層 E（V/μm） | 上層 E（V/μm） | 電位誤差（V） |
| ---: | ---: | ---: | ---: | ---: |
| −20 | 0.459753 | −0.459753 | −0.540247 | 3.55 × 10⁻¹⁵ |
| 0 | 0.657895 | −0.657895 | −0.342105 | 4.11 × 10⁻¹⁵ |
| +20 | 0.856037 | −0.856037 | −0.143963 | 4.88 × 10⁻¹⁵ |

+20 μC/m² 時，最大法向場誤差 1.34 × 10⁻⁸ V/m，最大切向場 7.99 × 10⁻⁹ V/m，D₂ − D₁ 的最大誤差 3.83 × 10⁻¹⁹ C/m²。兩電極與介面電荷合計的絕對值 1.31 × 10⁻²⁴ C/m，最大內點殘差 1.03 × 10⁻²⁵ C/m。此算例預期分段線性，未驗證一般二維收斂階。

- `python3 -B -W error -m unittest -v tests.test_parallel_plate` 的 [8 項檢查](../tests/test_parallel_plate.py)涵蓋帶符號面電荷、雙軸耦合、端點半權重、無面電荷的 5 nm 薄層、非均勻格、旋轉與反向畫線、錯誤網格或單位及報告輸出。獨立審查發現薄層兩極同為 10 V 時產生 1.21 × 10⁻⁵ V/m 假電場，改以相對電位求解後為零。另修正布林端點驗證及旋轉後的報告格數。
- `python3 -B -m unittest -v tests.region_domain_browser -k test_plate_` 從畫線、填色、設電極與面電荷到匯出，核對整份 JSON、電荷與改變格距後的介面電位。另用 Chromium 驗證離線報告的三組切換、頂點讀值與電荷收支，320 至 1400 px 共 10 個視窗寬度無水平溢出。
- 完整執行 `python3 -B -m unittest -v tests.region_domain_browser` 和[其餘四條驗證指令](#一維函數編輯器原型)。二維瀏覽器 117 項、單元測試 111 項（含新增 8 項）、一維 v4 的 5 項共 233 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦範例三路收斂階均為 2.002087。

## 二維區域拖曳碰撞修正

2026-12-23　從 `work@b30a09e` 接手。[二維原型](../prototypes/Device-Lab-regions.html)與[測試](../tests/region_domain_browser.py)基準 `dad5101`。原先碰撞時套用拖曳前的快照，導致材料和跟隨源項一起跳回。改為檢查路徑，限制實際位移，仍可沿邊滑動。見[操作](../README.md#比較材料移動前後的源項)及[技術選擇](decisions/technical/TDR-0005-gui.md#拖曳時的區域接觸)。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_contact_` 重跑 7 項新增案例。

- 兩個半徑 2 μm 的圓，圓心 (4, 4)、(9, 4) μm。向右拖第一個到 (8, 4) 時，圓心與跟隨高斯中心都停在 (5, 4)，相對強度為 1。接著向上滑至 y = 5 μm，圓心距離仍為 4 μm，允差 10⁻¹⁰ μm。反向拖動、取消、完全受阻時保留重做、一次復原及跟隨的 x 下限都有檢查。
- 一次滑鼠事件把 1 μm 寬的實心矩形拖越 x = 4.003–4.008 μm 的直立薄層，左緣停在 3.003 μm，仍可上下移動。兩個 2 × 3 μm 的 CAD 填色矩形貼齊、滑動、分離後面積各為 6 μm²，0.7 V 標記隨原邊移動。手繪另外核對最後可用的取樣欄與整張區域編號圖。
- 獨立審查重現三種情況並修正。沿弧滑動跨過 45° 時維持原接觸方向。從覆畫形成的切口移出時，另一編號的阻擋線仍有效。x 起點為 100000 μm 時，接觸容差考慮浮點捨入，兩個相切的圓可再次拖開。
- 額外在 Chromium 模擬 390 px 寬的觸控拖曳，範例 A 停在 x = 5 μm。另在 64 倍下將 0.01 × 0.02 μm 的 A 拖向 x = 6.003–6.008 μm、長 8 μm 的 C。縮回全圖後建網，兩區面積分別為 0.0002、0.04 μm²，絕對誤差均小於 10⁻¹² μm²。未測實體觸控裝置。

重跑 `python3 -B -m unittest -v tests.region_domain_browser` 和[一維驗證四條指令](#一維函數編輯器原型)。二維 116 項、正式版 103 項、一維 v4 的 5 項共 224 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦範例解析偏導、DenseAD、SparseAD 收斂階均為 2.002087。

## 二維畫布縮放與平移

2026-12-23　從 `work@0259763` 接手。[二維原型](../prototypes/Device-Lab-regions.html)和[瀏覽器測試](../tests/region_domain_browser.py)基準 `c701530`。可在 CAD 兩次點選間縮放、平移，將範例集中到同一選單。見[手勢與 5 nm 操作](../README.md#放大畫布描繪細節)、[128 倍畫面](figures/canvas-zoom.png)和[技術選擇](decisions/technical/TDR-0005-gui.md#縮放與平移視野)。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_zoom_` 重跑新增 14 項測試。

- 在 12 × 8 μm 畫布以 64 倍畫矩形和填色。參考寬 0.09375 μm，厚 0.005 μm，預期面積 0.00046875 μm²，允差 0.000015 μm²。上邊指定 1.2 V，y = 4.008 μm，允差 0.00011 μm。縮回全圖，匯出的網格 JSON 內容相同。擦除下邊會撤回填色，上邊條件仍在。
- 滾輪保持指向座標，空白鍵拖曳與中鍵平移不增加筆跡，切換全圖不清空重做。測過負座標、自訂範圍、雙指手勢中途保留 CAD 起點，以及底圖、候選線、CAD 線和網格的對齊。以 1800 × 1200 px 的合成圖確認 32 倍下可分辨單像素黑線，自動提取仍用 900 px 寬的分析圖。
- 獨立審查後重現並修正三項問題。拖曳 5 nm 材料時維持幾何預覽。點過縮放按鈕後按空白鍵平移，不再重複觸發按鈕。在 0.001 μm 寬的畫布放大 256 倍，矩形寬度 3.90625 × 10⁻⁷ μm 不再捨入為零，允差 2 × 10⁻⁹ μm。此例只檢查座標運算。
- 另用 Chromium 在 320–1360 px 共 15 種視窗寬度，放大至 256 倍切換繪圖工具，未見水平溢出。在圖 12.21 的 3:1 畫布固定同一個整數螢幕像素，連續滾輪放大八次至 256 倍。該位置的反投影座標在各倍率相同，點選後讀值的最大軸向捨入差為 1.08 × 10⁻⁷ μm 以內。5 nm 範例在全圖、128 倍平移後、再回全圖匯出的三份 JSON 逐位元組相同。雙指操作為 Chromium 觸控模擬，尚未測實體觸控裝置和實測顯微剖面。

完整重跑 `python3 -B -m unittest -v tests.region_domain_browser` 和[一維驗證四條指令](#一維函數編輯器原型)。二維 109 項、正式版 103 項、一維 v4 的 5 項共 217 項通過，無失敗、錯誤或跳過。正式 GUI 通過。正弦範例的解析偏導、DenseAD、SparseAD 收斂階均為 2.002087。

## 剖面影像與自訂畫布

2026-12-23　由 `work@060d64f` 接手。[二維原型](../prototypes/Device-Lab-regions.html)可[設定畫布與擦除 CAD 邊](../README.md#自訂畫布與擦除-cad)，也能[從剖面影像提取線段](../README.md#從剖面影像提取界線)。見[技術選擇及限制](decisions/technical/TDR-0005-gui.md#剖面提取與畫布範圍)、[3:1 畫布](figures/section-domain.png)和[合成影像提取預覽](figures/section-trace.png)。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_section_` 重跑 [16 項新增測試](../tests/region_domain_browser.py)。瀏覽器直接載入 HTML，讀取影像期間也檢查沒有外部請求。

- 在 x = 0–6、y = −2–0 μm 上沿 y = −1 μm 畫線，填滿上半後面積 6 μm²。0 V 條件落在 y = −1 的格線，復原能回到舊畫布。另測縱向畫布、負 x、取樣建網、無效範圍及切換歷史。發現兩軸全負時，關閉加密會嘗試讀取空源項，已改以該軸下界限制加密區間。
- 獨立審查重現擦除孔洞一邊時外圈材料由 52 擴至 60 μm²。現會核對扣除孔洞後的面積，撤回受影響的填色，復原後仍為 52 μm²。另修正小數相加超過外框的捨入、不同尺度的端點吸附與數值顯示，以及大座標上緣的取樣。
- 用合成 PNG 檢查矩形提取、補接 T 形邊界、雜訊分層、模糊低反差、底圖透明疊合、空白與損壞檔、同批轉入去重、手動擦除與復原。6 × 2 μm 的三層圖中段面積 4.5 μm²，允差 0.18 μm²。T 形案例上方兩塊分開，左上面積 16 μm²，允差 0.5 μm²。這些容差只用於合成樣本。

額外核對未納入套件。以 Chromium 將 1800 × 1200 px 白底深色矩形（左上 300、300，寬 1200、高 600 px）分別編成 PNG、JPEG、WebP，後兩者品質 0.88。畫布 12 × 8 μm，使用預設提取參數、h = 0.5 μm、m = 1，三者填色建網後面積依序為 31.8612、31.8604、31.7572 μm²，參考值 32 μm²。另一張含雜訊的合成截面有 78 段候選線，將 m 降至 1 後得到 92 × 85 格。尚未用實際顯微照片驗證，未測實體手機。

另以 Python `Random(42)` 產生 60 張畫布。下界取 −20000 至 20000 的整數、寬高取 1001 至 10000 的整數，各除以 1000 換成 μm。矩形左下在畫布寬的 1/4、高的 1/3，寬為畫布一半、高為 1/3。取 h = 0.35 μm、m = 3，分別關閉加密及在畫布中心放 σ = 0.125 μm 的單位高斯、以矩形左邊為 x 下限。120 張網格皆保留四端的座標，對畫布面積 1/6 的最大絕對差約 3.28 × 10⁻¹² μm²。

在 `f2128e6` 的[原型與測試](../tests/region_domain_browser.py)執行 `python3 -B -m unittest -v tests.region_domain_browser` 以及[一維驗證四條指令](#一維函數編輯器原型)。二維 95 項、正式版 103 項、一維 v4 的 5 項共 203 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦範例解析偏導、DenseAD、SparseAD 收斂階均為 2.002087。另測 320 至 1360 px 的 15 種視窗寬度，未發現水平溢出。將合成矩形的一條提取線擦除、吸附兩端補回、重新填色後，1.25 V 的指定電位可對應到補線所在的格線。

## CAD 點選與邊界條件

2026-12-23　從 `work@a34b577` 接手，`b5c67af` 在[二維原型](../prototypes/Device-Lab-regions.html)加入[點選建圖與邊界標記](decisions/technical/TDR-0005-gui.md#cad-邊界與填色)、油漆桶按面填色和[依源項加密](decisions/technical/TDR-0003-mesh.md#幾何填色與源項加密)。見[操作](../README.md#沿著邊指定條件)與[實際截面](figures/cad-boundaries.png)。尚未把電位和面電荷組裝進二維方程。

執行 `python3 -B -m unittest -v tests.region_domain_browser -k test_cad_` 可重跑 [19 項 CAD 測試](../tests/region_domain_browser.py)。先確認舊版缺少點選與填色建網，再核對下列案例。

- 填色矩形改成 x = 6–11、y = 4.003–4.008 μm，面積保持 0.025 μm²，與手算值差小於 10⁻⁷ μm²。直接點放大圖也能填入主畫布取樣不到的 5 nm 薄層。交叉分隔線可分出 15 和 27 μm²。圓環半徑 1、3 μm，以 0.05 μm 最大間距建網，面積與 8π μm² 相差不超過 0.12 μm²。
- 高斯中心 x = 3.7、σ = 0.1 μm，保留 x = 3.6 μm 下限。中心右側格距 ≤ 0.025000001 μm，關閉熱圖前後匯出相同。只選 C 而引用 A 的空域不再引入多餘的格線。
- 上邊 0 V、左邊 −0.00015 C/m² 對應正確的格線、端點與單位。獨立審查後補驗條件隨圖形平移、重疊拒絕、圓角邊的索引、圓周交點的浮點誤差及數值建線。另重現填色矩形碰牆後跳回原位，重合處保留圖形邊的身分，修正後面積仍為 12 μm²。

執行 `python3 -B -m unittest -v tests.region_domain_browser` 及[一維驗證四條指令](#一維函數編輯器原型)。二維 79 項、正式版 103 項、一維 v4 的 5 項共 187 項通過，無失敗、錯誤或跳過。正式 GUI 通過，正弦例的解析偏導、DenseAD、SparseAD 收斂階皆為 2.002087。觸控只在 Chromium 模擬。

額外檢查未納入套件。以 (6, 4) μm 為圓心、半徑 3 μm，取 θ = kπ/1000（k = 0…999）產生直徑端點，座標捨入至 0.01 μm 再吸附。每次均分出兩個內部面，h = 0.5 μm、m = 5 皆可建網。兩面折線面積和與 9π μm² 的最大絕對差約 0.003125 μm²，此值未計格心分類誤差。另查 320 至 1360 px 的 15 種視窗寬度，10 種工具和邊界面板均無水平溢出。

## 二維實心材料網格

2026-12-23　由 `work@9e0d074` 接手，`4abd5b3` 在[二維原型](../prototypes/Device-Lab-regions.html)新增矩形網格、按區間放大、格心取樣與 JSON 匯出。見[操作範例](../README.md#檢查-5-nm-氧化層)、[實際截圖](figures/interface-mesh.png)與[演算法及限制](decisions/technical/TDR-0003-mesh.md#實心圖形與二維網格預覽)。只驗證幾何，未變更正式求解器。

以 `python3 -B -m unittest -v tests.region_domain_browser -k test_mesh_` 重跑 [15 項網格測試](../tests/region_domain_browser.py)。先重現 5 nm 層落在畫布兩排取樣之間時無法套用，改為保留尺寸。對 h = 1 μm、m = 2 和 h = 0.3 μm、m = 5，逐格核對 4.003 至 4.008 μm 內編號都是 C，格高與預期 2.5 或 1 nm 的差不超過 10⁻¹² μm。各區面積對[手算值](decisions/technical/TDR-0003-mesh.md#實心圖形與二維網格預覽)的絕對誤差小於 10⁻¹⁰ μm²。另驗直立薄層、同色區域、曲邊、超限、空白與匯出座標順序。

獨立審查重現三項問題。網格面板收起使拖曳中的畫布上移 179 px，移動遭拒後匯出持續停用，同區未取樣的薄層可能在貼牆後被另一區蓋住。已修正，測試確認拖曳不再改變畫布位置，取消時恢復網格，兩片材料平移後保持間距 8.003 μm、總面積 1.04 μm²。另修正微小圓形的判斷容差與貼牆後復原源項的捨入誤差。

完整執行 `python3 -B -m unittest -v tests.region_domain_browser` 及[一維驗證四條指令](#一維函數編輯器原型)。二維 60 項、正式版 103 項、一維 v4 的 5 項共 168 項通過，無失敗、錯誤或跳過。正式 GUI 檢查通過，Poisson 正弦範例解析、DenseAD、SparseAD 的收斂階皆為 2.002087。Chromium 直接載入 HTML 並模擬觸控，未驗實體手機。

額外檢查未納入測試套件。圖形參數與網格面板同時展開，10 種工具在 15 種視窗寬度（320 至 1360 px）無水平溢出。以 Python 隨機種子 42 產生 40 組各六個矩形，分別用整數 nm 切分覆畫面積作參考，對照 (h, m) = (1, 1)、(0.5, 3)、(0.22, 5)，h 單位 μm。120 張網格共 331,334 格，矩形邊界均保留，含空白各區面積最大絕對差約 1.54 × 10⁻¹² μm²。

## 圖形尺寸與貼邊操作

2026-12-23　從 `work@35a793f` 接手。[二維原型](../prototypes/Device-Lab-regions.html)在 `cffc450` 支援碰牆滑動、靠邊吸附與油漆桶貼邊填色。`7683afb` 新增五種圖形的數值建立與修改，封閉圖形可選實心。見[截面示例](figures/precision-geometry.png)、[操作設定](decisions/technical/TDR-0005-gui.md#圖形參數與畫布邊緣)與[求解域說明](decisions/scientific/SDR-0005-rectangular-poisson.md#畫布與求解域)。

以 `python3 -B -m unittest -v tests.region_domain_browser` 跑 Chromium。加上 `-k test_wall_` 可單跑貼邊的 5 項，`-k precise_` 驗證尺寸與薄層共 5 項。間距約 16.7 nm 的預覽對 5 nm 薄層會提示可能失真，沒有取樣點則拒絕套用。

獨立審查發現的 5 個問題先以 `-k reedit_` 重現，再於 `0077bc5` 修正並重跑通過。涵蓋貼牆後改位置被裁短、貼邊座標超界、分隔線移動造成填色換邊、輪廓加粗蓋住填色起點，以及縮小圖形後缺少同區重疊筆跡。

二維 46 項全數通過。重跑[一維驗證四條指令](#一維函數編輯器原型)，正式版 103 項與 v4 的 5 項均通過，共 154 項，無失敗、錯誤或跳過。正式 GUI 檢查通過，Poisson 正弦範例的解析、DenseAD、SparseAD 收斂階皆為 2.002087。另在圖形參數展開時檢查 10 種工具 × 13 種視窗寬度（320 至 1360 px），均無水平溢出。瀏覽器測試直接載入原型 HTML，觸控以 Chromium 模擬，尚未驗實體手機。

## 二維材料平移

2026-12-23　從 `work@0d561b7` 接手，依[設計](superpowers/specs/2026-12-23-region-motion-design.md)與[計畫](superpowers/plans/2026-12-23-region-motion.md)擴充[二維原型](../prototypes/Device-Lab-regions.html)。`5cb1ba2` 支援拖曳整區、即時預覽、越界與重疊保護。`fb4d09e` 加入「固定位置」與「跟隨區域」。[對照圖](figures/region-motion.png)取自兩次實際操作，見[座標與取值約定](decisions/scientific/SDR-0008-function-domains.md#整區平移的取樣基準)。

審查前分別以 `python3 -B -m unittest -v tests.region_domain_browser -k move_fixed` 和 `-k move_follow` 驗證。兩組各 4 項均在實作前失敗，實作後通過。涵蓋同色區分、孔洞、分離筆跡、觸控方向、預覽取消、參數修改與復原、切換引用、x 閉端點和畫布外中心。

獨立審查發現按下時就切換畫筆區域，會使放棄拖曳後的下一筆畫進同色的另一區。以 `-k aborted_drag` 重現 Esc 取消、重疊、越界、原地點按四種情形。`3cd6565` 改為移動成功才切換。重跑 `python3 -B -m unittest -v tests.region_domain_browser` 共 31 項及[一維驗證四條指令](#一維函數編輯器原型)，正式版 103 項、v4 的 5 項、GUI 操作及正弦收斂範例皆通過。無失敗、錯誤或跳過。

另以 Chromium 測試 10 種工具在 13 種視窗寬度（320 到 1360 px）均無水平溢出，未驗實體手機。在初始 A 上各自平移 (−0.3, 1)、(0.4, −1.1)、(0.1, 1.9)、(−1.9, 1.9) μm，兩種座標模式各跑不限 x 與初始 x ≥ 5 μm。以 0.1 μm 間距核對 121 × 81 × 4 × 2 × 2 共 156,816 個取樣點。和整數判斷圓內外及直接代入高斯式比較，未作用判定全部一致，最大相對誤差小於 10⁻¹²。這兩組額外檢查未納入自動測試。

## 二維繪圖工具

2026-12-23　從 `work@0f8eff2` 接手，在 `c2f7b94` 擴充[二維單檔原型](../prototypes/Device-Lab-regions.html)和[瀏覽器測試](../tests/region_domain_browser.py)。A–F 各區可指定材料並獨立引用。新增直線、曲線、矩形、圓角矩形、圓形、油漆桶、可調線寬、清空及對應的復原與重做。材料和繪製語義見 [TDR-0005](decisions/technical/TDR-0005-gui.md#二維繪圖工具與材料色票)。

獨立審查後以兩個失敗測試重現問題，在 `bba3aed` 修正。瀏覽器可能把畫布外的點按送給畫布，現在先檢查起點座標，避免油漆桶誤填另一側或清除重做紀錄。區域標籤依可用空間顯示，使用油漆桶時隱藏取樣標記，讓小圓內部保持可見。

執行 `python3 -B -m unittest -v tests.region_domain_browser` 共 22 項通過。涵蓋圖形預覽與取消、反向拖曳、內孔、缺口防漏、色票及復原、曲線預覽復原、線寬獨立調整、320 與 390 px 觸控模擬。重跑[一維驗證四條指令](#一維函數編輯器原型)，正式版 103 項、v4 的 5 項、GUI 操作及收斂範例皆通過。無失敗、錯誤或跳過。未驗實體手機。

額外在 Chromium 核對 9 種工具 × 8 種視窗寬度（320 至 1360 px）無水平溢出。以 0.05 μm 線寬及 25 組拖曳終點畫圓，填滿後圓心均屬於指定區域，外側取樣保持空白。[示意截圖](figures/region-tools.png)由滑鼠操作繪製，僅為幾何示例。畫布沿用 721 × 481 的取樣點，尚無解析幾何、儲存或物理求解。

## 手繪區域作為函數定義域

2026-12-23　依[設計](superpowers/specs/2026-12-23-region-domain-design.md)與[計畫](superpowers/plans/2026-12-23-region-domain.md)完成[獨立範例](../prototypes/Device-Lab-regions.html)及[測試](../tests/region_domain_browser.py)，基準 `ecab1ef`。區域編號和顏色分開，畫布用 721 × 481 個取樣點表示 12 × 8 μm，指標座標取至 0.01 μm。手繪與擦除會更新所選作用範圍。筆刷直徑為 1 μm，可復原最近 24 筆繪製。重整即重設。

用 `python3 -B -m unittest -v tests.region_domain_browser` 跑 Chromium，先確認缺頁時原 6 項失敗。另重現並修正窄面板公式溢出、點選 x = 5 μm 時浮點誤差排除閉端點的問題。審查前 8 項全數通過，含[同色區分與高斯值](decisions/scientific/SDR-0008-function-domains.md#手繪區域與公式條件)、孔洞、復原、重做、零值、條件交集、連續畫筆、參數與 390 px 觸控模擬。直接載入 HTML 內容，沒有外部請求。另重跑下節四條指令，結果不變。

獨立審查 `f2f710f` 後，`441e7cf` 修正兩個有失敗測試可重現的問題。筆跡移出畫布再移入時，沿實際路徑裁切以免在邊緣留下多餘材料。方向鍵每次只改動指定軸 0.10 μm，另一軸保留至 0.01 μm，以免跨過 x 下限。修正後二維 10 項、v4 的 5 項、正式版 103 項均通過，無失敗、錯誤或跳過。正式 GUI 及 Poisson 正弦範例也通過。

另以預設兩圓及高斯公式在 12 × 8 μm 畫布每隔 0.25 μm 含端點取樣，三種區域選擇各跑不限 x 與 x ≥ 5 μm，49 × 33 × 3 × 2 共 9,702 筆。未作用判定皆一致，有效值相對誤差不超過 10⁻¹²。另查振幅 0 的像素與模擬觸控三個非整數座標，這些額外檢查未納入自動測試。

預覽採無因次相對強度，只提供可調高斯與 x 下限，尚無任意二維公式、物理積分或二維求解。未驗實體手機。雲端 Chromium 的 `file://` 受到管理政策限制。

## 一維函數編輯器原型

2026-12-23　從 `work@f815e7b` 接手，在 `e287ddc` 保存[單檔原型 v4](../prototypes/Device-Lab-v4.html)與[獨立檢查](../tests/function_editor_browser.py)。可編輯多條函數、求和、連乘、區間、參數和引用關係。技術範圍見 [TDR-0005](decisions/technical/TDR-0005-gui.md#函數編輯與二維材料)，定義域與手算基準見 [SDR-0008](decisions/scientific/SDR-0008-function-domains.md)。

在倉庫根目錄重跑。兩個瀏覽器流程需要 Playwright 和 Chromium，本次使用 Playwright 1.62.0、Chromium 156。四條命令均退出 0。

| 指令 | 結果 |
| --- | --- |
| `python3 -B -m unittest -v tests.function_editor_browser` | 5 項通過，無失敗、錯誤或跳過。核對區間比較、缺值與零、共用端點及平移、按鍵與滑桿、窄螢幕引用與刪除保護。載入過程無網路請求 |
| `python3 -B -W error -m unittest discover -v` | 正式版 103 項通過，無失敗、錯誤或跳過。上述 5 項另跑 |
| `python3 -B -m tests.gui_browser` | 正式版 Chromium 操作流程通過，含網格預覽、著色、求解、JSON 和 CSV |
| `python3 -B -W error -m examples.poisson_1d` | 解析偏導、DenseAD、SparseAD 由 16 加密至 32 段的收斂階均為 2.002087 |

v4 使用 μm 座標與相對強度，單次求和或連乘最多 256 項。重整即重設。試用不涉及電荷離散、求解器整合或二維求解，這些項目尚未驗證。

## 一維 Poisson 操作介面

程式與測試基準 `b30a7a8`。在倉庫根目錄執行 `python3 -B -m gui`，本機瀏覽器開啟 [http://127.0.0.1:3000/](http://127.0.0.1:3000/)。[操作說明與截圖](../README.md#用顏色設定一維-poisson)。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -m tests.gui_browser
```

- 第一行執行 84 項，全部通過，無失敗、錯誤或跳過。含原有 75 項、[7 項輸入與數值測試](../tests/test_gui_poisson.py)、[2 項 HTTP 測試](../tests/test_gui_server.py)。另跑 M2 的正弦範例，三路 16→32 段收斂階仍為 2.002087。
- 三種微分模式均驗證[著色交界](decisions/scientific/SDR-0007-poisson-charge.md#著色線段的固定電荷)與交換端點。內點電位依序為 3、2 V，兩端都用 0 V 色票時為 1 V。單段只有兩個定電位列，介面不報內點殘差。數值模式驗證三頂點電位、分段電場與 m、mm、μm、nm 的換算。
- 第二行是獨立[瀏覽器操作測試](../tests/gui_browser.py)，本次 Chromium 156 通過。此項才需要 Playwright 和 Chromium，可用 `python3 -m pip install playwright` 及 `python3 -m playwright install chromium` 準備。覆蓋非均勻選段、拖曳、段號範圍、復原、端點、色帶、JSON 重載、CSV、錯誤後保留紀錄、疊圖、常數電場、分頁及窄螢幕。一般使用者啟動 GUI 不需要 Playwright。
- 另以瀏覽器選 16,384 段，重新分段後把第 8,193 至 16,384 段塗 B，沿用預設雙區的其餘設定。DenseAD 回傳 16,385 個頂點，畫面顯示最高電位 0.24642 V、最大內點殘差約 1.35×10⁻¹⁶ C/m²。此為操作試跑，未做精度或速度比較。

首版只支援一維固定電荷、線段 ε、兩端 Dirichlet。色票 A–H 最多八組，端點色票為 P、Q。改變段數需要明確重設著色。尚無自適應轉移、內部接觸或 PN 模型。其他瀏覽器、實體手機與外網部署未驗證。

## 三種網格模式

2026-12-22　依[設計](superpowers/specs/2026-12-22-m2-mesh-modes-design.md)及[計畫](superpowers/plans/2026-12-22-m2-mesh-modes.md)，從 `work@fa890f2` 完成[手動 XMESH、規則式與自適應](../README.md#三種網格模式)。舊模式保留逐段色票和頂點取樣。新模式在實體區間上著色，預覽初始網格，重算時重新積分固定源。相鄰倍率限制可不啟用。尚未提供一般函數輸入、粗化、載子轉移或二維自適應。

| 在倉庫根目錄重跑 | 核對結果 |
| --- | --- |
| `python3 -B -W error -m unittest discover -v` | 103 項通過。含等比配置、浮點極端、間距上限、電荷積分、三路微分、非均勻交界與預覽不求解 |
| `python3 -B -m tests.gui_browser` | Chromium 驗證參數與舊模式切換、預覽、JSON、最終色帶、超限保留紀錄、窄螢幕及既有操作 |
| 逐一載入三個新範例並執行 | 手動 12 / 12 段，三區薄層 50 / 5 / 50 段。高斯自適應 8 → 16 → 30 → 60 段，最大加密指標約 0.00946039 V，門檻 0.01 V |

## 函數源項與離散方式

2026-12-22　已確認[方案 A](decisions/technical/TDR-0005-gui.md#獨立函數源項)，獨立函數源項與材料背景電荷相加。[短設計](superpowers/specs/2026-12-22-m2-additive-sources-design.md)待審閱，尚未實作。此選擇未定案 M2.2 的求積方法或集中電荷模型。

在 `work@5b55383` 用既有逐點輸入重跑[窄峰比較](decisions/scientific/SDR-0007-poisson-charge.md#窄峰與控制體積)，兩個峰心位置 × 四種網格 × 兩種離散 × 三種微分模式共 48 次求解。三路電位吻合。兩段網格下兩個位置的積分電荷相同，控制體積平均所得中央電位均為 1/6 V，連續解卻不同。此為獨立數值實驗，未新增自動測試或 GUI 功能。

## 初始網格密度

2026-12-22　[設計方向已確認](decisions/technical/TDR-0003-mesh.md#初始網格與使用者調整)。依源項分布與二維邊界分布安排初始密度，使用者可調整。早期只有均勻網格與自訂座標，後續實作見[三種網格模式](#三種網格模式)。參數名稱、預設值與求積方式待定。

以 `work@efa4c36` 的 M2 做[同段數比較](decisions/scientific/SDR-0007-poisson-charge.md#固定段數調整窄峰附近的初始間距)，3 種段數 × 2 種布點 × 3 種微分模式共 18 次求解。32 段局部加密的最大取樣電位誤差約 150.50 μV，均勻為 903.49 μV。[二維邊界例](decisions/scientific/SDR-0005-rectangular-poisson.md#二維邊界與初始布點)只核對邊界取樣。另查 GSS 手冊及原始碼，未執行 GSS。

### 三區薄層試驗

2026-12-22　以 `work@38aed2d` 試算[可調指數與每區下限](decisions/technical/TDR-0003-mesh.md#薄層密度與最低段數)。[657 次 M2 求解與連續解比較](decisions/scientific/SDR-0007-poisson-charge.md#薄層分配試驗)涵蓋 73 種網格。檢查段數合計、下限、交界座標、電荷積分及三種微分模式的一致性。提高下限可能同時降低薄層誤差並提高全域誤差。

在獨立試驗頁測試桌面與窄螢幕，將 40 nm 與 1 nm 案例匯出的 JSON 載入現有 GUI 重算。兩次 CSV 的 76 個頂點座標、電位與各段標記均與 Python 相符。以 `python3 -B -W error -m unittest discover -v` 重跑 84 項既有測試，全部通過。試驗頁、腳本及掃描資料在本次雲端工作區，未納入版控。正式 GUI 和求解器未變更。

### 多條布點規則

2026-12-22　從 `work@38c3847` 依[目標段數與最大段數](decisions/scientific/SDR-0007-poisson-charge.md#目標段數與最大段數)的條件掃描 396 組設定，去重後 85 組網格以解析偏導、DenseAD、SparseAD 共求解 255 次。三路電位、電場一致，總電荷和中點插值誤差通過解析核對，SparseAD 最大頂點電位誤差低於 7.1×10⁻¹³ V。試驗頁在上限 110 段時阻止匯出 113 段的候選網格。Chromium 匯出四組可行設定，在現有 GUI 重算後，CSV 座標、電荷密度、電位、電場均與 Python 一致。`python3 -B -W error -m unittest discover -v` 通過 84 項。獨立試驗包留在雲端工作區，自動布點尚未整合。

2026-12-22　從 `work@dcb483f` 用[四組手算網格](decisions/scientific/SDR-0007-poisson-charge.md#三區間距限制)比較交界平滑、源項解析度與固定預算。解析偏導、DenseAD、SparseAD 共 12 次求解，電位與電場三路一致。四份設定在 Chromium 載入現有 GUI 重算，CSV 的座標、密度、電位及分段電場均與 Python 吻合。既有 84 項測試通過。[協調規則](decisions/technical/TDR-0003-mesh.md#多條布點規則如何協調)在這輪提出。

### 雙峰布點試驗

2026-12-22　從 `work@cae9e93` 依[雙高斯峰的混合布點](decisions/scientific/SDR-0007-poisson-charge.md#雙高斯峰的混合布點)比較五種規則。405 組設定得到 195 組相異網格與源項組合。每組用解析偏導、DenseAD、SparseAD 求兩峰合成解，再以解析偏導單解弱峰，共 780 次。核對電荷、三路電位與電場、解析參考解及誤差分解。105 段算例中，混合規則保留弱峰 12 段，最大電位誤差約 0.925 μV。對數限制改善頂點值但增大全域誤差。

獨立試驗頁在 Chromium 驗證段數上限、匯出與窄螢幕顯示。五份 105 段及一份 88 段設定在現有 GUI 重算，CSV 座標、控制體積密度、電位和分段電場均與 Python 相符。`python3 -B -W error -m unittest discover -v` 通過 84 項。試驗包 `M2-Two-Peaks.zip` 在雲端工作區。尚未將源項布點或積分平均整合至正式 GUI 的高斯輸入。

## 材料定義域與集中電荷

2026-12-22　已確認[求解前定義材料範圍，啟動求解才建網](decisions/technical/TDR-0003-mesh.md#材料定義域與建網時機)。舊模式按段號著色，[新模式](#三種網格模式)可按實體區間著色。[座標著色及舊檔相容](decisions/technical/TDR-0005-gui.md#依實體座標著色)、集中電荷的輸入方式及二維範圍仍屬提案。

在 `work@0bab4f2` 用既有 M2 重跑[雙材料解析驗證](decisions/scientific/SDR-0007-poisson-charge.md#雙材料解析驗證)。材料內部或交界 × 正負電荷 × 粗細網格 × 三種微分模式，共 24 次求解。最大頂點電位誤差低於 5.56×10⁻¹⁷ V，最大電通量密度跳躍誤差低於 4.07×10⁻²⁰ C/m²。位置及等效密度由求解器外指定。另以 `python3 -B -W error -m unittest discover -v` 重跑既有 84 項測試，全部通過。這次僅更新文件，未新增自動測試。

## M2 後續研究提案

以下是討論用暫編號。範圍與順序尚未核准。一維固定電荷已實作初步自適應細分，載子轉移與二維工作仍待設計。

| 暫編號 | 研究方向 | 第一個可檢查的結果 |
| --- | --- | --- |
| M2.1 | 解析參考解與[效能測試](decisions/technical/TDR-0002-math.md#m2-效能試跑) | 同一網格比較解析偏導、DenseAD、SparseAD 的誤差、分段耗時與記憶體 |
| M2.2 | [源項積分與集中電荷](decisions/scientific/SDR-0007-poisson-charge.md) | 固定網格切換取樣方法，核對積分電荷、峰值位置及通量跳躍 |
| M2.3 | [可調的初始網格密度](#初始網格密度)，方向已確認 | 已有密度指數、每區下限、間距與特徵尺度設定。待查達到同一精度的成本 |
| M2.4 | 一維自適應細分與[場轉移](decisions/scientific/SDR-0006-control-volume-transfer.md) | 細分及粗化後核對總量、局部峰值與重新編號 |
| M2.5 | [分區、Ghost Cell 與 GPU](decisions/technical/TDR-0003-mesh.md) | 確認交界歸屬，與未分區結果逐段比較通量、殘差、Jacobian 及電位 |

**2026-12-22 研究核對**　以 `work@d8b5f2e` 的既有 M2 在記憶體重跑 [SDR-0007](decisions/scientific/SDR-0007-poisson-charge.md) 三組算例。高斯電荷 4,096 段的五組種子均觀察到積分平均降低誤差。指數衰減的五種段數及兩種集中源配置皆核對三路解。這些數值實驗未加入 75 項測試，未新增求解器功能。初步計時另見 TDR-0002。

## M2 一維驗證

從 `work@59e749a` 依[實作計畫](superpowers/plans/2026-12-22-m2-assembly-poisson-1d.md)先跑各組失敗測試，再實作及回歸。程式與範例基準 `efde66d`。Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。根目錄全套 M0 25 項、M1 20 項、M2 30 項，共 75 項通過，無失敗、錯誤或跳過，退出碼 0。[README](../README.md) 三個 Python 範例均可獨立執行。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -W error -m examples.poisson_1d
```

| 測試 | 項數 | 已驗證 |
| --- | ---: | --- |
| [數值組裝](../tests/test_assembly.py) | 8 | 2×3 重複索引得 R₀=5、J₀=(7,0,14)。跨塊反序、空欄、快照、拒絕部分寫入與溢位 |
| [AD 轉換](../tests/test_assembly_ad.py) | 4 | Dense 重複欄相加，Sparse 全域鍵 2 和 10000，空導數、非法映射 |
| [方程](../tests/test_poisson.py) | 7 | x=(0,1,3) m、ε=1 F/m、ρ=−2 C/m³，φ=(0,1,9) V 時內列為 (−1,1.5,−0.5) F/m²，將內點改為 1.25 V 得殘差 0.375 C/m²。另驗端點替換前抵消、單位與異常輸入 |
| [求解](../tests/test_poisson_solve.py) | 9 | 初值 (2,0,4) V 經一次修正 (−2,1,5) V 得 (0,1,9) V。ε=(1,4) F/m、ρ=0、端點 (0,3) V 得 (0,2,3) V，兩段通量均 −2 C/m²。另驗單段、100 nm 尺度、逐列容差，模擬奇異警告和不合格更新時原場不變 |
| [正弦解](../tests/test_poisson_convergence.py) | 2 | 三路誤差皆逐次降低，符合 [SDR-0001](decisions/scientific/SDR-0001-discretization.md) 正弦特徵值公式，絕對差 ≤ 10⁻¹² V |

獨立審查後補測兩種輸入。傳入字典 `{0: 2, 1: 9}` 曾將鍵 0、1 當成兩端電位，現拒絕字典和集合。形狀 (0,1) 的空索引陣列曾被當成合法空欄，現要求一維。兩者均在寫入前拒絕。SparseAD 自身的導數字典仍由轉換層按鍵值配對擷取。

非解狀態 φ=(2,0.25,4) V、ε=(1,4) F/m、ρ=−2 C/m³，方向 v=(0.5,−1.5,2) V。各列以 1 V 或 1 C/m² 為基準，三路皆得 Jv=(0.5,−9,2)。步長 10⁻⁶ 的中心差分正規化最大差約 4.11×10⁻¹¹，低於 10⁻⁵。

[CPU 範例](../examples/poisson_1d.py)的解析偏導、DenseAD、SparseAD 在下列精度一致。計算誤差使用控制長度加權。此處只比正確性，尚無耗時或加速比。

| 等長段數 | RMS 電位誤差 (V) | log₂(E粗 / E細) |
| ---: | ---: | ---: |
| 8 | 9.1575608285×10⁻³ | — |
| 16 | 2.2761515840×10⁻³ | 2.008367 |
| 32 | 5.6821522629×10⁻⁴ | 2.002087 |

### M2 獨立核對

以下兩組額外檢查未計入 unittest。第一組用有理數直接累加通量，避開三路共用的矩陣組裝。設 zₑ = hₑ/εₑ，d₀ = 0，dₑ 為從內點 1 到 e 的 ρᵢℓᵢ 累計。由兩端電位求 F₀ = (V左 − V右 − Σₑ zₑdₑ)/Σₑ zₑ，再逐段取 φₑ₊₁ = φₑ − zₑ(F₀ + dₑ)。70 組網格各跑三路，共 210 次，與有理數參考解轉成 float64 後的最大電位差約 2.70×10⁻¹³ V。

- 重現資料使用 Python `random.Random(20261222)`。段數依序取 1、2、3、5、8、16、32，各十組，起點 0。每組依序用 `randint` 抽完各段 h、各段 ε、各點 ρ、各點初始 φ、左與右電位。含端點的整數區間及除數依序為 [1,9]/8、[1,12]/4、[−10,10]/8、[−16,16]/4、[−16,16]/4。沿用上述 SI 單位。
- 第二組用 1 μm 等分 1,024 段，ε = 1.035×10⁻¹⁰ F/m、ρ = 0。令 ξ = x/(1 μm)，初值 cos(ξ) V，端點 (0,0.7) V。三路相對解析直線 0.7ξ V 的最大絕對電位差均約 8.04×10⁻¹³ V，端點殘差為 0 V，內點最大絕對殘差約 3.63×10⁻¹⁷ C/m²。

## M1 一維驗證

依 [M1 計畫](superpowers/plans/2026-12-22-m1-mesh-1d.md)逐項先跑失敗測試，再實作。程式基準為 `work@b987b73`。從倉庫根目錄執行下列指令，M1 共 20 項，全套含 M0 共 45 項。兩次均全數通過，無失敗、錯誤或跳過，退出碼 0。另驗 [README](../README.md) 兩個範例與舊版入口範例均可執行。

```sh
python3 -B -W error -m unittest tests.test_mesh tests.test_field tests.test_dof -v
python3 -B -W error -m unittest discover -v
```

| 測試 | 項數 | 已驗證 |
| --- | ---: | --- |
| [Mesh1D](../tests/test_mesh.py) · `fa3461c` | 9 | x=(0,1,3) m 的控制長度為 (0.5,1.5,1) m。另驗單段、總長、區域與接觸標記、非法幾何及索引 |
| [Field](../tests/test_field.py) · `baf66dc` | 5 | 頂點與線段場、資料複製、唯讀檢視、更新失敗時原值不變 |
| [DofMap](../tests/test_dof.py) · `f407ee0` | 6 | 保留端點、跳過參數和衍生量、正反查與局部順序。兩段的 Dense AD 電位斜率為 1、4 V/m，對左右電位的偏導分別為 (−1,1)、(−0.5,0.5) m⁻¹ |

計數包含審查後在 `b987b73` 補強的測試。拒絕遮罩缺值、誤作數值或索引的時間差，以及無法精確折半的極小段長。若 u 是最小正雙精度數，3u 折半會捨入至 2u，兩半合計將多出 u。

另以獨立檢查列舉從 0 m 開始、1 到 6 段、每段長度取 1、2 或 5 m 的 1,092 組網格。由相鄰頂點的中點及兩個端點求各控制區間長度，與實作逐項及總長比較，差值均為 0 m。各配一個頂點與線段未知場，反序查欄號和逐欄反查也都吻合。此檢查未列入 45 項，未驗全域組裝或求解。

## 改網研究核對

2026-12-22 從 `work@7efe102` 收尾，以 Python `fractions.Fraction` 獨立核對下列無因次算例。條件與手算基準見各連結，臨時檢查未加入 45 項測試。此次僅補文件，未實作改網或求解器。

- [控制體積轉移](decisions/scientific/SDR-0006-control-volume-transfer.md)　按中點建立區間，與 `Mesh1D.control_lengths` 吻合。交集表的列和、欄和及常數場均通過。粗化與再細分的總量誤差均為 0，峰值由 5 變 3。只保留原頂點值則總量由 7 變 3。
- [三角形與葉格](decisions/scientific/SDR-0001-discretization.md#合併中點後的跨格反例)　重算 ADM 面積 1，重心 (2/3,1) 恰在格線。以 y=1 切開後面積各 1/2，格線兩側的兩個測試點均在 ADM 內。
- [矩形粗細介面](decisions/scientific/SDR-0005-rectangular-poisson.md)　重算下節 72 組。24 組切向線性場各有兩個子面出錯，其餘 48 組子面正確。出錯時每單位長度的通量誤差絕對值固定為 1/3。

## 二維研究驗證

2026-12-22 核對 [SDR-0005](decisions/scientific/SDR-0005-rectangular-poisson.md) 的矩形粗細介面反例。把座標和子面長度同乘 h=2⁻ᵏ（k=0…5），測四個法向與 φ=1、1+x、1+y。以有理數比較直接格心差分與精確通量，72 組的整面總量皆吻合，但 144 個子面中有 48 個出現 ±h/3 的誤差。這是候選公式的反例，未執行 Poisson 求解。

同日的[三角形接縫研究與重現條件](decisions/scientific/SDR-0001-discretization.md)分為以下三組。獨立實驗未計入 M1 或二維 Poisson 驗收，版本庫保留模板表、幾何與數值基準，未納入實驗腳本。

- 熱平衡製造解比較三種接法、五種解析度及四種電位分布。
- 兩種過渡模板各驗 16 種遮罩。3×3 根格的 512 種單層細分各跑兩種模板，1,024 組通過幾何與線性場檢查。
- 細側合併與粗側重切各取五種解析度，十組均通過逐格、逐片面積核對。最小案例另查兩種接法各六個點。參考[跨格示意圖](decisions/technical/figures/quadtree-stitching.svg)。

## M0 驗證基準

從倉庫根目錄執行，實測 Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0。尚未鎖定依賴或建立 CI。以 `git log -1 -- ADEngine` 查引擎實作版本。

```sh
python3 -B -W error -m unittest discover -v
python3 -B -W error ADEngine/ADEngine.py
```

2026-12-21 在 `work@33775d2` 重跑，兩條指令退出碼均為 0。共 25 項通過，無失敗、錯誤或跳過。以下以測試方法計數，含兩種模式及多個子案例。

| 測試 | 項數 | 驗證內容 |
| --- | ---: | --- |
| [入口](../tests/test_engine.py) | 7 | 兩種匯入路徑、無副作用、獨立設定、拒絕未知模式、多項式值與偏導為 (10, 7, 2) |
| [導數](../tests/test_derivatives.py) | 10 | 零值、大常數、逐分量誤差、純量及 Dense 維度、解析導數 |
| [輔助函數](../tests/test_auxiliary.py) | 4 | aux1、aux2 值與斜率，含零點、切換點以及 ±400、±710、±744 到 ±752.449 的次正規數案例與 ±1000 |
| [通量數學](../tests/test_flux_math.py) | 4 | Bernoulli、expm1、非單位種子、局部方向導數 |

兩種 AD 的方向導數均為 −1.5563578227225277，中心差分為 −1.5563578227295594，正規化誤差約 4.52 × 10⁻¹²，低於 10⁻⁵。[SDR-0004](decisions/scientific/SDR-0004-ad-numerics.md) 記錄無因次測試式與數值界限。M0 僅驗局部導數，一維 Poisson 全域 Jacobian 見 M2。PN 接面全域驗證見 [M3](#m3-一維矽-pn-接面)。

獨立審查後已補測 Dense 直接建構的二維 size、可變 mode 與布林 size。另對兩模式補測 aux1(750.5) 和 B(747.9) 等案例。這些位置若用捨入後的函數值計算斜率，結果會相差一個最小浮點刻度，現已分開捨入。

## 修正前的基準

`work@3cf0bba` 尚無正式測試，探索結果為 0 項、退出碼 5。在記憶體中執行 9 個 unittest 測試方法，多項式一項通過，其餘 8 項合計 14 個失敗（含子案例），退出碼 1。下表僅記錄修正前的行為。

| 條件 | 觀察結果 | 失敗數 |
| --- | --- | --- |
| 根目錄與模組目錄分別匯入，新變數應採 Sparse | 根目錄找不到依賴，模組目錄得到 Dense | 2 |
| `initialize('typo')` | 接受未知模式，回退到 Sparse | 1 |
| 兩模式的零值自比，以及 `z + 1e12` 與 `2*z + 1e12` 比較，z 為值 0、導數 1 | 拒絕相等零值，卻接受不同斜率 | 4 |
| Dense 長度 1 與 2 相加 | 發生廣播 | 1 |
| 兩模式的 aux1、aux2 在 400 的導數，溢位警告視為失敗 | Dense 觸發 RuntimeWarning，Sparse 發生 OverflowError | 4 |
| 兩模式查找 bernoulli、expm1 | 各缺兩個新介面，每模式計一次 | 2 |

BUG-002、003 是匯入問題，BUG-004 是輔助函數溢位，BUG-005 是近似比較，BUG-006 是維度廣播。以上均有回歸測試。

## 尚未處理

- 雙精度下溢（交接時另行重現，未計入上述 25 項）　令 `z = ctx.Var(0., 0)`，Dense 與 Sparse 的 `aux2(746 + 3*z).getDeriv(0)` 均得 `-0.0`。純量斜率先捨入為零，再乘種子 3。以 80 位 Decimal 計算 `t = exp(−746)` 和 `−3t/(1+t)²`，最後才轉成雙精度則得 `-5e-324`。兩者相差一個最小次正規數。
- BUG-001、007　[舊版 ADVar.py](../ADEngine/ADVar.py) 含 Python 2 的 `print a`，舊純量 cos 分支呼叫 sin。現行入口未載入它。
- 一般次方的定義域與模式差異尚未統一。`mapADVar` 多對一採覆寫，不能用於累加相鄰元素。尚未定義跨模式運算。
