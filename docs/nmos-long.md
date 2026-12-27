# nMOS 長通道的參數對照與驗證

對照 `device-solver` 的二維漂移擴散方程與 `compact-ml@12657ae` 的 `examples/bsim3_compare/compact.py` 本徵 nMOS。這是兩個研究模型的對照。BSIM3 的 `demo.mod` 和 DEVSIM 範例各有自己的製程假設，兩者的摻雜值都沒有直接寫進這次的元件。

## 哪些量能共用

下表依[匯出的模型卡](../examples/nmos_long.json)及[二維算例](../examples/nmos_long.py)整理。單位以 SI 儲存。固定數值是這次研究的選擇，尚無實測校準。

| 量 | 緊湊模型 | 二維元件如何對照 |
|---|---|---|
| 極性、通道、電極 | 平面 nMOS，均勻基板、漸變通道近似 | p 型矽、兩側 n⁺、上方絕緣閘、背面基板。兩邊都未單獨求解量子侷限或載子溫度 |
| 實體長度、寬度 | `reference.SWEEPS` 的 long_low 掃描用 L = 5 µm、W = 20 µm | 網格在 x = ±2.5 µm 結束閘極，n⁺ 從閘邊開始。W 是出平面寬度，A/m 和 S/m 各乘 W 一次。有效通道長度另由物理解決定 |
| 氧化層 | `reference.TOX` = 9 nm，`compare.COX` = 3.836814 mF/m² | 由 εox = Cox · tox 得 3.453133 × 10⁻¹¹ F/m，將相同介電常數和厚度用於 Poisson 網格 |
| 溫度及熱電壓 | 300.15 K，沿用該卡的 k/q 得 25.8641866 mV | 同一熱電壓用於靜電尺度、接觸偏壓、SG 通量及其偏導。ni 維持 10¹⁶ m⁻³，本例只做等溫比較 |
| 端點與偏壓 | G、D、B、S，電流流入為正 | D、S、B、G，同正號。固定 S = B = 0，VGS = 0.7–1.5 V，VDS = 5–50 mV，在相同點分別計算 ID、gm、gds |
| 電子低場遷移率 μ₀ | 662.325092 cm²/(V·s) | 直接採用。電洞 μp 沿用 480 cm²/(V·s)，緊湊 PMOS 的有效通道遷移率不等於 nMOS 中的電洞遷移率 |
| 垂直場退化係數 θ | 0.7048746518 V⁻¹，`separated._inputs` 的 D-Avg | 以相同退化律比較。各自從自身電荷估計有效場，保留固定 μ₀ 控制組。兩者的平均算子有差異 |
| 介面與寄生 | 本徵卡，無外加重疊、接面電容、串聯電阻及漏電支路 | 理想氧化層、歐姆接觸，關閉 SRH。二維仍有真實接面、邊緣場和延伸區電阻，未補加集總寄生 |

## 需換算或獨立萃取的量

| 量 | 本次換算或限制 |
|---|---|
| 耗盡斜率 N、表面電位參考 ψ₀、體效應因子 γ | `separated.py` 的 N = 1.3327610371、ψ₀ = 0.90 V 給出 γ = 2(N−1)√ψ₀。若採均勻耗盡近似，NA = (γ Cox)² / (2 q εSi) ≈ 1.768 × 10¹⁷ cm⁻³。這只是等效濃度。以此 NA 和既定 ni 算得 2φF 約 0.863 V，不能再視 ψ₀ 為精確的 2φF |
| 參考閘壓、平帶與臨界電壓 | 緊湊式 K = ψ + γ√ψ + h，h = abs(Qinv)/Cox。取 5 µm 且 G = D = B = S = 0 時的 K₀，令二維閘邊界為 VGB − VFB，VFB = −K₀ ≈ −0.75863 V。這只對齊零偏壓的閘壓截距，含該長度的經驗修正。沒有用 ID 擬合，也沒有將 `reference` 直接當 VTH。真實 VFB 需功函數差與固定電荷資訊 |
| 速度飽和、DIBL、通道長度調變 | 緊湊式使用 vsat、幾何修正、dibl 和 clm。二維自行解靜電，尚無局部速度飽和模型。長閘、低汲壓可降低這些效應，未把同一組經驗係數再加到二維模型。未驗證高場或飽和區 |
| 輸運與電荷分配 | 緊湊式由表面電位、反轉電荷與 Ward–Dutton 分配得到各端電荷。二維目前僅提供 DC 電流與電導。未校驗端點 Q、C、交流或暫態 |
| 寄生參數 | V1.1 的串阻、重疊電容、接面電容、二極體、閘漏和衝擊游離係數，須由特定幾何、偏壓或量測萃取。含外部串阻的端電壓不能直接當內部偏壓 |
| 二維專屬條件 | Si 厚 2 µm、n⁺ 深 80 nm、每側延伸 250 nm、淨施體 10¹⁸ cm⁻³、側面上方 40 nm 歐姆接觸。網格、側邊與背面條件、ni、εSi、SRH 壽命等沒有一一對應的本徵卡欄位 |

## 如何比較垂直場退化

固定遷移率結果以 `constant_` 開頭。另一組 `charge_` 依二維解獨立估計耗盡和反轉電荷，沒有讀入緊湊模型的工作點電流、遷移率或導數作為求解條件。

1. 取物理閘長中央 80% 的矽，裁切控制體寬度，沿深度積分。相對於電中性的 p₀、n₀，計算 R = q ∫[(p₀−p)+(n−n₀)/2] dy / Cox，並沿 x 作空間平均。排除閘端可減少 n⁺ 及接面電荷混入。緊湊式以反轉電荷與準費米電位變化加權平均，兩種平均在低汲壓、近似均勻的長通道較有可比性。
2. 取 μeff = μ₀ / (1 + θ R)。此標量對整顆元件使用，亦影響延伸區。它是本算例檢查平均場假設用的近似，尚未實作局部 Lombardi 模型。
3. 無源穩態下，空間一致的 μn 會從電子連續方程約去。固定偏壓時只需等比例縮放電子電流，保持電洞電流與場解不變。以新的 μeff 從頭重解驗證這一點。開啟 SRH 時禁止此縮放。
4. 每次 ±10 µV 擾動都重解並重算 R 和 μeff，故 `charge_` 的 gm、gds 包含遷移率變化。另以相同擾動核對固定 μ₀ 下的 Jacobian 靈敏度，`fd_relative` 是兩項的最大相對差。緊湊模型則使用自動微分，在匯出時以獨立差分檢查。

## 如何重跑

在專案根目錄執行。只需本分支與 NumPy、SciPy，預設六個偏壓點。快速模式只跑 1.2 V、25 mV。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -W error -m unittest tests.test_nmos_long -v
python3 -B -W error -m examples.nmos_long --single
python3 -B -W error -m examples.nmos_long --level 2 > long.csv
```

若需從指定提交重建參考卡，先確認本機 Git 有該提交，並使用乾淨目錄。下列命令只讀出緊湊模型，結果寫到暫存檔供比對。更換版本時需重新審查公式、參數及所有偏壓點。

```bash
tmpdir=$(mktemp -d)
git archive 12657ae9bc734968cb763300bb1c19f0bbaf1c20 examples/bsim3_compare | tar -x -C "$tmpdir"
PYTHONPATH="$tmpdir/examples:$PWD" python3 -B -W error -m examples.nmos_long_reference > "$tmpdir/card.json"
diff -u examples/nmos_long.json "$tmpdir/card.json"
```

[本次數值結果](DEVELOPMENT_STATUS.md#長通道參數對照) · [物理假設與待驗證項目](decisions/scientific/SDR-0015-nmos.md#長通道與緊湊模型對照)
