# 長通道 nMOS 的自洽 PB 電荷模型

[四端模型](../device/pb_channel.py)與[對照程式](../examples/pb_channel.py)可在 `device-solver` 單獨執行。這是可選的等溫研究模型。它保留自研模型的閘平衡、端點順序、準靜態 Ward–Dutton 分配與一階導數，改用 Poisson–Boltzmann（PB）垂直剖面求兩種電荷。比較採低場漸變通道，未合併或改動 `compact-ml`。

## 使用方式

```python
from ADEngine import ADContext
from device.pb_channel import PBChannel

m = PBChannel()
s = m.sheet(.65)                      # VGB、VnB，後者預設 0 V
print(s.surface, s.electrons, s.bulk)  # V、C/m²、C/m²，電荷帶符號
ad = ADContext("dense", 4)
r = m.evaluate(*(ad.Var(v, k) for k, v in enumerate((.65, .025, 0., 0.))))
print(float(r.currents[1]), r.currents[1].getDeriv())  # A、S
print(float(r.charges[0]), r.charges[0].getDeriv())    # C、F
```

四端電壓、流入電流、電荷及導數欄均依 G、D、B、S 排列。直接傳入實數可只取值。模型回傳的微分電荷是帶符號的 $\partial Q_i/\partial V_j$。計算基準為 5 μm × 20 μm、9 nm 氧化層、27 °C、均勻 p 型矽。預設卡沿用先前[研究卡](decisions/scientific/SDR-0015-nmos.md#bsim3-研究卡三方對照)對齊的材料參數。這次沒有擬合。

## 從垂直剖面分開求空乏與反轉電荷

假設理想氧化層、完全游離、Boltzmann 統計、半無限基板。電位以 B 端為基準，電洞準費米電位為零，每個垂直切片的電子準費米電位 $V_n$ 不隨深度變化。設 $p_0-n_0=N_A$、$p_0n_0=n_i^2$、$n_v=n_0\exp(-V_n/U_T)$、$u=\psi/U_T$。非零汲壓時，沿用每個切片扣除當地電子背景 $n_v$ 的低注入近似，固定 $p_0$。本次 0 至 50 mV 掃描的背景濃度修正小於 $10^{-14}N_A$。

令 $R(u)=\exp(u)-1-u$。從體內零電場積分至表面得到有號位移 $D=-Q_{si}$，再解單調閘平衡

$$
D(u)=\operatorname{sgn}(u)\sqrt{2\epsilon_{si}qU_T[p_0R(-u)+n_vR(u)]},
\qquad U_Tu_s + D(u_s)/C_{ox}=V_{GB}-V_{FB}.
$$

用 Brent 法解表面電位。電子面電荷使用 $dy=-\epsilon_{si}d\psi/D$ 積分，再以總電荷扣除電子貢獻，得到電洞的變化量

$$
Q_n=-q\epsilon_{si} n_v U_T\int_0^{u_s}\frac{\exp(u)-1}{D(u)}\,du,
\qquad Q_p=-D(u_s)-Q_n .
$$

$Q_p$ 在空乏區為負，在累積區為正。反轉區的 $Q_n$ 為負。等效厚度 $-Q_n/(q n_s)$ 由積分與 $n_s=n_v\exp(u_s)$ 求出，沒有指定截止深度。累積區電子缺額為正，不能視為導電電子。當 $V_{GB}\le V_{FB}$，四端近似以通道中點取總電荷，全部矽側電荷歸 B，令通道電流和 D、S 電荷為零。此近似不含接面漏電。

程式以 $D=uH$ 消去平帶的可去奇點，$H(0)=\sqrt{\epsilon_{si}qU_T(p_0+n_v)}$。用 64 點 Gauss–Legendre 積分，並依收斂後的閘平衡求 $d\psi_s=(C_{ox}dV_{GB}-\partial_{V_n}D\,dV_n)/(C_{ox}+\partial_\psi D)$。電子積分對上限及被積式各自微分，保留 $n_v$ 的偏壓依賴。端點一階導數經 ADEngine 傳遞，不對求根迭代次數微分。

## 電流與端點分配

以 $s\in[0,1]$ 參數化 $V_n=V_{SB}+s V_{DS}$，令 $w=-Q_n$。固定遷移率時

$$
I_D=\mu W V_{DS}\int_0^1 w(s)\,ds/L,
\quad x(s)/L=\frac{\int_0^s w(t)\,dt}{\int_0^1 w(t)\,dt}.
$$

以 24 點 Gauss–Legendre 與積分後的 Lagrange 基底求位置。零汲壓時自然回到等分，無須除以汲壓。$Q_D=W\int(x/L)Q_n\,dx$，$Q_S=W\int(1-x/L)Q_n\,dx$，$Q_B=W\int Q_p\,dx$，閘電荷取其餘三端和的負值。$I_S=-I_D$，$I_G=I_B=0$。

選填的 `theta`（V⁻¹）依通道空間平均 $-(Q_p+Q_n/2)/C_{ox}$ 降低遷移率。選填的 `clm`（m/V）與 `slope_factor` 使用原模型式（474–477）的平滑縮短與兩端延伸分配，驅動量直接由兩端表面電位差計算。預設兩項修正關閉。未引入原卡的高場漂移飽和、DIBL、溫度縮放或外部寄生支路。電流驗證範圍為 $V_{BS}=0$、$0\le V_{DS}\le 50$ mV，模型不適用高注入。為避免指數溢位與誤用，拒絕 $|V_n/U_T|\ge100$ 或 $n_v/p_0>10^{-6}$。

## 重跑與讀表

```bash
python3 -B -W error -m unittest tests.test_pb_channel -v
python3 -B -W error -m examples.pb_channel --out /tmp/pb-results
```

重跑讀取已保存的二維數值，不需要其他分支。以下欄位來自 `device-solver@f5b5ebb` 的二維解與 `compact-ml@746ce39` 的舊式對照。TCAD 固定電子遷移率 0.067 m²/(V·s)，接面深度 150 nm，無 SRH。不同網格的同一偏壓是加密驗證，統計時分列。

- [平衡資料](../examples/pb_channel_q.csv)取自 `nMOS-Qpsi-TCAD.csv`。兩組材料各有 L4 的 42 點與 L2、L6 各 7 點。原卡由體效應係數反推等效基板摻雜，對齊組用 $1.7\times10^{17}$ cm⁻³。輸出 `PB-charge.csv` 的 `Qsi` 為矽側總電荷，`dQn`、`dQp` 是相對中性背景的帶符號面電荷。TCAD 在閘中央按垂直控制體積積分。原式無解或不在反轉區的厚度留空。
- [偏壓資料](../examples/pb_channel_dc.csv)取自 `nMOS-BSIM3.csv` 的 42 個非零低汲壓點及 `nMOS-Weak-Current.csv` 的 L3、L4 各 6 點，全部使用對齊組。輸出 `PB-current.csv` 的 `old_A` 與 `old_fixed_A` 是先前完整自研模型與關閉遷移率退化的結果。只比較靜電式時看 `old_matched_A` 和 `pb_matched_A`，兩者共用固定遷移率及低場輸運積分。舊式使用對齊後的參考表面電位與平方根空乏項。新式的 `pb_theta_A` 單獨恢復退化，`pb_theta_clm_A` 再恢復縮短項。電導與四端電荷欄使用固定遷移率。只有 L2 具備 TCAD 的 $g_m,g_{ds}$。這些資料尚未驗證端點電容的物理精度。
