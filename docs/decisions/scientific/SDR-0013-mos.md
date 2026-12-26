# SDR-0013　一維理想 MOS 電容

**Accepted · 2026-12-26 · device-solver**　確認的範圍為[理想一維 MOS、完整氧化層主解、等效邊界與半解析解核對](../../superpowers/specs/2026-12-26-mos-capacitor-design.md)，含[掃描與加密計畫](../../superpowers/plans/2026-12-26-mos-capacitor.md)。下列參數、公式與觀察用於本基準，二維、非理想材料和小訊號模型仍待選擇。

## 先拆開兩個問題

1. 無電荷、常介電率的平面氧化層內，位移場處處相同。解出氧化層每個節點，可直接查電場、壓降和通量。若消去其內部節點，矽表面看到的面電容恰為 $C_{ox}=\epsilon_{ox}/t_{ox}$。兩解互相比較能抓出閘極邊界或索引錯誤。GSS 的 `F1E_ddm_insulator_gate` 也使用這個係數，見[原始碼](../../../參考用/other/gss/src/solver/ddm1e/semiequ1e.cc#L1336)。該函數還處理功函數、固定電荷及沿邊界的積分。
2. 上述兩解共用矽網格，可能同時算錯。另從連續方程的第一積分求出半無限矽的面電荷，檢查網格誤差與背面截斷影響。先驗證平面的一維解，日後才容易分出二維的邊緣效應。

## 控制體與電荷符號

採 300 K、5 nm SiO₂、2 µm 均勻 P 型矽，$N_A=10^{22}$ m⁻³，$n_i=10^{16}$ m⁻³。理想平帶電壓為零，無固定面電荷。令 $V_T=k_BT/q$，$u=\psi/V_T$，電位相對背面中性矽。完全游離及 Boltzmann 統計給出

$$
p_0=N_A/2+\sqrt{(N_A/2)^2+n_i^2},\quad n_0=n_i^2/p_0,\quad
p=p_0e^{-u},\quad n=n_0e^u .
$$

數值上以 $\rho=q[p_0\,\mathrm{expm1}(-u)-n_0\,\mathrm{expm1}(u)]$ 避免近平帶時兩大數相消。矽座標 $x_j=L\,\mathrm{expm1}(6j/N)/\mathrm{expm1}(6)$，介面在 $x=0$。每條邊沿 +x 進入矽，$g_i=\epsilon_i/h_i$，$D_i=g_i(\psi_i-\psi_{i+1})$。自由頂點的殘差及斜率為

$$
R_i=D_i-D_{i-1}-\rho_i w_i,\qquad
\frac{\partial R_i}{\partial\psi_i}=g_{i-1}+g_i+
\frac{q(n_i^{\rm loc}+p_i^{\rm loc})w_i}{V_T}.
$$

這裡上標 loc 表示當地載子濃度。$w_i$ 只取控制體落在矽內的長度。氧化層內取零，介面取第一條矽邊的一半。兩邊的離散位移取樣位置不同，差值正好是這半格的體電荷積分。連續模型在介面本身仍滿足法向位移連續。背面半格在中性電位的電荷為零。令 $Q_g=D_{\rm first}$，$Q_b=-D_{\rm last}$，則 $Q_g+\sum_i\rho_iw_i+Q_b=0$。負閘壓時電洞累積，閘極帶負電。

## 準靜態微分電容

固定背面，對收斂點微分。令 $J=\partial R/\partial\psi$ 只含自由頂點，$s=d\psi/dV_g$。第一條邊連到固定閘極，故

$$
J s=g_0 e_1,\qquad C=\frac{dQ_g}{dV_g}=g_0(1-s_1).
$$

$e_1$ 只在第一個自由頂點取 1。完整網格的 $g_0$ 用第一段氧化層，等效邊界則用 $C_{ox}$。程式以 $C_{ox}V_T$ 除殘差，以 $V_T$ 除電位，故兩邊同除 $C_{ox}$ 即可共用 Newton 矩陣。每個偏壓單獨求導，25 mV 的繪圖步距不參與微分。少數載子能在每個工作點達平衡，因此反轉區電容會回升。高頻電容需要另建動態模型。

## 半無限矽基準

將 $-\epsilon_s\psi''=\rho$ 乘上 $\psi'$，用無窮遠處的電位與電場均為零決定積分常數。令 $u_s=\psi_s/V_T$ 及 $f(z)=e^z-1-z$，得到

$$
Q_g=\operatorname{sgn}(u_s)
\sqrt{2\epsilon_s q V_T [p_0 f(-u_s)+n_0 f(u_s)]},\qquad
V_g=\psi_s+Q_g/C_{ox}.
$$

用 Brent 法解單一未知數 $u_s$。在零附近從二次項展開 $f$。取 $C_s=dQ_g/d\psi_s=-\epsilon_s\rho_s/Q_g$，再與 $C_{ox}$ 串聯。平帶時直接取極限 $C_s=\epsilon_s/L_D$，$L_D=\sqrt{\epsilon_s V_T/[q(n_0+p_0)]}=40.885$ nm，得到 $C_{FB}=0.18537146$ µF/cm²。

以 $\phi_F=V_T\ln(p_0/n_i)$ 定義反轉判準。$\psi_s=2\phi_F$ 時 $n_s=p_0$，$Q_g=\sqrt{4\epsilon_s qN_A\phi_F}$，對應 $V_g=0.78482536$ V。本例離散掃描的最低電容在 0.675 V，彼時表面電子已多於電洞，尚未達背面電洞濃度。找 C–V 最低點和找載子濃度交會各自回答不同問題。

[驗證數據與重跑方式](../../DEVELOPMENT_STATUS.md#一維-mos-電容) · [求解器](../../../device/mos.py) · [測試](../../../tests/test_mos.py)

高濃度表面的簡併、量子侷限、漏電、陷阱及功函數差皆未納入。數值對照只驗證理想模型，不能據以推定真實器件精度。
