# 專案參考資料

同一份來源只需放一處。跨主題或難以分類的資料可以整包放進 `other/`。整套程式請保留原本的目錄結構，和範例輸入、輸出、授權文件一起放在同一個子資料夾。

| 主題 | 放置位置 |
| --- | --- |
| 一維 PN 接面、漂移擴散方程、材料參數與範例程式 | [DeviceSimulator/1D-FVM](DeviceSimulator/1D-FVM/) |
| 網格細分、分區、Ghost Cell、GPU | [DeviceSimulator/Mesh-GPU](DeviceSimulator/Mesh-GPU/) |
| 尺度化、單位與無因次化 | [MathCore/Scaling](MathCore/Scaling/) |
| 自動微分、Bernoulli 函數與數值穩定性 | [MathCore/ADEngine](MathCore/ADEngine/) |
| 電路方程建構與組裝 | [CircuitSimulator](CircuitSimulator/) |
| 緊湊模型、製程變異與 PyTorch | [CompactModelNN](CompactModelNN/) |
| 元件與電路耦合 | [MixedMode](MixedMode/) |
| 跨主題或難以分類的程式與文件 | [other](other/) |

如有來源網址、版本或特別想比較的段落，可放在資料旁的筆記中。若文件或程式不方便再散布，留下連結、書目或自己的摘要即可。外部程式供設計對照，引用或整合前需確認授權與模型假設。
