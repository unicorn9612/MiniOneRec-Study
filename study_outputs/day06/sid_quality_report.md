# Day 6｜预置 SID 质量分析

- SID 文件：`Industrial_and_Scientific.index.json`
- 商品目录：Industrial_and_Scientific.item.json
- 交互数据：Industrial_and_Scientific_5_2016-10-2018-11.csv
- 码本编号校验：仅校验 Token 格式、顺序和长度，真实合法编号集合未核验
- 以文件中完全一致的商品 ID 作关联，标题仅来自 item.json。

## 1. 映射与覆盖率

- index.json 共 3,686 行。通过结构检查 3,686 行，纳入统计 3,686 行。
- 商品目录覆盖率：3686/3686 = 100.0000%。
- 训练交互目标商品覆盖率：3636/3636 = 100.0000%。
- 训练交互历史商品覆盖率：3585/3585 = 100.0000%。
- 训练交互出现商品覆盖率：3647/3647 = 100.0000%。

## 2. 完整 SID 碰撞

碰撞率以该口径下有有效 SID 的商品为分母，即 `1 − 唯一 SID 数 / 有 SID 商品数`。缺少 SID 的商品通过覆盖率单独体现。
- 预置文件完整 SID：3,686 件中有 3,670 个唯一 SID，碰撞率 **0.4341%**，共 15 个重复组。
  - `<a_223><b_80><c_0>`：2659（3D Solutech Apple Green 3D Printer PLA Filament 1.75MM Filament, Dimensional Accuracy +/- 0.03 mm, 2.2 LBS (1.0KG)）, 3557（3D Solutech Chocolate Brown 3D Printer PLA Filament 1.75MM Filament 2.2 LBS (1.0KG)）, 3631（3D Solutech Skin 3D Printer PLA Filament 1.75MM Filament 2.2 LBS (1.0KG)）
  - `<a_14><b_233><c_0>`：1249（T-fal C51402 Excite Nonstick Thermo-Spot Dishwasher Safe Oven Safe PFOA Free Fry Pan Cookware, 8-Inch, Red）, 1250（T-fal C51402 Excite Nonstick Thermo-Spot Dishwasher Safe Oven Safe PFOA Free Fry Pan Cookware, 8-Inch, Red）
  - `<a_15><b_118><c_0>`：431（Industrial & Scientific" />）, 1006（Industrial & Scientific" />）
  - `<a_17><b_217><c_0>`：216（Ancor Tinned Copper Lugs 8 AWG - 4/0 AWG）, 217（Ancor Tinned Copper Lugs 8 AWG - 4/0 AWG）
  - `<a_67><b_199><c_0>`：3209（Ancor Heat Shrink Ring Terminals）, 3210（Ancor Heat Shrink Ring Terminals）
- 商品目录已覆盖子集：3,686 件中有 3,670 个唯一 SID，碰撞率 **0.4341%**，共 15 个重复组。
- 此处的碰撞率仅描述预置产物。生成时如做过分配调整，调整前的碰撞需要原始编码文件。

## 3. 分层编码分布

| 层 | 观察到的编码数 | 码本容量 | 使用率 | 最高频编码（次数） | 最低频编码（次数） | Top 5 占比 |
|---|---:|---:|---:|---|---|---:|
| 1 | 48 | 未知 | 待确认 | 223（247） | 117（1） | 22.60% |
| 2 | 256 | 未知 | 待确认 | 198（77） | 50（6） | 5.13% |
| 3 | 256 | 未知 | 待确认 | 0（110） | 45（4） | 8.46% |

按 Top 5 编码占比比较，第 1 层最集中。是否属于异常集中，还需要同配置的对照基准。
