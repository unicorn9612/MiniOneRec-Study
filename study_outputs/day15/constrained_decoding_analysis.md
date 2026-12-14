# DAY15 约束解码实验分析

## 目标与配置
使用 DAY13 冻结式 SFT 的 Qwen2.5-0.5B final_checkpoint；不重新训练。固定 commit `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1`。原作者 evaluate.py，batch=1，beam=10，max_new_tokens=32，length_penalty=0，seed=42。详细配置见 generation_config.json。

## 前缀检查
真实 tokenizer 词表152225，EOS=151643。`### Response:\n` 的三个 Token ID 为 [14374,5949,510]，8/8 个测试 Prompt 匹配，首轮48个合法候选，占词表约0.03153%。屏蔽比例99.96847%不等同于计算量节省，因为仍计算完整词表分数。
商品库3686条记录，3670个不同SID；前缀字典9684个键，路径内部自检失败0。该自检使用构造字典的同一批序列，不能独立证明推理合法性。

## 实际生成验证
8条测试样本共80个候选，全部合法、列表内无重复；100条样本共1000个候选，同样全部合法、无重复。每条列表10个不同的合法SID。说明当前配置的约束解码在观察样本上有效，不保证其他配置或全部未来样本同样合法。
8条样本是100条样本的前8条，预测JSON记录完全相同，支持本次配置的重复运行一致性；两组不独立。
商品库有15个重复SID键：14个各对应2条记录，1个对应3条记录；冗余16条记录（16/3686=0.4341%）。不等价于所有碰撞商品比例。尚不能把SID命中直接解释为唯一商品ID命中。
## 工程价值与限制
原作者 calc.py 在首次命中后 break，CC不能覆盖全部候选；独立审计完整遍历候选。保留原始排序，不删除候选。运行出现 dtype 弃用、pandas SettingWithCopyWarning、BOS 配置提示，未阻止本次生成。未验证其他beam配置，不宣称约束本身提高推荐准确率。
## 证据
prefix_audit.log、pilot_validation.log、predictions_8.json、../day16/predictions_100.json、../day16/evaluation_audit.log。
