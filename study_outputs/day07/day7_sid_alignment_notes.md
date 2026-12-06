# Day 7 学习笔记｜从商品 SID 到可核验的训练样本

Day 6 检查商品能否查到 SID，以及多少商品共用同一个完整 SID。Day 7 把这项检查推进到**交互样本**：CSV 里每个历史商品和目标商品的 SID，是否真的是按该商品 ID 从索引里查出来的？这条样本进入 Dataset 后，哪些内容构成 Prompt，哪些是参考答案？

今天的路线是 **真实交互 CSV → Dataset 组装样本 → 仓库模拟测试 → 全量真实数据对齐检查**。

## 1. 从文件到样本：三个 Dataset 分工

| 类 | 从哪里读 | 要解决的任务 |
|---|---|---|
| `SidSFTDataset` | 交互 CSV | 给定按时间排列的历史 SID，学习预测下一件商品的 SID |
| `EvalSidDataset` | 交互 CSV | 构造评估输入。在 `test=True` 时返回供模型自行生成的 Prompt |
| `SidItemFeatDataset` | `item.json` 与 `index.json` | 按商品 ID 连接元数据与 SID，构建「SID → 标题」和「标题 → SID」任务 |

`CSVBaseDataset` 用 `pd.read_csv(train_file)` 读取指定文件。参数虽然叫 `train_file`，传入哪份文件就读哪份。父类的 `get_inputs()` 遍历数据，每行调用一次该 Dataset 的 `pre(i)`，把处理后的模型输入放进 `self.inputs`。

## 2. `get_history()`：从 CSV 一行拿出题目和答案

下面是 `data.py` 中 `SidSFTDataset.get_history()` 的源码：

```python
def get_history(self, row):
    row['history_item_sid'] = eval(row['history_item_sid'])
    L = len(row['history_item_sid']) 
    history = ""
    history_str = ", ".join(row["history_item_sid"])
    for i in range(L):
        if i == 0:
            history += row['history_item_sid'][i]
        else:
            history += ", " + row['history_item_sid'][i]      
    target_item = str(row['item_sid'])
    target_item_sid = row["item_sid"]
    last_history_item_sid = row['history_item_sid'][-1] if row['history_item_sid'] else None
    return {"input": f"The user has interacted with items {history} in chronological order. Can you predict the next possible item that the user may expect?",
            "output": target_item + "\n",
            "history_str": history_str,
            "dedup": target_item_sid == last_history_item_sid}
```

仍用课堂例子。假设历史是 `["<a_1><b_5><c_7>", "<a_3><b_4><c_2>"]`，下一件实际交互商品的 SID 是 `<a_6><b_2><c_3>`。

1. CSV 单元格存的是字符串。源码用 `eval()` 得到 Python 列表，随后按原顺序用逗号拼接。列表长为 2，代表两件历史商品。一件商品的三个 SID 层级合起来才是一个列表元素。自己的数据检查脚本用 `ast.literal_eval()` 解析字面量，不执行 CSV 中的表达式。
2. 返回字典的 `input` 是带历史 SID 的英文任务句，后面会成为 Prompt 的一部分。局部变量 `history` 与 `history_str` 此时内容相同。前者用于填进句子，后者以单独的字段保存在返回字典中。
3. `output` 是参考答案，也就是目标 SID 加换行。这里的 `dedup` 只标识「目标 SID 与历史最后一个 SID 是否相同」。这个函数没有删除样本。
4. 调用方 `pre()` 用变量 `history` 接收的是**整个字典**。因此 `history['output']` 能直接取到答案。两个方法中都叫 `history` 的变量作用不同，读代码时以所在函数为准。

## 3. `SidSFTDataset.pre()`：把题目和答案编码，并决定哪些位置算损失

下面按执行顺序摘出核心源码：

```python
history = self.get_history(self.data.iloc[idx])
# print("**********************")
# print("history: ", history)
target_item = history['output']
history['output'] = ''
negative_prompt_ids = copy.deepcopy(tokens)

prompt = self.generate_prompt(history)
# print("prompt: ", prompt)

tokens = tokens + self.tokenizer.encode(prompt, bos=False, eos=False)
```

源码先把 `output` 存到 `target_item`，再把字典中的 `output` 置空。随后 `generate_prompt()` 用 `input` 和 `output` 填充模板，此时只留下任务、历史与空的回答位置。Prompt 文本中直接写着历史 SID，最终送入模型的是分词后的整数 `input_ids`。例如 `<a_1>` 中的 `1` 是第一层码本的编号。分词后的整数由模型的词表决定。

正常训练分支随后执行：

```python
golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
input_prompt_len = len(tokens)
tokens = tokens + golden_tokens
attention_mask = [1] * len(tokens)
labels = [-100] * input_prompt_len + tokens[input_prompt_len:]
```

- `golden_tokens` 是目标答案的编码，要求在结尾加 EOS。拼接前用 `input_prompt_len` 记下题目长度，拼接后仍能找到题目与答案的边界。
- `attention_mask` 对当前样本的这些真实位置填 1。计算损失时，`labels` 中为 `-100` 的标签位置被忽略。两者的用途不同。
- 训练返回时三个序列都按 `[-self.max_len:]` 保留末尾。截断会缩短可见的历史和提示上下文。

| 字段 | 假设 Prompt 有 4 个 Token，答案连 EOS 有 3 个 Token |
|---|---|
| `input_ids` | `[10, 11, 12, 13, 21, 22, 3]` |
| `attention_mask` | `[1, 1, 1, 1, 1, 1, 1]` |
| `labels` | `[-100, -100, -100, -100, 21, 22, 3]` |

这组假设数字里，输入和标签均有 7 个位置，3 个答案标签参与损失。对于完整保留的单条样本，设 Prompt 为 \(p\)，答案 Token 序列为 \(y_1,\dots,y_m\)，其平均负对数似然可写成

$$
\mathcal L=-\frac{1}{m}\sum_{t=1}^{m}\log P_\theta(y_t\mid p,y_{<t}).
$$

这是因果语言模型的下一个 Token 预测。同一条样本虽然包含完整答案，预测第一个答案 Token 时只利用 Prompt，预测后续答案 Token 时可以利用前面给定的答案 Token。训练时这种用真实前缀预测下一步的方式叫 **teacher forcing**。

## 4. `EvalSidDataset.pre()`：用提前返回区分生成输入

构造函数的 `test` 默认值是 `False`，父类将其保存为 `self.test`。下面是评估类在构造完 Prompt 后的关键分支：

```python
if self.test:
    return {
        "input_ids": tokens,
        "attention_mask": attention_mask,

    }    

golden_tokens = self.tokenizer.encode(target_item, bos=False, eos=True)
input_prompt_len = len(tokens)
tokens = tokens + golden_tokens
```

当 `test=True` 时，代码在追加答案前返回。沿用上例，生成输入为 `[10, 11, 12, 13]`，返回值只有 Prompt 的 `input_ids` 与掩码。参考答案仍在原 CSV 的 `item_sid`，可用于事后对照。若传的是 test 文件，却漏设 `test=True`，分支不会提前返回，后面的 `tokens = tokens + golden_tokens` 仍会追加答案。**文件路径决定读哪批数据，模式开关决定返回什么。**

业务上，训练需要参考答案提供监督。生成式评估需要模型自己生成下一件商品。如果错误地给模型追加了参考答案，评估便无法衡量它根据历史独立预测的能力。

## 5. `SidItemFeatDataset`：SID 与标题的双向对应

这段源码按相同的商品 ID 连接两个 JSON 文件：

```python
for item_id, sids in self.indices.items():
    if item_id in self.item_feat:
        title = self.item_feat[item_id]['title']
        # Concatenate all semantic IDs as the key
        if sids:
            combined_sid = ''.join(sids)
            self.sid2title[combined_sid] = title
            self.title2sid[title] = combined_sid
```

`self.indices` 保存商品 ID 与 SID Token 列表，`self.item_feat` 保存商品 ID 与标题等元数据。`''.join(sids)` 把同一商品的三级 Token 拼成完整 SID。随后分别遍历两个字典，构造 SID 作为输入、标题作为答案的样本，以及标题作为输入、SID 作为答案的样本。

**字典的一个键只保存一个值。** 若先执行 `sid2title[S] = "绿色耗材"`，再执行 `sid2title[S] = "棕色耗材"`，最后查到的是棕色耗材。反过来，同标题对应不同 SID 时，`title2sid` 也可能覆盖。Day 6 用 `append()` 收集重复组的全部成员。这里用字典赋值，这正是完整 SID 碰撞可能影响下游标题样本的地方。

## 6. 仓库测试：模拟分词、准备数据、看断言

`data_test.py` 的模拟分词器：

```python
class MockTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 3
        self.bos_token_id = 2

    def encode(self, text, bos=False, eos=False):
        # Simple mock encoding - just return list of integers based on text length
        tokens = list(range(10, 10 + min(len(text), 50)))  # Limit to 50 tokens max
        if bos:
            tokens = [self.bos_token_id] + tokens
        if eos:
            tokens = tokens + [self.eos_token_id]
        return tokens
```

正文部分根据字符数从 10 开始生成整数，最多 50 个。不同文本可以得到同样的模拟编号。这个对象让 Dataset 的编码步骤可以运行，正式模型词表中的 SID 注册情况需要单独验证。注意仓库的 Dataset 还包了一层 `Tokenizer`，它按调用参数管理最终序列的 BOS、EOS。

`TestDataModule.setUpClass()` 准备共用的模拟分词器、两行临时 CSV 和小型元数据、SID 索引 JSON。三个重点测试是：

```python
def test_SidSFTDataset_initialization(self):
    """Test SidSFTDataset initialization"""
    dataset = SidSFTDataset(
        train_file=self.csv_file,
        tokenizer=self.tokenizer,
        max_len=128,
        sample=1,
        seed=0,
        category="games"
    )
    self.assertEqual(len(dataset), 1)
    self.assertTrue(hasattr(dataset, 'inputs'))

def test_EvalSidDataset_initialization(self):
    """Test SidItemFeatDataset initialization"""
    dataset = EvalSidDataset(
        train_file=self.csv_file,
        tokenizer=self.tokenizer,
        max_len=128,
        sample=1,
        seed=0,
        category="games"
    )

    self.assertEqual(len(dataset), 1)
    self.assertTrue(hasattr(dataset, 'inputs'))

def test_SidItemFeatDataset_initialization(self):
    """Test SidItemFeatDataset initialization"""
    dataset = SidItemFeatDataset(
        item_file=self.item_file,
        index_file=self.index_file,
        tokenizer=self.tokenizer,
        max_len=128,
        sample=2,
        seed=0
    )
    self.assertGreaterEqual(len(dataset), 2)  # Should have at least 2 samples (sid2title and title2sid)
    self.assertTrue(hasattr(dataset, 'inputs'))
```

| 测试 | 实际断言 | 还需独立验证 |
|---|---|---|
| `test_SidSFTDataset_initialization()` | 抽样后长度为 1，存在 `inputs` 属性 | 输入和答案分界、标签内容、真实历史顺序 |
| `test_EvalSidDataset_initialization()` | 抽样后长度为 1，存在 `inputs` 属性 | 测试没有设置 `test=True`，需要单独覆盖生成分支 |
| `test_SidItemFeatDataset_initialization()` | 至少 2 个样本，存在 `inputs` 属性 | 每一对 SID 与标题是否正确，重复键是否被覆盖 |

`hasattr()` 检查属性存在，不读取其内容。临时 CSV 用于验证 Dataset 初始化，真实 Amazon 文件的完整性另行验证。你在本地执行 `python data_test.py -v` 得到 **14 项通过**。Pandas 切片赋值提醒和模拟序列截断提示都没有成为这次运行的测试失败。

## 7. 真实数据对齐：用 ID 查期望值，按历史位置比较

`validate_sid_alignment.py` 的核心方法是以 `index.json` 为参考映射，以 `item.json` 核对元数据，逐行遍历 train、valid、test。下面截取历史列表解析完成后的配对逻辑：

```python
if len(parsed) == 2:
    ids, sids = parsed["history_item_id"], parsed["history_item_sid"]
    if len(ids) != len(sids):
        issue(line, "history", "history_length_mismatch", expected=len(ids), actual=len(sids))
    history_count += min(len(ids), len(sids))
    for position, (item_id, sid) in enumerate(zip(ids, sids), start=1):
        check_item(line, f"history[{position}]", item_id, sid)
```

用 \(g(i)\) 表示将商品 ID \(i\) 在索引中查到的 SID Token 拼接后的完整字符串。设历史 ID 序列为 \(h_1,\ldots,h_n\)，CSV 的历史 SID 为 \(s_1,\ldots,s_m\)，目标 ID 和目标 SID 为 \(i^*\) 与 \(s^*\)。映射一致需要

$$
n=m,\qquad s_j=g(h_j)\quad(1\le j\le n),\qquad s^*=g(i^*).
$$

还需检查相关商品 ID 能查到元数据、编码层数和层级顺序正确。代码在 `zip()` 前另查长度，因为 `zip()` 只遍历到较短一边的末尾。位置从 1 开始记录，便于报告「历史第几件」错位。两条历史 SID 互换后，集合内容可能完全相同，只有按位置比较才能发现。

| 本地全量范围 | 检查行数 | 异常行数 |
|---|---:|---:|
| train | 36,259 | 0 |
| valid | 4,532 | 0 |
| test | 4,533 | 0 |
| 合计 | 45,324 | 0 |

索引采用三级 SID，结构异常条目为 0。**零对齐异常与 Day 6 的 0.4341% 碰撞率可以同时成立。** 两个商品共享 SID 时，只要交互 CSV 忠实记录各自对应的映射，仍会通过对齐检查。对齐检查能发现同一条记录中 ID 与 SID 的错配，但不会重建原始交互发生时间，也不会检验推荐效果。

面试时可用一句话串起两天工作：先在商品目录上审计 SID 的覆盖率与碰撞，再在三个真实交互划分中按目标和历史位置交叉校验商品 ID、SID 与元数据。
