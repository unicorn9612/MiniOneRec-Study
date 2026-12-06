# MiniOneRec 仓库地图

第一周研究 Amazon Industrial and Scientific 类目，重点是数据怎样进入生成式推荐，以及怎样审计商品向量和预置 SID。传统推荐常对候选商品打分排序。MiniOneRec 的生成式路径把商品表示成若干离散 SID Token，将下一个商品的预测转为生成一串 Token。

| 文件或目录 | 在技术路线中的作用 | 第一周验证范围 |
|---|---|---|
| `data/amazon18_data_process.py` | 筛选交互和商品，按时间构造历史与目标样本，输出商品元数据和交互划分 | 梳理 Amazon 数据处理流程 |
| `rq/text2emb/amazon_text2emb.py` | 整理标题与描述，调用预训练文本模型，对有效位置做平均池化，保存商品向量 | 复核向量生成逻辑，审计仓库预置向量 |
| `rq/rqvae.py` | RQ-VAE 训练入口，准备数据并调用训练器 | 梳理入口与模型类的关系 |
| `rq/models/rqvae.py`、`rq/models/rq.py`、`rq/models/vq.py` | 编码、逐级量化、重建与取 SID | 手算残差，实跑 32 件商品验证张量形状 |
| `rq/trainer.py`、`rq/generate_indices.py`、`rq/rqkmeans_constrained.py` | 训练与碰撞统计、SID 导出、另一条约束量化路线 | 核对碰撞率定义和导出后缀的影响 |
| `convert_dataset.py` | 按商品 ID 把 SID 和标题加到交互序列，生成 CSV | 核对生成结果中的逐位置映射 |
| `data.py`、`data_test.py` | 构造 prompt、目标 labels 和商品标题对齐样本，并测试 Dataset 初始化 | 读相关类与测试，本地仓库测试通过 14 项 |
| `sft.py`、`rl.py`、`evaluate.py` | 监督微调、强化学习及离线评估入口 | 了解各阶段职责 |

技术路线图以两条数据支路开始，在 CSV 构造阶段合流：

```mermaid
flowchart TD
    A["Amazon 商品元数据"] --> B["文本向量"]
    B --> C["多级量化与 SID 导出"]
    D["Amazon 用户交互"] --> E["历史与目标商品 ID"]
    C --> F["按商品 ID 生成交互 CSV"]
    E --> F
    F --> G["Dataset 构造 Prompt 与标签"]
    G --> H["SFT / RL 与离线评估"]
```

商品 ID 是跨文件关联的键。SID 是商品的离散编码。标题是通过同一商品 ID 查询的文本属性。CSV 的历史顺序用于表达用户的先后行为，生成评估时通过 Dataset 的 `test=True` 分支避免把参考答案追加到输入。
