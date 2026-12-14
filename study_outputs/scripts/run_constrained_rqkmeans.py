
import sys
import runpy
from pathlib import Path

import k_means_constrained

# 项目根目录
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# 保存原始聚类模型类
OriginalKMeans = k_means_constrained.KMeansConstrained


# 只调整并行任务数量，不改变算法参数
def cpu_safe_kmeans(*args, **kwargs):

    kwargs["n_jobs"] = 1

    print(
        "[CPU resource override] n_jobs=1",
        flush=True
    )

    return OriginalKMeans(*args, **kwargs)


# 仅在本次 Python 进程中替换构造入口
k_means_constrained.KMeansConstrained = cpu_safe_kmeans

# 作者原始脚本
script_path = ROOT / "rq" / "rqkmeans_constrained.py"

# 正式实验参数
sys.argv = [
    str(script_path),
    "--root=study_outputs/day18/scratch",
    "--dataset=Industrial_and_Scientific",
    "--k=256",
    "--l=3",
    "--max_iter=100",
    "--seed=42",
    "--verbose"
]

print("=" * 60)
print("DAY18 Constrained RQ-KMeans")
print("Device: CPU")
print("n_jobs: 1")
print("n_init: 3 (author default)")
print("max_iter: 100")
print("Seed: 42")
print("Levels: 3")
print("Codebook size: 256")
print("=" * 60)

# 执行作者原始脚本
runpy.run_path(
    str(script_path),
    run_name="__main__"
)
