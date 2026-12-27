"""Frozen defaults and identities shared by collection, fitting and evaluation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSION = "ct-baselines-apps1000-v2"
MODEL_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
MODEL = Path(os.environ.get("GAPCRIT_QWEN", Path.home()/".cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots"/MODEL_REVISION))
SOURCE = ROOT / 'artifacts/collection'
DATASET = ROOT / 'artifacts/benchmarks/apps1000.jsonl.gz'
RUN = ROOT / 'work/collection/baselines'
NATIVE = ROOT / 'work/collection/edp'
METHODS = ('cft', 'steer-sft', 'steer-dpo', 'rco', 'ctrl-sft', 'ctrl-grpo')
TEACHER_MODEL = 'MiniMax-M2.7'
STUDENT_BUDGET = 512
TEACHER_BUDGET = 4096
COMMON_SYSTEM = (
    '你是代码审查与修复指导助手。只依据题目、当前代码和公开执行证据生成EDP。'
    'E(concrete_evidence)区分可见事实与推断；D(root_cause)解释缺陷如何导致现象；'
    'P(repair_plan)给出保持约束与接口的修复指导。没有已确认缺陷时明确不确定性，允许保留当前实现，'
    '不要为了批评编造错误。公开测试通过不保证所有测试通过。不得虚构隐藏测试或输出完整代码。'
    '仅输出JSON，按顺序包含concrete_evidence、root_cause、repair_plan三个非空字符串，不输出其他字段。'
)
STEER_SYSTEM = (
    '你是代码任务的高层指导Reviewer。依据题目、当前代码和公开执行证据，简短指出观察、问题方向、'
    '恢复策略。只指导，不求解：禁止代码、命令、精确替换、具体技术方案、修改位置或替代算法处方。'
    '不要虚构错误，证据不足时说明不确定性；可以建议保留当前实现。'
    '只输出JSON：concrete_evidence、root_cause、repair_plan三个非空字符串，各1至2句。'
)


def system_for(method):
    if method not in METHODS:
        raise ValueError('unknown method: ' + str(method))
    return STEER_SYSTEM if method.startswith('steer-') else COMMON_SYSTEM


def training_defaults(method):
    if method not in METHODS:
        raise ValueError('unknown method')
    if method in ('cft', 'steer-sft', 'ctrl-sft'):
        return dict(lr=1e-4, epochs=8, accumulation=1, beta=0.0)
    return dict(lr=1e-6 if method != 'ctrl-grpo' else 1e-5,
                epochs=5 if method == 'rco' else (2 if method == 'ctrl-grpo' else 1),
                accumulation=8 if method == 'rco' else (4 if method == 'ctrl-grpo' else 1),
                beta=0.001 if method == 'ctrl-grpo' else 0.1)
