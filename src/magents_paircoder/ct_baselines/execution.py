"""Use the frozen CPU environment and corrected APPS comparison rules."""
import os


def apps_training_verifier(contexts):
    from magents_paircoder.verifier_config import CPU_PYTHON,CPU_LIBRARY_PATH
    from magents_paircoder.external_review import ExternalVerifier,CachedVerifier
    os.environ['EDP_EXTERNAL_CPU_LIBRARY_PATH']=str(CPU_LIBRARY_PATH)
    tasks={context.task_id:context.task for context in contexts}
    if any(task is None for task in tasks.values()):raise ValueError('normalized training task required')
    return CachedVerifier(ExternalVerifier(tasks,5.,CPU_PYTHON))
