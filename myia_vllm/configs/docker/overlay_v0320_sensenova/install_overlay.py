"""Install the five reviewed experimental files and registry entries in an image."""
from pathlib import Path
from shutil import copyfile
import sysconfig

root = Path(sysconfig.get_paths()['purelib']) / 'vllm'
source = Path('/overlay/vllm')
files = sorted(source.rglob('*.py'))
assert len(files) == 5
for p in files:
    target = root / p.relative_to(source)
    assert target.parent.is_dir() and not target.exists(), target
    copyfile(p, target)
    compile(target.read_text(encoding='utf-8'), str(target), 'exec')


def insert(path, anchor, addition):
    p = root / path
    text = p.read_text(encoding='utf-8')
    assert text.count(anchor) == 1, (path, anchor)
    text = text.replace(anchor, anchor + addition, 1)
    compile(text, str(p), 'exec')
    p.write_text(text, encoding='utf-8')


insert('transformers_utils/config.py', '_CONFIG_REGISTRY: dict[str, type[PreTrainedConfig]] = LazyConfigDict(\n', '    sensenova_loop="SenseNovaLoopConfig",\n')
insert('transformers_utils/configs/__init__.py', '_CLASS_TO_MODULE: dict[str, str] = {\n', '    "SenseNovaLoopConfig": "vllm.transformers_utils.configs.sensenova_loop",\n')
insert('model_executor/models/registry.py', '    "Qwen3_5ForConditionalGeneration": ("qwen3_5", "Qwen3_5ForConditionalGeneration"),\n', '    "Qwen3_5LoopForConditionalGeneration": ("sensenova_loop", "SenseNovaLoopForConditionalGeneration"),\n    "SenseNovaLoopForConditionalGeneration": ("sensenova_loop", "SenseNovaLoopForConditionalGeneration"),\n')
