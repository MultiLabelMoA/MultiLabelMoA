"""五轮运行的文件及配置契约。"""
import hashlib
import json


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_frozen(run_dir):
    path = run_dir / 'frozen_iteration_config.json'
    if digest(path) != path.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('冻结配置摘要不符')
    return read_json(path)
