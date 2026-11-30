"""Rebuild historical base prompts through official TRAIN tools; no dataset copy."""
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'source'))
from repair_prompt import messages


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_public_base(base):
    document = json.loads((HERE / 'public_base_manifest.json').read_text(encoding='utf8'))
    for name, info in document['files'].items():
        path = Path(base) / name
        if not path.is_file() or path.stat().st_size != info['bytes'] or sha(path) != info['sha256']:
            raise ValueError('Public base/tokenizer file differs from recorded bytes: ' + name)


def base_examples(course_root):
    course_root = Path(course_root).resolve()
    sys.path[:0] = [str(course_root), str(course_root / 'deps')]
    from mp3_sql.common import load_bank, read_jsonl
    from mp3_sql.environment import Episode, Tools
    rows, manifest, folder = load_bank('train', course_root / 'mp3_sql/data')
    record = json.loads((HERE / 'base_prefix_recipes.json').read_text(encoding='utf8'))
    if sha(folder / 'train.jsonl') != record['train_bank_sha256'] or sha(folder / 'train_memory.jsonl') != record['train_memory_sha256']:
        raise ValueError('Original course TRAIN files do not match the recorded dataset')
    memory = {item['id']: item['gold_sql'] for item in read_jsonl(folder / 'train_memory.jsonl')}
    assert len(rows) == len(record['recipes']) == 480
    tools = Tools(folder, manifest)
    for index, (row, recipe) in enumerate(zip(rows, record['recipes'])):
        assert row['id'].startswith('train-')
        episode, hints = Episode(row, tools), []
        for action in recipe['actions']:
            if action == 'draft':
                episode.step({'tool': 'check', 'sql': row['issue_sql']})
            elif action == 'hint':
                episode.step({'tool': 'repair_hint'})
                hints = episode.trace[-1]['observation']
            elif action == 'schema':
                episode.step({'tool': 'schema'})
            elif type(action) is int and 0 <= action < len(hints):
                episode.step({'tool': 'check', 'sql': hints[action]})
            else:
                raise ValueError('Invalid historical action index')
        assert episode.trace[-1]['tool'] == 'schema'
        observation = {**row, 'task': {'question': row['question']}, 'history': episode.trace[:-1]}
        chat = messages(observation, episode.trace[-1]['observation'])
        actual = hashlib.sha256(json.dumps(chat, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        if actual != recipe['prompt_sha256']:
            raise ValueError('Reconstructed training prompt differs at row ' + str(index))
        yield chat, memory[row['id']]
