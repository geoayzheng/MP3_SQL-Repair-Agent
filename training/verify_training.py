"""Verify records and reconstruct data; never instantiate a model or optimize."""
import argparse
import json
from pathlib import Path
import random
import sys
sys.dont_write_bytecode = True
from training_data import HERE, base_examples, sha, verify_public_base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--course-root', type=Path, required=True)
    parser.add_argument('--base', type=Path, help='Optionally verify public file hashes and tokenize the selected 960 pairs')
    args = parser.parse_args()
    pairs = list(base_examples(args.course_root))
    source = args.course_root / 'mp3_sql/data'
    gold = {item['id']: item['gold_sql'] for item in (json.loads(line) for line in (source / 'train_memory.jsonl').read_text(encoding='utf8').splitlines())}
    augmentation = [json.loads(line) for line in (HERE / 'data/adapter_augmentation.jsonl').read_text(encoding='utf8').splitlines()]
    choices = [json.loads(line) for line in (HERE / 'data/preference_augmentation.jsonl').read_text(encoding='utf8').splitlines()]
    assert len(pairs) == 480 and len(augmentation) == 719 and len(choices) == 584
    assert all(row['source_split'] == 'train' and row['source_task_id'] in gold and row['gold_sql'] == gold[row['source_task_id']] for row in augmentation)
    assert all(row['source_split'] == 'train' and row['source_task_id'] in gold and row['source_gold_sql'] == gold[row['source_task_id']] for row in choices)
    assert all(row['target'] in ('A', 'B') for row in choices)
    logs = json.loads((HERE / 'records/run2-epoch-1.json').read_text(encoding='utf8'))
    assert sha(HERE / 'data/adapter_augmentation.jsonl') == logs['augmentation_sha256']
    assert sha(HERE / 'data/preference_augmentation.jsonl') == logs['choice_sha256']
    random.Random(31).shuffle(augmentation)
    random.Random(41).shuffle(choices)
    selected = pairs + [(row['chat'], row['gold_sql']) for row in augmentation[:240]] + [(row['chat'], row['target']) for row in choices[:240]]
    summary = {'original_base_prompts_reconstructed_and_hash_matched': len(pairs), 'augmentation_records': len(augmentation),
               'choice_records': len(choices), 'selected_run1_pairs': len(pairs), 'selected_run2_pairs': len(selected),
               'validation_or_test_training_records': 0, 'optimizer_steps_executed': 0, 'model_weights_loaded': False}
    if args.base:
        verify_public_base(args.base)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
        lengths, retained = [], 0
        for chat, target in selected:
            prefix = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            answer = tokenizer.encode(' '.join(target.split()), add_special_tokens=False) + [tokenizer.eos_token_id]
            lengths.append((len(prefix) + len(answer), len(answer)))
            retained += len(prefix) + len(answer) <= 2700 and len(answer) <= 900
        assert retained == logs['rows'] == 960
        summary.update({'verified_public_base_files': True, 'tokenizer_only_loaded': True, 'retained_after_original_token_limits': retained,
                        'max_total_tokens': max(value[0] for value in lengths), 'max_target_tokens': max(value[1] for value in lengths)})
    for path in HERE.rglob('*.py'):
        compile(path.read_text(encoding='utf8'), str(path), 'exec')
    assert not any(path.suffix in ('.safetensors', '.bin', '.pt', '.pth') for path in HERE.rglob('*'))
    (HERE / 'records/bundle_verification.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
