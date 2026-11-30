"""Run the frozen live agent against the original DASE7506 MP3 distribution."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def check_files(directory, expected):
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file() or sha(path) != digest:
            raise SystemExit(f"Missing file or SHA-256 mismatch: {path}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Local Qwen/Qwen3-0.6B at the pinned revision")
    parser.add_argument("--adapter", type=Path, help="Directory containing the two extracted adapter files")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, help="New or empty experiment directory")
    parser.add_argument("--deps-dir", type=Path, help="Optional location of preinstalled SQLGlot or other pinned dependencies")
    parser.add_argument("--score-only", action="store_true", help="Replay the frozen prediction file through the official scorer")
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 12):
        parser.error("Use Python 3.11 or 3.12")
    if not args.score_only and (not args.base or not args.adapter):
        parser.error("Full prediction requires --base and --adapter")
    official = args.official_root.resolve()
    expected = read_json(PACKAGE / "outputs" / (args.split + "-score.json"))
    frozen_predictions = PACKAGE / "outputs" / (args.split + ".json")
    if sha(frozen_predictions) != expected["predictions_sha256"]:
        raise SystemExit("Archived predictions differ from the frozen score record")
    hashes = read_json(PACKAGE / "verification/runtime-sha256.json")
    check_files(official / "mp3_sql", hashes["official"])
    check_files(PACKAGE / "submission", hashes["submission"])
    if not args.score_only:
        check_files(args.base.resolve(), hashes["base"])
        check_files(args.adapter.resolve(), hashes["adapter"])
    default_output = PACKAGE.parent / ("mp3-replay-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    output = (args.output_dir or default_output).resolve()
    if output == official or output.is_relative_to(official / "mp3_sql") or output == PACKAGE or output.is_relative_to(PACKAGE):
        raise SystemExit("Choose an output directory outside the submission and official framework")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit(f"Output directory must be empty: {output}")
    paths = [str(PACKAGE / "submission"), str(official)]
    if args.deps_dir: paths.append(str(args.deps_dir.resolve()))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               PYTHONHASHSEED="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MP3_MODEL_DEVICE="cpu",
               MP3_MODEL_LOG=str(output / (args.split + "-completions.jsonl")),
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               TOKENIZERS_PARALLELISM="false")
    if not args.score_only:
        env.update(MP3_BASE_MODEL=str(args.base.resolve()), MP3_ADAPTER_DIR=str(args.adapter.resolve()))
    executable = [sys.executable, "-B", "-X", "utf8", "-m"]
    predictions = frozen_predictions
    if not args.score_only:
        predictions = output / (args.split + ".json")
        subprocess.run(executable + ["mp3_sql.predict", "--split", args.split,
            "--workers", "1", "--method", str(PACKAGE / "submission/submission.py"),
            "--checkpoint", str(PACKAGE / "submission/live_config.json"), "--output", str(predictions)],
            cwd=official, env=env, check=True)
    score_path = output / (args.split + "-score.json")
    subprocess.run(executable + ["mp3_sql.score", "--split", args.split, "--workers", "4",
        "--predictions", str(predictions), "--output", str(score_path)], cwd=official, env=env, check=True)
    result = read_json(score_path)
    assert result["predictions_sha256"] == sha(predictions)
    record = {"split": args.split, "score_only": args.score_only, "n": result["n"],
        "correct": result["correct"], "accuracy": result["accuracy"],
        "original_correct": expected["correct"], "same_per_question": result["per_question"] == expected["per_question"],
        "predictions_sha256": sha(predictions), "original_predictions_sha256": expected["predictions_sha256"],
        "score_sha256": sha(score_path), "original_score_sha256": sha(PACKAGE / "outputs" / (args.split + "-score.json"))}
    if not args.score_only:
        record["same_prediction_rows"] = read_json(predictions)["predictions"] == read_json(frozen_predictions)["predictions"]
    (output / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))
    if result["correct"] != expected["correct"] or result["n"] != expected["n"]:
        raise SystemExit("Score differs from the archived result; see verification.json")

if __name__ == "__main__":
    main()

