"""실험 경로·설정·로그. 서버/코랩 공용이며 import 시 학습을 시작하지 않습니다."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shlex
import sys
import traceback

from ..paths import PROJECT_ROOT

DEFAULT_MODEL_CONFIG = "configs/ViTPose_base_ap10k_256x192.py"
CONTEXT_DEFAULTS = {
    "checkpoint": "checkpoints/split_base/ap10k.pth",
    "config": DEFAULT_MODEL_CONFIG,
    "data_root": "data/ap-10k", "species": ["horse"], "split_id": 1,
    "device": "auto", "threads": 1, "seed": 42,
}


def path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def portable(value):
    resolved = path(value)
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def read_json(value):
    return json.loads(Path(value).read_text(encoding="utf-8-sig"))


def write_json(destination, value):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, destination)


def sha256(value):
    digest = hashlib.sha256()
    with Path(value).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def load_settings(filename, defaults):
    settings = dict(defaults)
    if filename:
        loaded = read_json(path(filename))
        if not isinstance(loaded, dict):
            raise ValueError("실험 설정 JSON은 object여야 합니다.")
        unknown = set(loaded) - set(defaults)
        if unknown:
            raise ValueError("알 수 없는 설정 키: " + ", ".join(sorted(unknown)))
        settings.update(loaded)
    for name in ("threads", "seed", "split_id"):
        if isinstance(settings[name], bool) or not isinstance(settings[name], int):
            raise ValueError(name + " 설정은 정수여야 합니다.")
    if settings["threads"] <= 0 or settings["seed"] < 0 or settings["split_id"] not in (1, 2, 3):
        raise ValueError("threads/seed/split_id를 확인하세요.")
    species = settings["species"]
    if not isinstance(species, list) or not species or any(not isinstance(x, str) or not x.strip() for x in species):
        raise ValueError("species는 비어 있지 않은 문자열 목록이어야 합니다.")
    if "pruning_rate" in settings:
        rate = settings["pruning_rate"]
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 < rate < 1:
            raise ValueError("pruning_rate는 0과 1 사이여야 합니다.")
    for name in ("calibration_samples", "batch_size", "steps", "eval_every", "log_every"):
        if name in settings and (isinstance(settings[name], bool) or not isinstance(settings[name], int) or settings[name] <= 0):
            raise ValueError(name + " 설정은 양의 정수여야 합니다.")
    if "importance_samples" in settings:
        value = settings["importance_samples"]
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
            raise ValueError("importance_samples는 양의 정수 또는 null(전체)입니다.")
    for name in ("mask_lr", "beta_lr", "weight_decay"):
        if name in settings:
            value = settings[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (name != "weight_decay" and value == 0):
                raise ValueError(name + " 설정을 확인하세요.")
    if "lr_scheduler" in settings and settings["lr_scheduler"] not in ("none", "cosine"):
        raise ValueError("lr_scheduler는 none 또는 cosine입니다.")
    if "skip_attention" in settings and not isinstance(settings["skip_attention"], bool):
        raise ValueError("skip_attention은 true/false여야 합니다.")
    if not isinstance(settings["device"], str) or not settings["device"].strip():
        raise ValueError("device는 auto/cpu/cuda:0 등의 문자열이어야 합니다.")
    return settings


def source_hashes():
    files = [PROJECT_ROOT / "main.py"]
    for directory in (PROJECT_ROOT / "nuwa", PROJECT_ROOT / "tools"):
        if directory.exists():
            files.extend(directory.rglob("*.py"))
    return {portable(p): sha256(p) for p in sorted(set(files)) if p.is_file()}


def call_main(command):
    # bundled MMPose는 nuwa.paths를 통해 먼저 등록됩니다.
    entry = importlib.import_module("main")
    return entry.main(list(map(str, command)))


def print_commands(commands):
    for command in commands:
        print(shlex.join(["python", "main.py", *map(str, command)]))


def new_output(value):
    directory = path(value)
    directory.mkdir(parents=True, exist_ok=False)
    return directory


@contextmanager
def experiment_log(directory):
    class Tee:
        def __init__(self, console, handle):
            self.console, self.handle = console, handle

        def write(self, text):
            self.console.write(text)
            self.handle.write(text)
            self.flush()
            return len(text)

        def flush(self):
            self.console.flush()
            self.handle.flush()

        def isatty(self):
            return False

    with (Path(directory) / "experiment.log").open("w", encoding="utf-8") as handle:
        with redirect_stdout(Tee(sys.stdout, handle)), redirect_stderr(Tee(sys.stderr, handle)):
            yield


def run_guarded(directory, operation):
    """실패/중단을 기록하고 완료된 모델은 그대로 보존합니다."""
    previous_backend = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = "Agg"
    try:
        with experiment_log(directory):
            write_json(Path(directory) / "state.json", {"status": "running"})
            try:
                result = operation()
            except BaseException as error:
                write_json(Path(directory) / "state.json", {
                    "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    "error": str(error),
                })
                traceback.print_exc()
                raise
            write_json(Path(directory) / "state.json", {"status": "complete"})
            return result
    finally:
        if previous_backend is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = previous_backend
