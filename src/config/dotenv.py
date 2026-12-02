import os
import re

from . import files

_DOTENV_PATH = ".env"


def parse_env_dict(path: str = _DOTENV_PATH) -> dict[str, str]:
    if not files.exists(path):
        return {}
    parsed: dict[str, str] = {}
    for line in files.read_text(path).splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#") or "=" not in clean:
            continue
        key, _, value = clean.partition("=")
        parsed[key.strip()] = value.strip().strip('"').strip("'")
    return parsed


def sync_process_env(key: str, value: str) -> None:
    os.environ[key] = value


def get_process_env() -> dict[str, str]:
    return dict(os.environ)


def load_dotenv(path: str = _DOTENV_PATH) -> None:
    for key, value in parse_env_dict(path).items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")


def set_value(key: str, value: str, path: str = _DOTENV_PATH) -> None:
    content = files.read_text(path) if files.exists(path) else ""
    lines = content.splitlines()
    found = False
    new_lines = []
    for line in lines:
        if re.match(rf"^\s*{re.escape(key)}\s*=", line):
            new_lines.append(f"{key}={value}")
            found = True
        else:
            new_lines.append(line)
    if not found:
        new_lines.append(f"{key}={value}")
    files.write_text(path, "\n".join(new_lines) + "\n")
    load_dotenv(path)


def get_value(key: str, default: str = "") -> str:
    load_dotenv()
    return os.environ.get(key, default)


def remove_value(key: str, path: str = _DOTENV_PATH) -> None:
    if not files.exists(path):
        return
    lines = files.read_text(path).splitlines()
    new_lines = [l for l in lines if not re.match(rf"^\s*{re.escape(key)}\s*=", l)]
    files.write_text(path, "\n".join(new_lines) + "\n")
