from src.config import Settings, get_process_env, sys_is_dir


def inject_gpu_library_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(base_env) if base_env is not None else get_process_env()
    extra_dirs = [
        d.strip() for d in Settings.SYSTEM_GPU_LIB_DIRS.split(",")
        if d.strip() and sys_is_dir(d.strip())
    ]
    if not extra_dirs:
        return env
    current = env.get("LD_LIBRARY_PATH", "")
    existing = [p for p in current.split(":") if p]
    merged: list[str] = []
    for path_item in [*extra_dirs, *existing]:
        if path_item not in merged:
            merged.append(path_item)
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    return env

