#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${VENV_DIR:-.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

info() { echo -e "${CYAN}[INFO]${NC} $*"; }
ok()   { echo -e "${GREEN}[OK]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
fail() { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

trap 'fail "Setup failed at line $LINENO."' ERR

check_python() {
    command -v "$PYTHON_BIN" >/dev/null 2>&1 || fail "python3 not found. Install Python 3.10+ first."
    "$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), f"Python 3.10+ required, found {sys.version}"' \
        || fail "Python 3.10 or newer is required."
    ok "Python detected: $("$PYTHON_BIN" --version)"
}

install_os_deps() {
    local missing=()
    command -v ffmpeg >/dev/null 2>&1 || missing+=(ffmpeg)
    command -v fuser  >/dev/null 2>&1 || missing+=(psmisc)

    if ! "$PYTHON_BIN" -m ensurepip --version >/dev/null 2>&1; then
        missing+=(python3-venv)
    fi

    if [ ${#missing[@]} -eq 0 ]; then
        ok "OS dependencies already installed (ffmpeg, psmisc, python3-venv)"
        return
    fi

    info "Missing OS packages: ${missing[*]}"
    if command -v apt-get >/dev/null 2>&1; then
        local sudo_cmd=""
        if [ "$(id -u)" -ne 0 ]; then
            command -v sudo >/dev/null 2>&1 || fail "Run as root or install sudo to install: ${missing[*]}"
            sudo_cmd="sudo"
        fi
        info "Installing OS packages via apt-get..."
        $sudo_cmd apt-get update -qq
        $sudo_cmd apt-get install -y "${missing[@]}"
        ok "OS packages installed: ${missing[*]}"
    else
        warn "apt-get not available. Please install manually: ${missing[*]}"
    fi
}

detect_nvidia_smi() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        command -v nvidia-smi
    elif [ -x /usr/lib/wsl/lib/nvidia-smi ]; then
        echo "/usr/lib/wsl/lib/nvidia-smi"
    else
        echo ""
    fi
}

resolve_torch_index() {
    local smi_bin
    smi_bin="$(detect_nvidia_smi)"
    if [ -z "$smi_bin" ]; then
        echo "cpu|https://download.pytorch.org/whl/cpu"
        return
    fi

    local cuda_ver
    cuda_ver="$("$smi_bin" 2>/dev/null | sed -n 's/.*CUDA[^:]*Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -n 1 || true)"
    local major="${cuda_ver%%.*}"
    local minor="${cuda_ver#*.}"
    minor="${minor%%.*}"

    if [ -n "$major" ] && [ "$major" -ge 13 ]; then
        echo "cuda($cuda_ver)|https://download.pytorch.org/whl/cu128"
    elif [ -n "$major" ] && [ "$major" -eq 12 ] && [ -n "$minor" ] && [ "$minor" -ge 8 ]; then
        echo "cuda($cuda_ver)|https://download.pytorch.org/whl/cu128"
    elif [ -n "$major" ] && [ "$major" -eq 12 ] && [ -n "$minor" ] && [ "$minor" -ge 6 ]; then
        echo "cuda($cuda_ver)|https://download.pytorch.org/whl/cu126"
    else
        echo "cuda(${cuda_ver:-12.4})|https://download.pytorch.org/whl/cu124"
    fi
}

setup_venv() {
    if [ ! -x "$VENV_DIR/bin/python" ]; then
        info "Creating virtual environment at $VENV_DIR..."
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    else
        ok "Reusing existing virtual environment at $VENV_DIR"
    fi
    VENV_PY="$SCRIPT_DIR/$VENV_DIR/bin/python"
    if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
        info "Bootstrapping pip inside $VENV_DIR..."
        "$VENV_PY" -m ensurepip --upgrade >/dev/null
    fi
    "$VENV_PY" -m pip install --upgrade pip setuptools wheel >/dev/null
    ok "pip ready inside $VENV_DIR"
}

install_python_deps() {
    local torch_spec target_mode torch_url
    torch_spec="$(resolve_torch_index)"
    target_mode="${torch_spec%%|*}"
    torch_url="${torch_spec#*|}"

    local need_torch=1
    if "$VENV_PY" -c "import torch; import sys; sys.exit(0 if ('${target_mode}' == 'cpu' or torch.cuda.is_available()) else 1)" >/dev/null 2>&1; then
        ok "PyTorch already installed with matching backend ($target_mode)"
        need_torch=0
    fi

    if [ "$need_torch" -eq 1 ]; then
        info "Installing PyTorch for $target_mode from $torch_url..."
        "$VENV_PY" -m pip install torch --index-url "$torch_url"
        ok "PyTorch installed ($target_mode)"
    fi

    info "Installing project dependencies from requirements.txt..."
    "$VENV_PY" -m pip install -r requirements.txt
    ok "All Python dependencies installed"
}

prepare_workspace() {
    mkdir -p data/models/hf data/models/whisper data/tmp logs env
    if [ -f .env ]; then
        ok "Existing .env preserved (untouched)"
    elif [ -f .env.example ]; then
        cp .env.example .env
        warn "Created .env from .env.example — remember to update API_KEY!"
    else
        fail "Missing both .env and .env.example"
    fi
}

verify_install() {
    info "Running smoke verification..."
    PYTHONPATH="$SCRIPT_DIR" "$VENV_PY" -c '
import fastapi, uvicorn, torch, transformers, accelerate, safetensors, whisper, noisereduce, psutil
from src.config import Settings
from src.apps.system import get_system_manager
mgr = get_system_manager()
snap = mgr.get_snapshot(force_refresh=True)
print(f"  Torch      : {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
print(f"  Transformers: {transformers.__version__}")
print(f"  Model      : {Settings.DEFAULT_MODEL}")
print(f"  Cache Dir  : {Settings.model_cache_dir}")
print(f"  CPU / RAM  : {snap.cpu.logical_cores} cores / {snap.ram.total_bytes // (1024**2)} MB")
if snap.gpu and snap.gpu.is_available:
    print(f"  GPU        : {snap.gpu.name} ({snap.gpu.free_vram_bytes // (1024**2)}/{snap.gpu.total_vram_bytes // (1024**2)} MB free)")
else:
    print("  GPU        : None (CPU mode)")
'
    ok "Smoke verification passed!"
}

main() {
    info "=== Bangla Whisper STT Setup ==="
    check_python
    install_os_deps
    setup_venv
    install_python_deps
    prepare_workspace
    verify_install

    echo ""
    ok "Setup complete! Start the server with:"
    echo "    source $VENV_DIR/bin/activate && python main.py"
    echo "  or directly:"
    echo "    $VENV_DIR/bin/python main.py"
}

main "$@"
