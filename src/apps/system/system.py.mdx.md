# system.py DOX

> *`src/apps/system/` acts as the "Central Resource Bank & Hardware Control Plane":*
> *It remains completely agnostic to specific business applications (speech-to-text, LLM inference, CV, document parsing).*
> *It monitors host CPU, RAM, cgroup limits, and multi-tier GPU health (`pynvml` → `nvidia-smi` → Linux DRM), enforces configuration-driven ceilings from `env/.system`, and issues atomic multi-dimensional capacity permits (`ResourcePermit` + `ResourceLease`).*

## Purpose

- Own the `src/apps/system` platform resource substrate and hardware control plane.
- Detect host CPU topology (physical, logical, cgroup v2 quota, EWMA utilization), memory (total, available, swap, cgroup v2, process-tree RSS), and GPU hardware (`pynvml` primary → `nvidia-smi` fallback incl. WSL2 `/usr/lib/wsl/lib` → Linux DRM sysfs fallback, zero `torch` import).
- Enforce configuration-driven resource caps (`Settings.SYSTEM_*`, hot-reloaded at runtime from `env/.system` with atomic Pydantic validation) and fair-share allocation across `UserTier` (`GUEST`, `REGISTERED`, `PREMIUM`) and `LoadLevel` (`NORMAL`, `ELEVATED`, `CRITICAL`, `EMERGENCY`) with damped de-escalation hysteresis.
- Prevent CPU/RAM/GPU/VRAM oversubscription via an atomic resource ledger (`LeaseTracker`) and per-loop FIFO waiter wakeup (`ResourceGovernor`).
- Maintain closed-loop hardware device circuit breakers (`HardwareCircuitBreaker`) so failing GPU devices automatically downgrade hybrid workloads to CPU.
- Emit structured lifecycle observability into `logs/system.log`.

## Ownership

- `src/apps/system/manager.py` owns the public facade and lifecycle orchestrator (`SystemManager`, `get_system_manager()`).
- `src/apps/system/helpers/` owns isolated sub-engine workers:
  - `gpu_detector.py` — `GpuDetector` (`pynvml` → `nvidia-smi` → Linux DRM + clean shutdown).
  - `probe.py` — `HardwareProbe` (non-blocking sampler, CPU warmup/EWMA, process-tree RSS, cgroups v2, SHA-256 hardware fingerprint, and `weakref.WeakKeyDictionary` event loop locks).
  - `profiler.py` — `HardwareProfiler` (config-driven thresholds, hysteresis `LoadLevel`, orthogonal `GpuHealthState`).
  - `budget.py` — `ResourceBudgetCalculator` & `PermitAllocationDecision` (usable ceilings and fair-share multi-dimensional permit calculation).
  - `allocator.py` — `ResourceAllocator` (domain-agnostic seeded workload profiles: `compute`, `io`, `audio`, `ml`, `gpu` + `sync_from_settings()`).
  - `lease_tracker.py` — `LeaseTracker` (atomic multi-dimensional ledger accounting for slots/threads/RAM/GPU sessions/VRAM + TTL reaping).
  - `governor.py` — `ResourceGovernor` (single-step atomic `acquire_resource_permit`, in-place waiter deque cleanup, unified `evaluate_state()`, and RAM starvation 503 guard).
  - `circuit_breaker.py` — `HardwareCircuitBreaker` (CLOSED/OPEN/HALF_OPEN device state machine + `reset_all()` + `list_states()`).
  - `validator.py` — Canonical sync `HardwareValidator` & `ResourceValidator`.
- `src/apps/system/schema/` owns strict Pydantic v2 models:
  - `hardware.py`: `GpuBackend`, `GpuHealthState`, `CpuTelemetry`, `RamTelemetry`, `GpuDeviceTelemetry`, `GpuTelemetry`, `HardwareTelemetrySnapshot`.
  - `resource.py`: `UserTier`, `LoadLevel`, `WorkloadType` (`COMPUTE`, `IO`, `AUDIO`, `ML`, `GPU`), `TokenType`, `WorkloadProfile`, `ResourceLease`, `ResourcePermit`, `PermitRequest`, `ResourceCapacity`, `ThrottlingStatus`, `LeaseReapReport`, `ThreadBudgetDecision`, `SystemResourceBudget`, `LedgerCommitmentSnapshot`.
  - `breaker.py`: `CircuitState`, `DeviceCircuitState`.
  - `status.py`: `SystemStatusSnapshot`.

## Verification

- AST architecture compliance linter (`0 violations`):
  ```bash
  human-skills '{"tool_name": "linter", "tool_args": {"scan_path": "src/apps/system"}}'
  ```
- Targeted system test suite:
  ```bash
  PYTHONPATH=. pytest tests/test_system_manager.py -v --durations=0
  ```
