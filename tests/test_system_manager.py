import pytest
from httpx import AsyncClient

from src.apps.system import CircuitState, GpuBackend, SystemManager, UserTier, get_system_manager

TEST_API_KEY = "test-secret-key-12345"


@pytest.mark.asyncio
async def test_system_manager_telemetry_and_permit_lifecycle():
    mgr = get_system_manager()
    snapshot = await mgr.get_snapshot_async(force_refresh=True)
    assert snapshot.cpu.logical_cores >= 1
    assert snapshot.ram.total_bytes > 0
    assert snapshot.ram.process_rss_bytes > 0
    assert snapshot.gpu is not None
    assert snapshot.gpu.backend in (GpuBackend.NVML, GpuBackend.NVIDIA_SMI, GpuBackend.DRM, GpuBackend.NONE)

    permit = await mgr.acquire_resource_permit("ml", job_id="test_job_1", user_tier=UserTier.PREMIUM, timeout=5.0)
    assert permit.job_id == "test_job_1"
    assert permit.allocated_threads >= 1
    assert permit.allocated_memory_mb >= 1
    assert mgr.get_ledger_snapshot().active_leases >= 1

    mgr.release_resource_permit(permit)
    assert permit.released is True
    assert mgr.get_ledger_snapshot().active_leases == 0


def test_device_circuit_breaker_trips_and_recovers():
    mgr = SystemManager()
    device = "cuda:test"
    assert mgr.can_execute_device(device) is True
    for _ in range(3):
        mgr.record_device_failure(device, reason="simulated CUDA fault")
    assert mgr.get_device_circuit(device) == CircuitState.OPEN
    assert mgr.can_execute_device(device) is False
    mgr.record_device_success(device)
    assert mgr.get_device_circuit(device) == CircuitState.CLOSED
    mgr.reset_all_circuits()


@pytest.mark.asyncio
async def test_system_status_endpoint_requires_auth(client: AsyncClient):
    res_unauth = await client.get("/system/status")
    assert res_unauth.status_code == 401

    res_auth = await client.get(
        "/system/status",
        headers={"Authorization": f"Bearer {TEST_API_KEY}"},
    )
    assert res_auth.status_code == 200
    data = res_auth.json()
    assert "hardware" in data
    assert "budget" in data
    assert "ledger" in data
    assert "device_circuits" in data
