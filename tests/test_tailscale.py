import asyncio
import sys

import pytest

from src.helpers import tailscale


@pytest.mark.asyncio
async def test_run_tailscale_cmd_preserves_output_on_timeout(monkeypatch):
    real_exec = asyncio.create_subprocess_exec

    async def fake_exec(program, *args, **kwargs):
        script = (
            "import sys, time; "
            "print('Funnel is not enabled. Visit https://login.tailscale.com/f/funnel?node=abc', flush=True); "
            "print('waiting for approval', file=sys.stderr, flush=True); "
            "time.sleep(10)"
        )
        return await real_exec(sys.executable, "-c", script, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    rc, out, err = await tailscale.run_tailscale_cmd(["funnel", "--bg", "8030"], timeout=0.3)

    assert rc == -1
    assert "https://login.tailscale.com/f/funnel?node=abc" in out
    assert "timed out after 0.3s" in err
    assert "waiting for approval" in err
    assert "https://login.tailscale.com/f/funnel?node=abc" in err


@pytest.mark.asyncio
async def test_ensure_tailscale_funnel_uses_yes_and_timeout(monkeypatch):
    calls: list[tuple[list[str], float]] = []

    async def fake_run(args: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
        calls.append((args, timeout))
        return 0, "Available on the internet", ""

    monkeypatch.setattr(tailscale, "run_tailscale_cmd", fake_run)

    ok = await tailscale.ensure_tailscale_funnel(8030, 10000)

    assert ok is True
    assert calls == [(["funnel", "--bg", "--yes", "--https=10000", "8030"], 30.0)]


@pytest.mark.asyncio
async def test_ensure_tailscale_funnel_fallback_without_yes(monkeypatch):
    calls: list[list[str]] = []

    async def fake_run(args: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
        calls.append(args)
        if "--yes" in args:
            return 2, "", "flag provided but not defined: -yes"
        return 0, "ok", ""

    monkeypatch.setattr(tailscale, "run_tailscale_cmd", fake_run)

    ok = await tailscale.ensure_tailscale_funnel(8030, 443)

    assert ok is True
    assert calls == [
        ["funnel", "--bg", "--yes", "8030"],
        ["funnel", "--bg", "8030"],
    ]
