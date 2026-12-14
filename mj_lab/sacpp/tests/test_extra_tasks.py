"""sacpp/envs/extra_tasks.py: task packages are imported when present and skipped when not, without Isaac Lab."""
import sys

from sacpp.envs import extra_tasks


def test_missing_package_is_skipped(monkeypatch):
    monkeypatch.setattr(extra_tasks, "TASK_PACKAGES", ("no_such_task_package_xyz.tasks",))
    assert extra_tasks.register() == []


def test_present_package_is_imported(tmp_path, monkeypatch):
    pkg = tmp_path / "fake_task_pkg"
    (pkg / "tasks").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tasks" / "__init__.py").write_text("REGISTERED = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(extra_tasks, "TASK_PACKAGES", ("fake_task_pkg.tasks",))
    assert extra_tasks.register() == ["fake_task_pkg.tasks"]
    assert sys.modules["fake_task_pkg.tasks"].REGISTERED
    assert "isaaclab" not in sys.modules
