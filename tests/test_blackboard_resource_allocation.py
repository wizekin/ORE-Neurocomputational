from __future__ import annotations

from types import SimpleNamespace

from ore_blackboard.config import BlackboardPolicy
from ore_blackboard.contracts import BlackboardTaskRequest
from ore_blackboard.coordinator import BlackboardCoordinator
from ore_blackboard.resources import BlackboardResourceCoordinator
from ore_workspace.scheduler import ModuleScheduler


def test_resource_priorities_preserve_required_modules_and_defer_open_optional_circuits():
    policy = BlackboardPolicy(circuit_breaker_threshold=2)
    resources = BlackboardResourceCoordinator(policy, task_family="resource-test")
    try:
        resources.record_outcome("optional.open", False)
        resources.record_outcome("optional.open", False)

        plan = resources.prioritize_modules([
            {
                "module_id": "optional.open",
                "capabilities": ("optional.capability",),
                "mandatory": False,
                "relevance": 0.95,
            },
            {
                "module_id": "required.core",
                "capabilities": ("required.capability",),
                "mandatory": True,
                "relevance": 0.25,
            },
            {
                "module_id": "optional.healthy",
                "capabilities": ("optional.other",),
                "mandatory": False,
                "relevance": 0.75,
            },
        ])

        assert plan["module_order"][0] == "required.core"
        assert "optional.open" not in plan["module_order"]
        open_row = next(row for row in plan["modules"] if row["module_id"] == "optional.open")
        assert open_row["deferred"] is True
        assert open_row["deferred_reason"] == "optional module circuit breaker is open"
        assert plan["mandatory_modules_preserved"] is True
        assert plan["score_is_probability"] is False
    finally:
        resources.close()


class _Subscriptions:
    def __init__(self):
        self._items = {}

    def register(self, module_id, fields, *, sensitivity=None, threshold=0.0):
        self._items[module_id] = SimpleNamespace(threshold=threshold)

    def get(self, module_id):
        return self._items.get(module_id)

    def eligible(self, _magnitudes):
        return [("optional.low", 0.8), ("required.high", 0.7), ("optional.other", 0.9)]


class _Workspace:
    def __init__(self):
        self.subscriptions = _Subscriptions()
        self.event_bus = SimpleNamespace(subscribe=lambda *_args, **_kwargs: None)
        self.calls = []

    def snapshot(self):
        return SimpleNamespace()

    def publish(self, finding):
        return finding


def test_scheduler_applies_resource_order_and_global_activation_limit():
    workspace = _Workspace()
    scheduler = ModuleScheduler(max_workers=1, max_activations=3)
    try:
        scheduler.register_module(
            workspace, "optional.low", lambda _snapshot: workspace.calls.append("optional.low"),
            fields=("input",),
        )
        scheduler.register_module(
            workspace, "required.high", lambda _snapshot: workspace.calls.append("required.high"),
            fields=("input",),
        )
        scheduler.register_module(
            workspace, "optional.other", lambda _snapshot: workspace.calls.append("optional.other"),
            fields=("input",),
        )

        activations, _publications = scheduler.run_round(
            workspace,
            ("input",),
            {"input": 1.0},
            module_order=("required.high", "optional.other", "optional.low"),
            activation_limit=1,
        )

        assert workspace.calls == ["required.high"]
        assert activations[0].module_id == "required.high"
        assert activations[0].queued is True
        assert all(not item.queued for item in activations[1:])
        assert all(item.reason == "activation budget exhausted" for item in activations[1:])
    finally:
        scheduler.close()



def test_coordinator_marks_required_specialist_dependencies_as_mandatory():
    dependency = SimpleNamespace(module_id="required.dependency", required=True)
    root_manifest = SimpleNamespace(
        identity=SimpleNamespace(module_id="required.root"),
        capabilities=("capability.required",),
        dependencies=(dependency,),
    )
    dependency_manifest = SimpleNamespace(
        identity=SimpleNamespace(module_id="required.dependency"),
        capabilities=("capability.dependency",),
        dependencies=(),
    )
    optional_manifest = SimpleNamespace(
        identity=SimpleNamespace(module_id="optional.module"),
        capabilities=("capability.optional",),
        dependencies=(),
    )

    class _Specialist:
        def __init__(self, manifest):
            self._manifest = manifest

        def describe(self):
            return self._manifest

    class _ResourceCoordinator:
        def __init__(self):
            self.demands = None

        def prioritize_modules(self, demands):
            self.demands = demands
            return {
                "module_order": [item["module_id"] for item in demands],
                "modules": [],
                "mandatory_modules_preserved": True,
            }

    coordinator = BlackboardCoordinator.__new__(BlackboardCoordinator)
    coordinator.policy = BlackboardPolicy()
    coordinator.specialists = tuple(
        _Specialist(item)
        for item in (root_manifest, dependency_manifest, optional_manifest)
    )
    resources = _ResourceCoordinator()
    request = BlackboardTaskRequest(
        input="bounded task",
        goal="understand",
        required_capabilities=("capability.required",),
        optional_capabilities=(),
    )

    plan = coordinator._build_module_priority_plan(
        (("required.root", 0.8), ("required.dependency", 0.4), ("optional.module", 0.9)),
        request,
        resources,
    )

    mandatory = {
        item["module_id"] for item in resources.demands if item["mandatory"]
    }
    assert mandatory == {"required.root", "required.dependency"}
    assert plan["module_order"][:2] == ["required.root", "required.dependency"]
