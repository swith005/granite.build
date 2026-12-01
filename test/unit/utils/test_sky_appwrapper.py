# SPDX-License-Identifier: Apache-2.0

"""sky_appwrapper: SkyPilot pods opted in by annotation launch inside AppWrappers.

The Kubernetes API is faked (``_FakeApi``), so the tests run offline; the
hooks themselves are installed by test/conftest.py through sky_patches.apply().
"""

import types

import pytest

pytest.importorskip("sky")
from kubernetes.client.rest import (  # noqa: E402  pylint: disable=wrong-import-position
    ApiException,
)
from sky.provision import kubernetes as kube_provision  # noqa: E402
from sky.provision.kubernetes import config as kube_config  # noqa: E402
from sky.provision.kubernetes import instance as kube_instance  # noqa: E402
from sky.utils import status_lib  # noqa: E402

from gbserver.utils import sky_appwrapper as aw  # noqa: E402

NS = "granite-build"
CLUSTER = "c-1234"


def _pod_spec(queue="default-queue", **extra_meta):
    annotations = {"skypilot-cluster-name": "c"}
    if queue:
        annotations[aw.QUEUE_ANNOTATION] = queue
    meta = {
        "name": f"{CLUSTER}-head",
        "namespace": NS,
        "labels": {
            "skypilot-cluster-name": CLUSTER,
            "ray-cluster-name": CLUSTER,
            "ray-node-type": "head",
            "component": f"{CLUSTER}-head",
        },
        "annotations": annotations,
    }
    meta.update(extra_meta)
    return {"metadata": meta, "spec": {"containers": [{"name": "ray-node"}]}}


def _appwrapper(name, phase="Suspended", node_type="head", deleting=False):
    meta = {
        "name": name,
        "labels": {"skypilot-cluster-name": CLUSTER, "ray-node-type": node_type},
    }
    if deleting:
        meta["deletionTimestamp"] = "2026-12-01T00:00:00Z"
    return {"metadata": meta, "status": {"phase": phase}}


class _FakeApi:
    """Stands in for both CustomObjectsApi and CoreV1Api."""

    def __init__(self, appwrappers=(), pod_after=0, create_status=None):
        self.appwrappers = {a["metadata"]["name"]: a for a in appwrappers}
        self.created = []
        self.deleted = []
        self.list_error = None
        self.delete_error = None
        self._pod_after = pod_after  # polls before the pod appears
        self._create_status = create_status

    # CustomObjectsApi
    def create_namespaced_custom_object(self, group, version, ns, plural, body):
        assert (group, version, plural) == (aw.GROUP, aw.VERSION, aw.PLURAL)
        if self._create_status:
            raise ApiException(status=self._create_status)
        self.created.append((ns, body))
        self.appwrappers[body["metadata"]["name"]] = {
            "metadata": body["metadata"],
            "status": {"phase": "Suspended"},
        }

    def get_namespaced_custom_object(self, group, version, ns, plural, name):
        if name not in self.appwrappers:
            raise ApiException(status=404)
        return self.appwrappers[name]

    def list_namespaced_custom_object(self, group, version, ns, plural, label_selector):
        if self.list_error:
            raise ApiException(status=self.list_error)
        key, value = label_selector.split("=")
        return {
            "items": [
                a
                for a in self.appwrappers.values()
                if a["metadata"]["labels"].get(key) == value
            ]
        }

    def delete_namespaced_custom_object(self, group, version, ns, plural, name):
        if self.delete_error:
            raise ApiException(status=self.delete_error)
        self.deleted.append(name)

    # CoreV1Api
    def read_namespaced_pod(self, name, namespace):
        if self._pod_after > 0:
            self._pod_after -= 1
            raise ApiException(status=404)
        return types.SimpleNamespace(metadata=types.SimpleNamespace(name=name))


@pytest.fixture
def api(monkeypatch):
    fake = _FakeApi()
    monkeypatch.setattr(aw.kube_adaptor, "custom_objects_api", lambda _ctx=None: fake)
    monkeypatch.setattr(aw.kube_adaptor, "core_api", lambda _ctx=None: fake)
    monkeypatch.setattr(aw, "_admission_timeout", lambda _ctx: 3600)
    monkeypatch.setattr(aw.time, "sleep", lambda _s: None)
    monkeypatch.setattr(aw, "_provider_scope", lambda _cfg: (NS, "vela1-gb"))
    return fake


class TestBuildAppWrapper:
    def test_queue_comes_from_the_pod_annotation(self):
        assert aw.queue_of(_pod_spec()) == "default-queue"
        assert aw.queue_of(_pod_spec(queue=None)) is None
        assert aw.queue_of({"metadata": {}}) is None

    def test_wraps_the_pod_under_its_own_name_and_queue(self):
        body = aw.build_appwrapper(_pod_spec(), "default-queue")
        meta = body["metadata"]
        assert body["apiVersion"] == "workload.codeflare.dev/v1beta2"
        assert body["kind"] == "AppWrapper"
        assert meta["name"] == f"{CLUSTER}-head"
        assert meta["namespace"] == NS
        assert meta["labels"] == {
            "skypilot-cluster-name": CLUSTER,
            "ray-cluster-name": CLUSTER,
            "ray-node-type": "head",
            "kueue.x-k8s.io/queue-name": "default-queue",
        }
        (component,) = body["spec"]["components"]
        pod = component["template"]
        assert pod["kind"] == "Pod" and pod["apiVersion"] == "v1"
        assert pod["metadata"]["name"] == f"{CLUSTER}-head"
        assert "namespace" not in pod["metadata"]
        assert pod["metadata"]["labels"]["component"] == f"{CLUSTER}-head"

    def test_controller_retries_are_off_by_default(self):
        body = aw.build_appwrapper(_pod_spec(), "q")
        annotations = body["metadata"]["annotations"]
        assert annotations == {"workload.codeflare.dev.appwrapper/retryLimit": "0"}

    def test_appwrapper_annotations_move_off_the_pod(self):
        spec = _pod_spec()
        spec["metadata"]["annotations"].update(
            {
                "workload.codeflare.dev.appwrapper/retryLimit": 2,
                "workload.codeflare.dev.appwrapper/warmupGracePeriodDuration": "10m",
            }
        )
        body = aw.build_appwrapper(spec, "q")
        assert body["metadata"]["annotations"] == {
            "workload.codeflare.dev.appwrapper/retryLimit": "2",
            "workload.codeflare.dev.appwrapper/warmupGracePeriodDuration": "10m",
        }
        pod_annotations = body["spec"]["components"][0]["template"]["metadata"][
            "annotations"
        ]
        assert not any(k.startswith(aw.AW_ANNOTATION_PREFIX) for k in pod_annotations)

    def test_pod_level_kueue_settings_are_dropped(self):
        spec = _pod_spec()
        spec["metadata"]["labels"].update(
            {
                "kueue.x-k8s.io/queue-name": "other",
                "kueue.x-k8s.io/pod-group-name": "g",
            }
        )
        spec["metadata"]["annotations"]["kueue.x-k8s.io/pod-group-total-count"] = "2"
        spec["spec"]["schedulingGates"] = [
            {"name": "kueue.x-k8s.io/admission"},
            {"name": "example.com/other"},
        ]
        body = aw.build_appwrapper(spec, "default-queue")
        pod = body["spec"]["components"][0]["template"]
        assert not any(k.startswith("kueue.") for k in pod["metadata"]["labels"])
        assert not any(k.startswith("kueue.") for k in pod["metadata"]["annotations"])
        assert pod["spec"]["schedulingGates"] == [{"name": "example.com/other"}]
        assert (
            body["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "default-queue"
        )

    def test_only_kueue_gates_leave_no_gates(self):
        spec = _pod_spec()
        spec["spec"]["schedulingGates"] = [{"name": "kueue.x-k8s.io/admission"}]
        pod = aw.build_appwrapper(spec, "q")["spec"]["components"][0]["template"]
        assert "schedulingGates" not in pod["spec"]

    def test_input_spec_is_not_changed(self):
        spec = _pod_spec()
        before = repr(spec)
        aw.build_appwrapper(spec, "q")
        assert repr(spec) == before


class TestCreate:
    def test_plain_pod_takes_skypilots_path(self, api):
        calls = []
        create = aw._wrap_create(lambda *a: calls.append(a) or "plain")
        spec = _pod_spec(queue=None)
        assert create(NS, spec, "ctx") == "plain"
        assert calls == [(NS, spec, "ctx")]
        assert not api.created

    def test_annotated_pod_is_created_as_an_appwrapper(self, api):
        api._pod_after = 3
        create = aw._wrap_create(lambda *a: pytest.fail("created a plain pod"))
        pod = create(NS, _pod_spec(), "ctx")
        assert pod.metadata.name == f"{CLUSTER}-head"
        ((ns, body),) = api.created
        assert ns == NS and body["kind"] == "AppWrapper"

    def test_an_existing_appwrapper_is_adopted(self, api):
        api._create_status = 409
        api.appwrappers[f"{CLUSTER}-head"] = _appwrapper(f"{CLUSTER}-head")
        api._pod_after = 1
        pod = aw.create_pod_in_appwrapper(NS, _pod_spec(), "ctx", "q")
        assert pod.metadata.name == f"{CLUSTER}-head"

    def test_other_create_errors_propagate(self, api):
        api._create_status = 403
        with pytest.raises(ApiException):
            aw.create_pod_in_appwrapper(NS, _pod_spec(), "ctx", "q")

    @pytest.mark.parametrize("phase", ["Failed", "Succeeded"])
    def test_a_finished_appwrapper_fails_the_launch(self, api, phase):
        api._pod_after = 10**6
        name = f"{CLUSTER}-head"
        api.appwrappers[name] = _appwrapper(name, phase=phase)
        api.appwrappers[name]["status"]["conditions"] = [
            {"type": "Unhealthy", "reason": "FailedComponent", "message": "boom"}
        ]
        with pytest.raises(kube_config.KubernetesError, match=f"{phase}.*boom"):
            aw._wait_for_pod(NS, "ctx", name, timeout=3600)

    def test_a_deleted_appwrapper_fails_the_launch(self, api):
        api._pod_after = 10**6
        with pytest.raises(kube_config.KubernetesError, match="deleted"):
            aw._wait_for_pod(NS, "ctx", "gone", timeout=3600)

    def test_a_deleting_appwrapper_fails_the_launch(self, api):
        api._pod_after = 10**6
        api.appwrappers["x"] = _appwrapper("x", deleting=True)
        with pytest.raises(kube_config.KubernetesError, match="being deleted"):
            aw._wait_for_pod(NS, "ctx", "x", timeout=3600)

    def test_admission_timeout(self, api, monkeypatch):
        api._pod_after = 10**6
        api.appwrappers["x"] = _appwrapper("x")
        clock = iter(range(0, 10**6, 100))
        monkeypatch.setattr(aw.time, "time", lambda: next(clock))
        with pytest.raises(
            kube_config.KubernetesError, match="not admitted within 250"
        ):
            aw._wait_for_pod(NS, "ctx", "x", timeout=250)

    def test_negative_timeout_waits_until_admitted(self, api, monkeypatch):
        api._pod_after = 50
        api.appwrappers["x"] = _appwrapper("x")
        clock = iter(range(0, 10**9, 10**5))
        monkeypatch.setattr(aw.time, "time", lambda: next(clock))
        assert aw._wait_for_pod(NS, "ctx", "x", timeout=-1).metadata.name == "x"


class TestTeardown:
    def _seed(self, api):
        for name, node_type in (
            (f"{CLUSTER}-head", "head"),
            (f"{CLUSTER}-worker1", "worker"),
        ):
            api.appwrappers[name] = _appwrapper(name, node_type=node_type)
        other = _appwrapper("other-head")
        other["metadata"]["labels"]["skypilot-cluster-name"] = "other"
        api.appwrappers["other-head"] = other

    def test_terminate_deletes_the_clusters_appwrappers_first(self, api):
        self._seed(api)
        order = []
        terminate = aw._wrap_terminate(
            lambda *a, **k: order.append(("pods", list(api.deleted)))
        )
        terminate(CLUSTER, {})
        assert sorted(api.deleted) == [f"{CLUSTER}-head", f"{CLUSTER}-worker1"]
        assert order == [("pods", api.deleted)]

    def test_worker_only_keeps_the_head(self, api):
        self._seed(api)
        aw._wrap_terminate(lambda *a, **k: None)(CLUSTER, {}, worker_only=True)
        assert api.deleted == [f"{CLUSTER}-worker1"]

    @pytest.mark.parametrize("status", [403, 404])
    def test_no_readable_crd_is_no_appwrappers(self, api, status):
        api.list_error = status
        called = []
        aw._wrap_terminate(lambda *a, **k: called.append(a))(CLUSTER, {})
        assert called and not api.deleted

    def test_already_deleted_is_fine(self, api):
        self._seed(api)
        api.delete_error = 404
        aw._wrap_terminate(lambda *a, **k: None)(CLUSTER, {})

    def test_cleanup_backstop_never_fails_teardown(self, api):
        api.list_error = 500
        called = []
        aw._wrap_cleanup(lambda *a: called.append(a))(CLUSTER, {})
        assert called == [(CLUSTER, {})]

    def test_cleanup_deletes_leftovers(self, api):
        self._seed(api)
        aw._wrap_cleanup(lambda *a: None)(CLUSTER, {})
        assert sorted(api.deleted) == [f"{CLUSTER}-head", f"{CLUSTER}-worker1"]


class TestQuery:
    def _query(self, upstream):
        return aw._wrap_query(lambda *a, **k: dict(upstream))("c", CLUSTER, {})

    def test_queued_cluster_is_starting_not_gone(self, api):
        api.appwrappers[f"{CLUSTER}-head"] = _appwrapper(f"{CLUSTER}-head")
        result = self._query({f"{CLUSTER}-head": (None, "missing")})
        status, reason = result[f"{CLUSTER}-head"]
        assert status == status_lib.ClusterStatus.INIT
        assert "queue admission" in reason

    def test_live_pods_are_left_alone(self, api):
        api.appwrappers[f"{CLUSTER}-head"] = _appwrapper(f"{CLUSTER}-head")
        upstream = {f"{CLUSTER}-head": (status_lib.ClusterStatus.UP, None)}
        assert self._query(upstream) == upstream

    @pytest.mark.parametrize("phase", ["Failed", "Succeeded"])
    def test_finished_appwrappers_dont_keep_a_cluster_alive(self, api, phase):
        api.appwrappers[f"{CLUSTER}-head"] = _appwrapper(f"{CLUSTER}-head", phase=phase)
        assert self._query({}) == {}

    def test_deleting_appwrappers_dont_keep_a_cluster_alive(self, api):
        api.appwrappers[f"{CLUSTER}-head"] = _appwrapper(
            f"{CLUSTER}-head", deleting=True
        )
        assert self._query({}) == {}

    def test_no_crd_changes_nothing(self, api):
        api.list_error = 404
        assert self._query({}) == {}


def test_hooks_are_installed_where_skypilot_calls_them():
    """sky.provision dispatches through the package's re-exports."""
    for name in ("terminate_instances", "cleanup_cluster_resources", "query_instances"):
        assert getattr(getattr(kube_provision, name), "_gb_appwrapper", False), name
        assert getattr(kube_instance, name) is getattr(kube_provision, name)
    assert getattr(
        kube_instance._create_namespaced_pod_with_retries, "_gb_appwrapper", False
    )
