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
        self.read_errors = []  # raised, in order, by read_namespaced_pod
        self.gone_after = None  # gets of a deleting AppWrapper before it's gone

    # CustomObjectsApi
    def create_namespaced_custom_object(self, group, version, ns, plural, body, **_kw):
        assert (group, version, plural) == (aw.GROUP, aw.VERSION, aw.PLURAL)
        assert "_request_timeout" in _kw
        if self._create_status:
            raise ApiException(status=self._create_status)
        if body["metadata"]["name"] in self.appwrappers:
            raise ApiException(status=409)
        self.created.append((ns, body))
        self.appwrappers[body["metadata"]["name"]] = {
            "metadata": body["metadata"],
            "status": {"phase": "Suspended"},
        }

    def get_namespaced_custom_object(self, group, version, ns, plural, name, **_kw):
        assert "_request_timeout" in _kw
        found = self.appwrappers.get(name)
        if found is not None and found["metadata"].get("deletionTimestamp"):
            # A deleting AppWrapper disappears after `gone_after` more gets.
            if self.gone_after is not None:
                if self.gone_after == 0:
                    del self.appwrappers[name]
                    found = None
                else:
                    self.gone_after -= 1
        if found is None:
            raise ApiException(status=404)
        return found

    def list_namespaced_custom_object(
        self, group, version, ns, plural, label_selector, **_kw
    ):
        assert "_request_timeout" in _kw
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

    def delete_namespaced_custom_object(self, group, version, ns, plural, name, **_kw):
        assert "_request_timeout" in _kw
        if self.delete_error:
            raise ApiException(status=self.delete_error)
        self.deleted.append(name)
        if name in self.appwrappers:
            self.appwrappers[name]["metadata"]["deletionTimestamp"] = "now"
            self.gone_after = 0 if self.gone_after is None else self.gone_after

    # CoreV1Api
    def read_namespaced_pod(self, name, namespace, **_kw):
        assert "_request_timeout" in _kw
        if self.read_errors:
            raise self.read_errors.pop(0)
        if self._pod_after > 0:
            self._pod_after -= 1
            raise ApiException(status=404)
        return types.SimpleNamespace(metadata=types.SimpleNamespace(name=name))


@pytest.fixture
def api(monkeypatch):
    fake = _FakeApi()
    monkeypatch.setattr(aw.kube_adaptor, "custom_objects_api", lambda _ctx=None: fake)
    monkeypatch.setattr(aw.kube_adaptor, "core_api", lambda _ctx=None: fake)
    monkeypatch.setattr(aw, "_admission_timeout", lambda _ctx, _cluster: 3600)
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

    def test_controller_defaults(self):
        """No controller retries, and a warmup long enough for a big image pull."""
        body = aw.build_appwrapper(_pod_spec(), "q")
        assert body["metadata"]["annotations"] == {
            "workload.codeflare.dev.appwrapper/retryLimit": "0",
            "workload.codeflare.dev.appwrapper/warmupGracePeriodDuration": "30m",
        }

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
        api.appwrappers[f"{CLUSTER}-head"] = _appwrapper(f"{CLUSTER}-head")
        api._pod_after = 1
        pod = aw.create_pod_in_appwrapper(NS, _pod_spec(), "ctx", "q")
        assert pod.metadata.name == f"{CLUSTER}-head"
        assert not api.created and not api.deleted

    def test_a_deleting_appwrapper_is_replaced_once_gone(self, api):
        name = f"{CLUSTER}-head"
        api.appwrappers[name] = _appwrapper(name, deleting=True)
        api.gone_after = 2
        aw.create_pod_in_appwrapper(NS, _pod_spec(), "ctx", "q")
        assert not api.deleted  # already being deleted: not deleted again
        ((_, body),) = api.created
        assert body["metadata"]["name"] == name

    @pytest.mark.parametrize("phase", ["Failed", "Succeeded"])
    def test_a_finished_appwrapper_is_replaced(self, api, phase):
        name = f"{CLUSTER}-head"
        api.appwrappers[name] = _appwrapper(name, phase=phase)
        aw.create_pod_in_appwrapper(NS, _pod_spec(), "ctx", "q")
        assert api.deleted == [name]
        assert len(api.created) == 1

    def test_replacing_gives_up_if_deletion_never_finishes(self, api, monkeypatch):
        name = f"{CLUSTER}-head"
        api.appwrappers[name] = _appwrapper(name, deleting=True)
        api.gone_after = 10**9
        clock = iter(range(0, 10**6, 60))
        monkeypatch.setattr(aw.time, "time", lambda: next(clock))
        with pytest.raises(kube_config.KubernetesError, match="still being deleted"):
            aw.create_pod_in_appwrapper(NS, _pod_spec(), "ctx", "q")
        assert not api.created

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
            lambda *a, **k: order.append(sorted(api.deleted))
        )
        terminate(CLUSTER, {})
        both = [f"{CLUSTER}-head", f"{CLUSTER}-worker1"]
        assert sorted(api.deleted) == both
        assert order == [both]  # all deleted before SkyPilot's own pod teardown

    def test_terminate_propagates_api_errors(self, api):
        """A leaked AppWrapper holds quota, so a failed listing fails the down."""
        api.list_error = 500
        with pytest.raises(ApiException):
            aw._wrap_terminate(lambda *a, **k: None)(CLUSTER, {})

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

    def test_preempted_cluster_is_left_to_be_marked_gone(self, api):
        """Otherwise its requeued AppWrapper would start a bare pod later."""
        preempted = _appwrapper(f"{CLUSTER}-head", phase="Suspended")
        preempted["status"]["conditions"] = [
            {"type": "ResourcesDeployed", "status": "False"}
        ]
        api.appwrappers[f"{CLUSTER}-head"] = preempted
        assert self._query({}) == {}

    @pytest.mark.parametrize("status", [429, 500])
    def test_list_errors_never_fail_the_status(self, api, status):
        """This runs for every Kubernetes cluster with no live pod."""
        api.list_error = status
        upstream = {f"{CLUSTER}-head": (None, "missing")}
        assert self._query(upstream) == upstream

    def test_no_crd_changes_nothing(self, api):
        api.list_error = 404
        assert self._query({}) == {}


class TestTransientErrors:
    @pytest.mark.parametrize("status", [0, 429, 500, 503])
    def test_a_transient_error_is_a_missed_poll(self, api, status):
        api.appwrappers["x"] = _appwrapper("x")
        api.read_errors = [ApiException(status=status)] * 3
        assert aw._wait_for_pod(NS, "ctx", "x", timeout=3600).metadata.name == "x"

    def test_a_transport_error_is_a_missed_poll(self, api):
        import urllib3  # pylint: disable=import-outside-toplevel

        api.appwrappers["x"] = _appwrapper("x")
        api.read_errors = [urllib3.exceptions.ProtocolError("reset")]
        assert aw._wait_for_pod(NS, "ctx", "x", timeout=3600).metadata.name == "x"

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_errors_fail_at_once(self, api, status):
        api.appwrappers["x"] = _appwrapper("x")
        api.read_errors = [ApiException(status=status)]
        with pytest.raises(ApiException):
            aw._wait_for_pod(NS, "ctx", "x", timeout=3600)

    def test_a_long_outage_fails_the_wait(self, api, monkeypatch):
        api.appwrappers["x"] = _appwrapper("x")
        api.read_errors = [ApiException(status=503)] * 10**4
        clock = iter(range(0, 10**7, 30))
        monkeypatch.setattr(aw.time, "time", lambda: next(clock))
        with pytest.raises(
            kube_config.KubernetesError, match="Lost the Kubernetes API"
        ):
            aw._wait_for_pod(NS, "ctx", "x", timeout=-1)


class TestNeverDeployed:
    def test_fresh_appwrapper(self):
        assert aw.never_deployed(_appwrapper("x", phase="Suspended"))
        assert aw.never_deployed({"metadata": {"name": "x"}})

    def test_preempted_appwrapper_was_deployed(self):
        """Kueue preemption returns it to Suspended, but it keeps the condition."""
        preempted = _appwrapper("x", phase="Suspended")
        preempted["status"]["conditions"] = [
            {"type": "ResourcesDeployed", "status": "False"}
        ]
        assert not aw.never_deployed(preempted)

    def test_reset_appwrapper_was_deployed(self):
        reset = _appwrapper("x", phase="Suspended")
        reset["status"]["resettingCount"] = 1
        assert not aw.never_deployed(reset)

    @pytest.mark.parametrize(
        "phase", ["Resuming", "Running", "Resetting", "Suspending", "Failed"]
    )
    def test_other_phases(self, phase):
        assert not aw.never_deployed(_appwrapper("x", phase=phase))


class TestCreatePods:
    def _config(self, count, queue="default-queue", timeout=None):
        provider = {"queue_admission_timeout": timeout} if timeout else {}
        return types.SimpleNamespace(
            count=count, node_config=_pod_spec(queue=queue), provider_config=provider
        )

    def test_multi_node_is_refused_before_anything_is_created(self, api):
        create_pods = aw._wrap_create_pods(lambda *a: pytest.fail("launched"))
        with pytest.raises(aw.AppWrapperUnsupported, match="single-node"):
            create_pods("r", "c", CLUSTER, self._config(count=2))
        assert not api.created

    def test_multi_node_without_the_annotation_is_untouched(self, api):
        create_pods = aw._wrap_create_pods(lambda *a: "record")
        assert create_pods("r", "c", CLUSTER, self._config(2, queue=None)) == "record"

    def test_the_launchs_resolved_admission_timeout_is_used(self, monkeypatch):
        """The value SkyPilot resolved with task overrides and workspace scope."""
        monkeypatch.setattr(
            aw.skypilot_config,
            "get_effective_region_config",
            lambda **_kw: pytest.fail("re-read the global config"),
        )
        seen = []

        def orig(*_a):
            seen.append(aw._admission_timeout("ctx", CLUSTER))

        aw._wrap_create_pods(orig)("r", "c", CLUSTER, self._config(1, timeout=77))
        assert seen == [77]
        assert CLUSTER not in aw._admission_timeouts  # dropped after the launch

    def test_admission_timeout_falls_back_to_the_config(self, monkeypatch):
        seen = {}

        def lookup(**kw):
            seen.update(kw)
            return 123

        monkeypatch.setattr(aw.skypilot_config, "get_effective_region_config", lookup)
        assert aw._admission_timeout("ssh-pool", "other") == 123
        assert seen["cloud"] == "ssh" and seen["keys"] == ("kueue", "admission_timeout")
        assert aw._admission_timeout("vela1-gb", "other") == 123
        assert seen["cloud"] == "kubernetes"


def test_hooks_are_installed_where_skypilot_calls_them():
    """sky.provision dispatches through the package's re-exports."""
    from sky.provision import (
        ssh as ssh_provision,  # pylint: disable=import-outside-toplevel
    )

    for name in ("terminate_instances", "cleanup_cluster_resources", "query_instances"):
        assert getattr(getattr(kube_provision, name), "_gb_appwrapper", False), name
        assert getattr(kube_instance, name) is getattr(kube_provision, name)
        if hasattr(ssh_provision, name):
            assert getattr(ssh_provision, name) is getattr(kube_instance, name), name
    assert getattr(kube_instance._create_pods, "_gb_appwrapper", False)
    assert getattr(
        kube_instance._create_namespaced_pod_with_retries, "_gb_appwrapper", False
    )


class TestThroughSkyPilot:
    """The installed hooks around SkyPilot's real functions; only I/O is faked."""

    PROVIDER = {"namespace": NS, "context": "vela1-gb"}

    def test_queued_cluster_survives_a_status_refresh(self, api, monkeypatch):
        monkeypatch.setattr(kube_instance, "list_namespaced_pod", lambda *a: [])
        name = f"{CLUSTER}-head"
        api.appwrappers[name] = _appwrapper(name)
        result = kube_provision.query_instances("c", CLUSTER, self.PROVIDER)
        assert result[name][0] == status_lib.ClusterStatus.INIT

    def test_down_deletes_a_queued_cluster(self, api, monkeypatch):
        monkeypatch.setattr(
            kube_instance.kubernetes_utils, "filter_pods", lambda *a, **k: {}
        )
        monkeypatch.setattr(
            kube_instance, "is_high_availability_cluster_by_kubectl", lambda *a: False
        )
        services = []
        monkeypatch.setattr(
            kube_instance, "_delete_cluster_services", lambda *a: services.append(a)
        )
        name = f"{CLUSTER}-head"
        api.appwrappers[name] = _appwrapper(name)
        kube_provision.terminate_instances(CLUSTER, self.PROVIDER)
        assert api.deleted == [name]
        assert services == [(CLUSTER, NS, "vela1-gb")]
