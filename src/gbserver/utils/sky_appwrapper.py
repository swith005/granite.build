# SPDX-License-Identifier: Apache-2.0

"""Launch SkyPilot's Kubernetes pods inside AppWrappers, for clusters that admit no plain pods.

On an MLBatch namespace (Vela's ``granite-build``) Kueue admits only AppWrappers
and PyTorchJobs, and plain pods are refused. An environment opts in with one pod
annotation in its ``pod_config``, naming the Kueue LocalQueue:

    pod_config:
      metadata:
        annotations:
          granite.build/appwrapper-queue: default-queue

Each such pod is then created as the only component of an AppWrapper of the
same name, in that queue. The AppWrapper controller creates the pod once Kueue
admits it, keeping its name and labels, so the rest of SkyPilot finds it as if it
had created it. Without the annotation nothing changes.

* **Create** (``_create_namespaced_pod_with_retries``): create the AppWrapper and
  wait, bounded by ``kubernetes.kueue.admission_timeout``, until its pod exists.
  A queued AppWrapper left from an earlier, interrupted launch is adopted; a
  finished or deleting one is replaced.
* **Terminate** (``terminate_instances``) and the post-teardown backstop
  (``cleanup_cluster_resources``): delete the cluster's AppWrappers, found by the
  ``skypilot-cluster-name`` label, so a queued one can't start later.
* **Status** (``query_instances``): a cluster whose AppWrapper has never been
  admitted has no pods yet; report it as INIT rather than as gone, which would
  tear it down. One whose pods were deployed and are gone (failed, or preempted
  and requeued) is left to SkyPilot to mark terminated, which then deletes it.

Single-node clusters only: each pod has its own AppWrapper, so a multi-node
cluster's pods would be admitted one by one (no gang admission), and a launch
with workers is refused. Services are SkyPilot's own (users may create them
there); only pods are wrapped. The AppWrapper is a stopgap on its way out, so it
is kept to this module: a replacement (a Kueue-managed batch Job, say) swaps the
hooks here.

Calls SkyPilot's ``sky.provision.kubernetes.instance`` internals (pinned by
``sky_patches``). Contains excerpts of SkyPilot
(https://github.com/skypilot-org/skypilot), Copyright the SkyPilot authors,
licensed under the Apache License, Version 2.0.
"""

import copy
import functools
import logging
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from sky import skypilot_config
from sky.adaptors import kubernetes as kube_adaptor
from sky.provision.kubernetes import config as kube_config
from sky.provision.kubernetes import instance as kube_instance
from sky.utils import status_lib

logger = logging.getLogger(__name__)

QUEUE_ANNOTATION = "granite.build/appwrapper-queue"

GROUP = "workload.codeflare.dev"
VERSION = "v1beta2"
PLURAL = "appwrappers"
# Pod annotations with this prefix configure the AppWrapper, so they move to it.
AW_ANNOTATION_PREFIX = "workload.codeflare.dev.appwrapper/"
_DEFAULT_AW_ANNOTATIONS = {
    # The controller retries a failed AppWrapper by default; SkyPilot does its
    # own retries (and gb its own), so a failure surfaces at once.
    f"{AW_ANNOTATION_PREFIX}retryLimit": "0",
    # Time from admission for the pod to be running before the controller counts
    # it unhealthy (its default is 5m), which with no retries fails the
    # AppWrapper and deletes the pod. A large image pull can outlast 5m.
    f"{AW_ANNOTATION_PREFIX}warmupGracePeriodDuration": "30m",
}
_KUEUE_QUEUE_LABEL = "kueue.x-k8s.io/queue-name"
# Pod-level Kueue settings SkyPilot adds when kubernetes.kueue is configured.
# Kueue admits the AppWrapper instead, so they are dropped from its pod.
_KUEUE_POD_LABELS = (_KUEUE_QUEUE_LABEL, "kueue.x-k8s.io/pod-group-name")
_KUEUE_POD_ANNOTATIONS = ("kueue.x-k8s.io/pod-group-total-count",)
_KUEUE_GATE_PREFIX = "kueue.x-k8s.io/"
# Pod labels copied onto the AppWrapper, to find a cluster's AppWrappers (and
# its head) when no pod exists yet.
_COPIED_LABELS = ("skypilot-cluster-name", "ray-cluster-name", "ray-node-type")
CLUSTER_LABEL = "skypilot-cluster-name"

# Phases after which an AppWrapper never creates (or recreates) pods.
_FINAL_PHASES = ("Succeeded", "Failed")
# Phases of an AppWrapper waiting for (re)admission.
_QUEUED_PHASES = ("", "Suspended")
_POLL_INTERVAL_S = 5
_LOG_EVERY_S = 60
# Bounds each API call, like upstream's pod polls, so a half-open connection
# cannot stall a wait forever.
_REQUEST_TIMEOUT = (
    kube_instance._POD_POLL_REQUEST_TIMEOUT
)  # pylint: disable=protected-access
# How long a run of transient API errors may last during a wait.
_TRANSIENT_GRACE_S = 300
# How long to wait for a deleted AppWrapper (its finalizer) before recreating it.
_REPLACE_TIMEOUT_S = 300

# kubernetes.kueue.admission_timeout as SkyPilot resolved it for each launch
# (task config overrides and workspace scope included), keyed by
# cluster_name_on_cloud. Set by the _create_pods hook; the pod-create hook,
# which only sees the pod, reads it.
_admission_timeouts: Dict[str, Optional[int]] = {}
_admission_lock = threading.Lock()


class AppWrapperUnsupported(kube_config.KubernetesError):
    """The launch needs something per-pod AppWrappers can't give it."""


def queue_of(pod_spec: Dict[str, Any]) -> Optional[str]:
    """The LocalQueue a pod spec opts into, or None for a plain pod."""
    annotations = (pod_spec.get("metadata") or {}).get("annotations") or {}
    queue = annotations.get(QUEUE_ANNOTATION)
    return str(queue) if queue else None


def build_appwrapper(pod_spec: Dict[str, Any], queue: str) -> Dict[str, Any]:
    """An AppWrapper whose one component is ``pod_spec``, queued in ``queue``.

    The AppWrapper takes the pod's name and namespace. Kueue's pod-level labels,
    annotations and scheduling gates are dropped from the pod (Kueue admits the
    AppWrapper instead), and ``workload.codeflare.dev.appwrapper/*`` annotations
    move from the pod to the AppWrapper, over the defaults.
    """
    pod = copy.deepcopy(pod_spec)
    pod.setdefault("apiVersion", "v1")
    pod.setdefault("kind", "Pod")
    meta = pod.setdefault("metadata", {})
    labels = meta.get("labels") or {}
    pod_annotations = meta.get("annotations") or {}
    for key in _KUEUE_POD_LABELS:
        labels.pop(key, None)
    for key in _KUEUE_POD_ANNOTATIONS:
        pod_annotations.pop(key, None)
    aw_annotations = dict(_DEFAULT_AW_ANNOTATIONS)
    for key in [k for k in pod_annotations if k.startswith(AW_ANNOTATION_PREFIX)]:
        aw_annotations[key] = str(pod_annotations.pop(key))
    spec = pod.get("spec") or {}
    if "schedulingGates" in spec:
        gates = [
            g
            for g in spec["schedulingGates"] or []
            if not str(g.get("name", "")).startswith(_KUEUE_GATE_PREFIX)
        ]
        if gates:
            spec["schedulingGates"] = gates
        else:
            del spec["schedulingGates"]
    meta["labels"] = labels
    meta["annotations"] = pod_annotations
    # The controller sets the pod's namespace from the AppWrapper's.
    namespace = meta.pop("namespace", None)
    aw_labels = {k: labels[k] for k in _COPIED_LABELS if k in labels}
    aw_labels[_KUEUE_QUEUE_LABEL] = queue
    aw_meta: Dict[str, Any] = {
        "name": meta["name"],
        "labels": aw_labels,
        "annotations": aw_annotations,
    }
    if namespace:
        aw_meta["namespace"] = namespace
    return {
        "apiVersion": f"{GROUP}/{VERSION}",
        "kind": "AppWrapper",
        "metadata": aw_meta,
        "spec": {"components": [{"template": pod}]},
    }


def _api(context: Optional[str]) -> Any:
    return kube_adaptor.custom_objects_api(context)


def _status(e: Exception) -> Optional[int]:
    return getattr(e, "status", None)


def _absent(e: Exception) -> bool:
    """A 404: the AppWrapper (or, on clusters without it, the CRD) is not there."""
    return _status(e) == 404


def _transient(e: Exception) -> bool:
    """A failure worth retrying: transport, throttling or a server error."""
    if isinstance(e, kube_adaptor.urllib3_http_error()):
        return True
    status = _status(e)
    return isinstance(e, kube_adaptor.api_exception()) and (
        status == 0 or status == 429 or (status or 0) >= 500
    )


def _api_errors() -> tuple:
    return (kube_adaptor.api_exception(), kube_adaptor.urllib3_http_error())


def _admission_timeout(context: Optional[str], cluster_name_on_cloud: str) -> int:
    with _admission_lock:
        resolved = _admission_timeouts.get(cluster_name_on_cloud)
    if resolved is not None:
        return int(resolved)
    # pylint: disable=protected-access
    return skypilot_config.get_effective_region_config(
        cloud="ssh" if (context or "").startswith("ssh-") else "kubernetes",
        region=context,
        keys=("kueue", "admission_timeout"),
        default_value=kube_instance._QUEUE_ADMISSION_TIMEOUT_SECONDS,
    )


def _phase(aw: Dict[str, Any]) -> str:
    return str((aw.get("status") or {}).get("phase") or "")


def _deleting(aw: Dict[str, Any]) -> bool:
    return bool((aw.get("metadata") or {}).get("deletionTimestamp"))


def never_deployed(aw: Dict[str, Any]) -> bool:
    """Waiting for its first admission: no pod has ever been created for it.

    A preempted AppWrapper goes back to Suspended too, but keeps its
    ResourcesDeployed condition (set False) and may count a reset.
    """
    status = aw.get("status") or {}
    conditions = status.get("conditions") or []
    return (
        not _deleting(aw)
        and _phase(aw) in _QUEUED_PHASES
        and not status.get("resettingCount")
        and not any(c.get("type") == "ResourcesDeployed" for c in conditions)
    )


def _failure_message(aw: Dict[str, Any]) -> str:
    conditions = (aw.get("status") or {}).get("conditions") or []
    details = [
        f"{c.get('type')}: {c.get('reason')} {c.get('message') or ''}".strip()
        for c in conditions
        if c.get("message") or c.get("reason")
    ]
    return "; ".join(details) or "no conditions reported"


def create_pod_in_appwrapper(
    namespace: str, pod_spec: Dict[str, Any], context: Optional[str], queue: str
) -> Any:
    """Create ``pod_spec``'s AppWrapper and return its pod once admitted.

    Raises:
        KubernetesError: The AppWrapper failed, finished or was deleted before
            its pod appeared, or Kueue did not admit it within
            ``kubernetes.kueue.admission_timeout`` (-1 waits indefinitely).
    """
    labels = (pod_spec.get("metadata") or {}).get("labels") or {}
    body = build_appwrapper(pod_spec, queue)
    name = body["metadata"]["name"]
    cluster = labels.get(CLUSTER_LABEL, name)
    _create_or_adopt(namespace, context, body)
    return _wait_for_pod(namespace, context, name, _admission_timeout(context, cluster))


def _create_or_adopt(
    namespace: str, context: Optional[str], body: Dict[str, Any]
) -> None:
    """Create the AppWrapper; adopt a queued or running one of the same name.

    One that is finished or being deleted (left by a teardown that is still
    clearing, or one that failed with no cleanup) is replaced.
    """
    name = body["metadata"]["name"]
    api = _api(context)
    for _ in range(2):
        try:
            api.create_namespaced_custom_object(
                GROUP,
                VERSION,
                namespace,
                PLURAL,
                body,
                _request_timeout=_REQUEST_TIMEOUT,
            )
            logger.info(
                "Created AppWrapper %s in queue %s.",
                name,
                body["metadata"]["labels"][_KUEUE_QUEUE_LABEL],
            )
            return
        except kube_adaptor.api_exception() as e:
            if _status(e) != 409:
                raise
        try:
            existing = api.get_namespaced_custom_object(
                GROUP,
                VERSION,
                namespace,
                PLURAL,
                name,
                _request_timeout=_REQUEST_TIMEOUT,
            )
        except kube_adaptor.api_exception() as e:
            if not _absent(e):
                raise
            continue  # Gone between the two calls: create it.
        if not _deleting(existing) and _phase(existing) not in _FINAL_PHASES:
            # Left from an interrupted launch of the same cluster: wait for it.
            logger.info("AppWrapper %s already exists; waiting for its pod.", name)
            return
        logger.info(
            "Replacing AppWrapper %s (%s).",
            name,
            "being deleted" if _deleting(existing) else _phase(existing),
        )
        if not _deleting(existing):
            _delete(api, namespace, name)
        _wait_gone(api, namespace, name)
    raise kube_config.KubernetesError(
        f"AppWrapper {name} kept reappearing while being replaced."
    )


def _delete(api: Any, namespace: str, name: str) -> None:
    try:
        api.delete_namespaced_custom_object(
            GROUP, VERSION, namespace, PLURAL, name, _request_timeout=_REQUEST_TIMEOUT
        )
    except kube_adaptor.api_exception() as e:
        if not _absent(e):
            raise


def _wait_gone(api: Any, namespace: str, name: str) -> None:
    deadline = time.time() + _REPLACE_TIMEOUT_S
    while time.time() < deadline:
        try:
            api.get_namespaced_custom_object(
                GROUP,
                VERSION,
                namespace,
                PLURAL,
                name,
                _request_timeout=_REQUEST_TIMEOUT,
            )
        except _api_errors() as e:
            if _absent(e):
                return
            if not _transient(e):
                raise
        time.sleep(_POLL_INTERVAL_S)
    raise kube_config.KubernetesError(
        f"AppWrapper {name} was still being deleted after {_REPLACE_TIMEOUT_S}s, "
        "so it could not be replaced. Check its finalizers "
        "(`kubectl get appwrapper -o yaml`)."
    )


def _wait_for_pod(
    namespace: str, context: Optional[str], name: str, timeout: int
) -> Any:
    core = kube_adaptor.core_api(context)
    api = _api(context)
    start = last_log = time.time()
    errors_since: Optional[float] = None
    phase = ""
    while True:
        now = time.time()
        if 0 <= timeout < now - start:
            raise kube_config.KubernetesError(
                f"AppWrapper {name} was not admitted within {timeout} seconds "
                f"(phase {phase or 'unset'}). Check its queue and quota "
                "(`kubectl describe appwrapper`, `kubectl get workloads`), or "
                "raise kubernetes.kueue.admission_timeout."
            )
        try:
            try:
                return core.read_namespaced_pod(
                    name, namespace, _request_timeout=_REQUEST_TIMEOUT
                )
            except kube_adaptor.api_exception() as e:
                if not _absent(e):
                    raise
            try:
                aw = api.get_namespaced_custom_object(
                    GROUP,
                    VERSION,
                    namespace,
                    PLURAL,
                    name,
                    _request_timeout=_REQUEST_TIMEOUT,
                )
            except kube_adaptor.api_exception() as e:
                if not _absent(e):
                    raise
                raise kube_config.KubernetesError(
                    f"AppWrapper {name} was deleted before its pod was created."
                ) from e
        except _api_errors() as e:
            if not _transient(e):
                raise
            # A missed poll, as in upstream's pod waits; only a long run fails.
            errors_since = errors_since or now
            if now - errors_since >= _TRANSIENT_GRACE_S:
                raise kube_config.KubernetesError(
                    f"Lost the Kubernetes API while waiting for AppWrapper {name}: "
                    f"{type(e).__name__}: {e}"
                ) from e
            logger.debug("Transient error polling AppWrapper %s: %s", name, e)
            time.sleep(_POLL_INTERVAL_S)
            continue
        errors_since = None
        phase = _phase(aw)
        if _deleting(aw):
            raise kube_config.KubernetesError(
                f"AppWrapper {name} is being deleted; its pod will not start."
            )
        if phase in _FINAL_PHASES:
            raise kube_config.KubernetesError(
                f"AppWrapper {name} is {phase} before its pod was created: "
                f"{_failure_message(aw)}"
            )
        if now - last_log >= _LOG_EVERY_S:
            logger.info(
                "Waiting for AppWrapper %s to be admitted (phase %s, %ds).",
                name,
                phase or "unset",
                int(now - start),
            )
            last_log = now
        time.sleep(_POLL_INTERVAL_S)


def list_cluster_appwrappers(
    namespace: str, context: Optional[str], cluster_name_on_cloud: str
) -> List[Dict[str, Any]]:
    """The cluster's AppWrappers; none where the CRD is absent or unreadable."""
    try:
        result = _api(context).list_namespaced_custom_object(
            GROUP,
            VERSION,
            namespace,
            PLURAL,
            label_selector=f"{CLUSTER_LABEL}={cluster_name_on_cloud}",
            _request_timeout=_REQUEST_TIMEOUT,
        )
    except kube_adaptor.api_exception() as e:
        # 404: no AppWrapper CRD (kind, most clusters). 403: not ours to see,
        # so none of ours either. Neither is an AppWrapper cluster.
        if _status(e) in (403, 404):
            return []
        raise
    return list(result.get("items") or [])


def delete_cluster_appwrappers(
    namespace: str,
    context: Optional[str],
    cluster_name_on_cloud: str,
    worker_only: bool = False,
) -> None:
    """Delete the cluster's AppWrappers (and so their pods)."""
    api = _api(context)
    for aw in list_cluster_appwrappers(namespace, context, cluster_name_on_cloud):
        meta = aw.get("metadata") or {}
        if worker_only and (meta.get("labels") or {}).get("ray-node-type") == "head":
            continue
        _delete(api, namespace, meta.get("name"))
        logger.info("Deleted AppWrapper %s.", meta.get("name"))


def _provider_scope(provider_config: Dict[str, Any]) -> tuple:
    # pylint: disable=import-outside-toplevel
    from sky.provision.kubernetes import utils as kubernetes_utils

    return (
        kubernetes_utils.get_namespace_from_config(provider_config),
        kubernetes_utils.get_control_context_from_config(provider_config),
    )


def _wrap_create_pods(orig: Callable) -> Callable:
    @functools.wraps(orig)
    def _create_pods(
        region: str, cluster_name: str, cluster_name_on_cloud: str, config: Any
    ) -> Any:
        if config.count > 1 and queue_of(config.node_config or {}):
            # Refused before any AppWrapper exists, so nothing is left queued.
            raise AppWrapperUnsupported(
                f"{QUEUE_ANNOTATION} launches single-node clusters only: each pod "
                "gets its own AppWrapper, so a multi-node cluster's pods would be "
                f"admitted one at a time. Use num_nodes: 1 (got {config.count})."
            )
        timeout = (config.provider_config or {}).get("queue_admission_timeout")
        with _admission_lock:
            _admission_timeouts[cluster_name_on_cloud] = timeout
        try:
            return orig(region, cluster_name, cluster_name_on_cloud, config)
        finally:
            with _admission_lock:
                _admission_timeouts.pop(cluster_name_on_cloud, None)

    return _create_pods


def _wrap_create(orig: Callable) -> Callable:
    @functools.wraps(orig)
    def _create_namespaced_pod_with_retries(
        namespace: str, pod_spec: dict, context: Optional[str]
    ) -> Any:
        queue = queue_of(pod_spec)
        if queue is None:
            return orig(namespace, pod_spec, context)
        return create_pod_in_appwrapper(namespace, pod_spec, context, queue)

    return _create_namespaced_pod_with_retries


def _wrap_terminate(orig: Callable) -> Callable:
    @functools.wraps(orig)
    def terminate_instances(
        cluster_name_on_cloud: str,
        provider_config: Dict[str, Any],
        worker_only: bool = False,
    ) -> None:
        namespace, context = _provider_scope(provider_config)
        # First, so the controller doesn't count the pods' deletion as a failure
        # to act on, and a queued AppWrapper never starts. Errors propagate, as
        # upstream's own pod listing's do: a leaked AppWrapper holds quota.
        delete_cluster_appwrappers(
            namespace, context, cluster_name_on_cloud, worker_only=worker_only
        )
        orig(cluster_name_on_cloud, provider_config, worker_only=worker_only)

    return terminate_instances


def _wrap_cleanup(orig: Callable) -> Callable:
    @functools.wraps(orig)
    def cleanup_cluster_resources(
        cluster_name_on_cloud: str, provider_config: Dict[str, Any]
    ) -> None:
        namespace, context = _provider_scope(provider_config)
        try:
            delete_cluster_appwrappers(namespace, context, cluster_name_on_cloud)
        except Exception as e:  # pylint: disable=broad-exception-caught
            # A backstop, like upstream's own service cleanup: never fail teardown.
            logger.warning(
                "Failed to clean up AppWrappers for cluster %s: %s",
                cluster_name_on_cloud,
                e,
            )
        orig(cluster_name_on_cloud, provider_config)

    return cleanup_cluster_resources


def _wrap_query(orig: Callable) -> Callable:
    @functools.wraps(orig)
    def query_instances(
        cluster_name: str,
        cluster_name_on_cloud: str,
        provider_config: Optional[Dict[str, Any]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        statuses = orig(
            cluster_name, cluster_name_on_cloud, provider_config, *args, **kwargs
        )
        if provider_config is None or any(s is not None for s, _ in statuses.values()):
            return statuses
        # No live pod. If an AppWrapper still waits for its first admission, the
        # cluster is starting, not gone.
        namespace, context = _provider_scope(provider_config)
        try:
            appwrappers = list_cluster_appwrappers(
                namespace, context, cluster_name_on_cloud
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            # Best effort: this runs for every Kubernetes cluster with no live
            # pod, most of which have no AppWrappers; never fail its status.
            logger.warning(
                "Could not list AppWrappers for cluster %s: %s",
                cluster_name_on_cloud,
                e,
            )
            return statuses
        for aw in appwrappers:
            if never_deployed(aw):
                name = aw["metadata"]["name"]
                statuses[name] = (
                    status_lib.ClusterStatus.INIT,
                    f"AppWrapper {name} waiting for queue admission",
                )
        return statuses

    return query_instances


def _rebind(name: str, wrap: Callable[[Callable], Callable]) -> None:
    """Replace ``instance.<name>`` and every ``sky.*`` module's copy of it."""
    current = getattr(kube_instance, name)
    if getattr(current, "_gb_appwrapper", False):
        return
    patched = wrap(current)
    patched._gb_appwrapper = True  # type: ignore[attr-defined]
    for mod in list(sys.modules.values()):
        if (
            getattr(mod, "__name__", "").startswith("sky.")
            and vars(mod).get(name) is current
        ):
            setattr(mod, name, patched)


def apply() -> None:
    """Install the hooks; a no-op for pods without the queue annotation."""
    _rebind("_create_pods", _wrap_create_pods)
    _rebind("_create_namespaced_pod_with_retries", _wrap_create)
    _rebind("terminate_instances", _wrap_terminate)
    _rebind("cleanup_cluster_resources", _wrap_cleanup)
    _rebind("query_instances", _wrap_query)
