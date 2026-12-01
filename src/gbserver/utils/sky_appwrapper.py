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
  An AppWrapper left from an earlier, interrupted launch is adopted.
* **Terminate** (``terminate_instances``) and the post-teardown backstop
  (``cleanup_cluster_resources``): delete the cluster's AppWrappers, found by the
  ``skypilot-cluster-name`` label, so a queued one can't start later.
* **Status** (``query_instances``): a cluster whose AppWrapper is still queued has
  no pods yet; report it as INIT rather than as gone, which would tear it down.

Services are SkyPilot's own (users may create them there); only pods are wrapped.
The AppWrapper is a stopgap on its way out, so it is kept to this module: a
replacement (a Kueue-managed batch Job, say) swaps the three hooks here.

Calls SkyPilot's ``sky.provision.kubernetes.instance`` internals (pinned by
``sky_patches``). Contains excerpts of SkyPilot
(https://github.com/skypilot-org/skypilot), Copyright the SkyPilot authors,
licensed under the Apache License, Version 2.0.
"""

import copy
import functools
import logging
import sys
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
# The controller retries a failed AppWrapper by default; SkyPilot does its own
# retries (and gb its own), so a failure surfaces at once.
_DEFAULT_AW_ANNOTATIONS = {f"{AW_ANNOTATION_PREFIX}retryLimit": "0"}
_KUEUE_QUEUE_LABEL = "kueue.x-k8s.io/queue-name"
# Pod-level Kueue settings SkyPilot adds when kubernetes.kueue is configured.
# Kueue admits the AppWrapper as a whole, so they are dropped from its pod.
_KUEUE_POD_LABELS = (_KUEUE_QUEUE_LABEL, "kueue.x-k8s.io/pod-group-name")
_KUEUE_POD_ANNOTATIONS = ("kueue.x-k8s.io/pod-group-total-count",)
_KUEUE_GATE_PREFIX = "kueue.x-k8s.io/"
# Pod labels copied onto the AppWrapper, to find a cluster's AppWrappers (and
# its head) when no pod exists yet.
_COPIED_LABELS = ("skypilot-cluster-name", "ray-cluster-name", "ray-node-type")
CLUSTER_LABEL = "skypilot-cluster-name"

# Phases after which an AppWrapper never creates (or recreates) pods.
_FINAL_PHASES = ("Succeeded", "Failed")
_POLL_INTERVAL_S = 5
_LOG_EVERY_S = 60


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
    gates = [
        g
        for g in (pod.get("spec") or {}).get("schedulingGates") or []
        if not str(g.get("name", "")).startswith(_KUEUE_GATE_PREFIX)
    ]
    if "spec" in pod and "schedulingGates" in pod["spec"]:
        if gates:
            pod["spec"]["schedulingGates"] = gates
        else:
            del pod["spec"]["schedulingGates"]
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


def _absent(e: Exception) -> bool:
    """A 404: the AppWrapper (or, on clusters without it, the CRD) is not there."""
    return getattr(e, "status", None) == 404


def _admission_timeout(context: Optional[str]) -> int:
    # pylint: disable=protected-access
    return skypilot_config.get_effective_region_config(
        cloud="kubernetes",
        region=context,
        keys=("kueue", "admission_timeout"),
        default_value=kube_instance._QUEUE_ADMISSION_TIMEOUT_SECONDS,
    )


def _phase(aw: Dict[str, Any]) -> str:
    return str((aw.get("status") or {}).get("phase") or "")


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
    body = build_appwrapper(pod_spec, queue)
    name = body["metadata"]["name"]
    api = _api(context)
    try:
        api.create_namespaced_custom_object(GROUP, VERSION, namespace, PLURAL, body)
        logger.info("Created AppWrapper %s in queue %s.", name, queue)
    except kube_adaptor.api_exception() as e:
        if getattr(e, "status", None) != 409:
            raise
        # Left from an interrupted launch of the same cluster: wait for it.
        logger.info("AppWrapper %s already exists; waiting for its pod.", name)
    return _wait_for_pod(namespace, context, name, _admission_timeout(context))


def _wait_for_pod(
    namespace: str, context: Optional[str], name: str, timeout: int
) -> Any:
    core = kube_adaptor.core_api(context)
    api = _api(context)
    start = last_log = time.time()
    while True:
        try:
            return core.read_namespaced_pod(name, namespace)
        except kube_adaptor.api_exception() as e:
            if not _absent(e):
                raise
        try:
            aw = api.get_namespaced_custom_object(
                GROUP, VERSION, namespace, PLURAL, name
            )
        except kube_adaptor.api_exception() as e:
            if not _absent(e):
                raise
            raise kube_config.KubernetesError(
                f"AppWrapper {name} was deleted before its pod was created."
            ) from e
        phase = _phase(aw)
        if (aw.get("metadata") or {}).get("deletionTimestamp"):
            raise kube_config.KubernetesError(
                f"AppWrapper {name} is being deleted; its pod will not start."
            )
        if phase in _FINAL_PHASES:
            raise kube_config.KubernetesError(
                f"AppWrapper {name} is {phase} before its pod was created: "
                f"{_failure_message(aw)}"
            )
        now = time.time()
        if 0 <= timeout < now - start:
            raise kube_config.KubernetesError(
                f"AppWrapper {name} was not admitted within {timeout} seconds "
                f"(phase {phase or 'unset'}). Check its queue and quota "
                "(`kubectl describe appwrapper`, `kubectl get workloads`), or "
                "raise kubernetes.kueue.admission_timeout."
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
        )
    except kube_adaptor.api_exception() as e:
        # 404: no AppWrapper CRD (kind, most clusters). 403: not ours to see,
        # so none of ours either. Neither is an AppWrapper cluster.
        if getattr(e, "status", None) in (403, 404):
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
    for aw in list_cluster_appwrappers(namespace, context, cluster_name_on_cloud):
        meta = aw.get("metadata") or {}
        if worker_only and (meta.get("labels") or {}).get("ray-node-type") == "head":
            continue
        name = meta.get("name")
        try:
            _api(context).delete_namespaced_custom_object(
                GROUP, VERSION, namespace, PLURAL, name
            )
            logger.info("Deleted AppWrapper %s.", name)
        except kube_adaptor.api_exception() as e:
            if not _absent(e):
                raise


def _provider_scope(provider_config: Dict[str, Any]) -> tuple:
    # pylint: disable=import-outside-toplevel
    from sky.provision.kubernetes import utils as kubernetes_utils

    return (
        kubernetes_utils.get_namespace_from_config(provider_config),
        kubernetes_utils.get_control_context_from_config(provider_config),
    )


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
        # to act on, and a queued AppWrapper never starts.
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
        # No live pod. If an AppWrapper still waits for admission, the cluster
        # is starting, not gone.
        namespace, context = _provider_scope(provider_config)
        for aw in list_cluster_appwrappers(namespace, context, cluster_name_on_cloud):
            meta = aw.get("metadata") or {}
            phase = _phase(aw)
            if meta.get("deletionTimestamp") or phase in _FINAL_PHASES:
                continue
            statuses[meta["name"]] = (
                status_lib.ClusterStatus.INIT,
                f"AppWrapper {meta['name']} waiting for queue admission "
                f"(phase {phase or 'unset'})",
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
    _rebind("_create_namespaced_pod_with_retries", _wrap_create)
    _rebind("terminate_instances", _wrap_terminate)
    _rebind("cleanup_cluster_resources", _wrap_cleanup)
    _rebind("query_instances", _wrap_query)
