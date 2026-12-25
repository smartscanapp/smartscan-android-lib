package com.fpf.smartscansdk.core.cluster

data class ClusterResult(
    val clusters: Map<ClusterId, Cluster>,
    val assignments: Map<ItemId, ClusterId>,
    val merges:  Map<ClusterId, List<ClusterId>>?,
)