package com.fpf.smartscansdk.core.cluster

data class ClusterResult<ItemId>(
    val clusters: Map<Long, Cluster>,
    val assignments: Map<ItemId, Long>,
    val merges:  Map<Long, List<Long>>?,
)