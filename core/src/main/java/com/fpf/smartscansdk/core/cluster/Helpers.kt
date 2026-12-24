
package com.fpf.smartscansdk.core.cluster

import com.fpf.smartscansdk.core.embeddings.pairwiseDot

// Build an undirected similarity graph so qualifying relationships are merged transitively into connected components.
fun mergeSimilarClusters(
    clusterPrototypes: Map<ClusterId, Cluster>,
    mergeThreshold: Float = 0.9f,
): ClusterMerges {
    val clusterIds = clusterPrototypes.keys.toList()
    val embeddings = clusterPrototypes.values.map { it.embedding }
    val similarities = pairwiseDot(embeddings)

    val adjacency = clusterIds.associateWith { mutableSetOf<ClusterId>() }

    var pairIndex = 0

    for (i in embeddings.indices) {
        for (j in i + 1 until embeddings.size) {
            if (similarities[pairIndex++] >= mergeThreshold) {
                val a = clusterIds[i]
                val b = clusterIds[j]

                adjacency.getValue(a).add(b)
                adjacency.getValue(b).add(a)
            }
        }
    }

    val visited = mutableSetOf<ClusterId>()
    val clusterMerges = linkedMapOf<ClusterId, List<ClusterId>>()

    for (clusterId in clusterIds) {
        if (!visited.add(clusterId)) continue

        val component = linkedSetOf(clusterId)
        val queue = ArrayDeque<ClusterId>()
        queue.add(clusterId)

        while (queue.isNotEmpty()) {
            val current = queue.removeFirst()

            for (neighbor in adjacency.getValue(current)) {
                if (visited.add(neighbor)) {
                    component.add(neighbor)
                    queue.add(neighbor)
                }
            }
        }

        if (component.size > 1) {
            clusterMerges[component.first()] = component.drop(1)
        }
    }

    return clusterMerges
}
