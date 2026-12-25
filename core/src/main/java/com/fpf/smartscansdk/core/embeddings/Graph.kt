package com.fpf.smartscansdk.core.embeddings

fun <T> mergeNodes(
    nodes: Map<T, Embedding>,
    mergeThreshold: Float = 0.9f,
): Map<T, List<T>> {
    val nodeIds = nodes.keys.toList()
    val embeddings = nodes.values.toList()
    val graph = buildGraph(nodeIds, embeddings, mergeThreshold)

    return connectedComponents(graph)
        .filter { it.size > 1 }
        .associate { it.first() to it.drop(1) }
}

fun <T> buildGraph(
    ids: List<T>,
    embeddings: List<Embedding>,
    threshold: Float,
): Map<T, Set<T>> {
    val similarities = pairwiseDot(embeddings)
    val adjacency = ids.associateWith { mutableSetOf<T>() }

    var pairIndex = 0

    for (i in embeddings.indices) {
        for (j in i + 1 until embeddings.size) {
            if (similarities[pairIndex++] >= threshold) {
                adjacency.getValue(ids[i]).add(ids[j])
                adjacency.getValue(ids[j]).add(ids[i])
            }
        }
    }

    return adjacency
}

fun <T> connectedComponents(
    adjacency: Map<T, Set<T>>,
): List<Set<T>> {
    val visited = mutableSetOf<T>()
    val components = mutableListOf<Set<T>>()

    for (id in adjacency.keys) {
        if (!visited.add(id)) continue

        val component = linkedSetOf(id)
        val queue = ArrayDeque<T>()
        queue.add(id)

        while (queue.isNotEmpty()) {
            val current = queue.removeFirst()

            for (neighbor in adjacency.getValue(current)) {
                if (visited.add(neighbor)) {
                    component.add(neighbor)
                    queue.add(neighbor)
                }
            }
        }

        components.add(component)
    }

    return components
}