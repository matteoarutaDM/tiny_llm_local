package com.example.localrag.vector

import com.example.localrag.data.DocumentChunk
import com.example.localrag.data.RetrievedChunk
import kotlin.math.min

interface VectorIndex {
    fun reset()
    fun add(chunk: DocumentChunk, vector: FloatArray)
    fun search(queryVector: FloatArray, topK: Int): List<RetrievedChunk>
    val size: Int
}

class InMemoryVectorIndex : VectorIndex {
    private val chunks = mutableListOf<DocumentChunk>()
    private val vectors = mutableListOf<FloatArray>()

    override val size: Int
        get() = chunks.size

    override fun reset() {
        chunks.clear()
        vectors.clear()
    }

    override fun add(chunk: DocumentChunk, vector: FloatArray) {
        chunks += chunk
        vectors += vector
    }

    override fun search(queryVector: FloatArray, topK: Int): List<RetrievedChunk> {
        if (queryVector.isEmpty() || chunks.isEmpty()) return emptyList()

        return vectors.indices
            .asSequence()
            .map { index ->
                RetrievedChunk(
                    chunk = chunks[index],
                    score = dot(queryVector, vectors[index]),
                )
            }
            .sortedByDescending { it.score }
            .take(min(topK, chunks.size))
            .toList()
    }

    private fun dot(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "Dimensioni vettori non compatibili: ${a.size} != ${b.size}" }
        var result = 0f
        for (i in a.indices) {
            result += a[i] * b[i]
        }
        return result
    }
}
