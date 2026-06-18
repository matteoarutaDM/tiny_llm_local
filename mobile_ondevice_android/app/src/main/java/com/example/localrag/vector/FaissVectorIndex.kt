package com.example.localrag.vector

import com.example.localrag.data.DocumentChunk
import com.example.localrag.data.RetrievedChunk

class FaissVectorIndex : VectorIndex {
    private val chunks = mutableListOf<DocumentChunk>()

    init {
        System.loadLibrary("faiss_jni")
        nativeReset()
    }

    override val size: Int
        get() = chunks.size

    override fun reset() {
        chunks.clear()
        nativeReset()
    }

    override fun add(chunk: DocumentChunk, vector: FloatArray) {
        nativeAdd(vector)
        chunks += chunk
    }

    override fun search(queryVector: FloatArray, topK: Int): List<RetrievedChunk> {
        val result = nativeSearch(queryVector, topK)
        return result.indices.indices.mapNotNull { i ->
            val chunkIndex = result.indices[i]
            if (chunkIndex !in chunks.indices) {
                null
            } else {
                RetrievedChunk(
                    chunk = chunks[chunkIndex],
                    score = result.scores[i],
                )
            }
        }
    }

    private external fun nativeReset()
    private external fun nativeAdd(vector: FloatArray)
    private external fun nativeSearch(queryVector: FloatArray, topK: Int): FaissSearchResult
}

data class FaissSearchResult(
    val indices: IntArray,
    val scores: FloatArray,
)
