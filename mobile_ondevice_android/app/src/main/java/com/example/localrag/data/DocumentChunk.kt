package com.example.localrag.data

data class DocumentChunk(
    val id: String,
    val source: String,
    val page: Int,
    val chunkIndex: Int,
    val text: String,
)

data class RetrievedChunk(
    val chunk: DocumentChunk,
    val score: Float,
)
