package com.example.localrag.rag

import com.example.localrag.data.DocumentChunk

class TextChunker(
    private val maxChars: Int = 1500,
    private val overlapLines: Int = 4,
) {
    fun chunkDocument(source: String, pages: List<String>): List<DocumentChunk> {
        return pages.flatMapIndexed { pageIndex, pageText ->
            chunkPage(pageText).mapIndexedNotNull { chunkIndex, text ->
                if (text.trim().length < 50) {
                    null
                } else {
                    DocumentChunk(
                        id = "$source::p${pageIndex + 1}::c$chunkIndex",
                        source = source,
                        page = pageIndex + 1,
                        chunkIndex = chunkIndex,
                        text = text,
                    )
                }
            }
        }
    }

    private fun chunkPage(text: String): List<String> {
        val lines = text.lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .toList()

        val chunks = mutableListOf<String>()
        val buffer = mutableListOf<String>()
        var bufferLength = 0

        for (line in lines) {
            val addLength = line.length + 1
            if (buffer.isNotEmpty() && bufferLength + addLength > maxChars) {
                chunks += buffer.joinToString("\n")
                val overlap = buffer.takeLast(overlapLines)
                buffer.clear()
                buffer += overlap
                bufferLength = buffer.sumOf { it.length + 1 }
            }

            buffer += line
            bufferLength += addLength
        }

        if (buffer.isNotEmpty()) {
            chunks += buffer.joinToString("\n")
        }

        return chunks
    }
}
