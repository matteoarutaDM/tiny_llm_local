package com.example.localrag.embedding

import android.content.Context
import java.util.Locale

class WordPieceTokenizer(
    context: Context,
    vocabAssetPath: String = "models/minilm/vocab.txt",
    private val maxTokens: Int = 256,
) {
    private val vocab: Map<String, Int> = context.assets.open(vocabAssetPath).bufferedReader().useLines { lines ->
        lines.mapIndexed { index, token -> token to index }.toMap()
    }

    private val clsId = vocab.getValue("[CLS]")
    private val sepId = vocab.getValue("[SEP]")
    private val padId = vocab.getValue("[PAD]")
    private val unkId = vocab.getValue("[UNK]")

    fun encode(text: String): TokenizedInput {
        val ids = mutableListOf(clsId)
        for (word in basicTokenize(text)) {
            ids += wordPieceTokenize(word)
            if (ids.size >= maxTokens - 1) break
        }
        ids += sepId

        val inputIds = LongArray(maxTokens) { padId.toLong() }
        val attentionMask = LongArray(maxTokens) { 0L }
        val tokenTypeIds = LongArray(maxTokens) { 0L }

        ids.take(maxTokens).forEachIndexed { index, id ->
            inputIds[index] = id.toLong()
            attentionMask[index] = 1L
        }

        return TokenizedInput(
            inputIds = inputIds,
            attentionMask = attentionMask,
            tokenTypeIds = tokenTypeIds,
        )
    }

    private fun basicTokenize(text: String): List<String> {
        val normalized = text
            .lowercase(Locale.ROOT)
            .replace(Regex("[^\\p{L}\\p{N}]+"), " ")
            .trim()

        if (normalized.isEmpty()) return emptyList()
        return normalized.split(Regex("\\s+"))
    }

    private fun wordPieceTokenize(word: String): List<Int> {
        if (word.length > 100) return listOf(unkId)

        val output = mutableListOf<Int>()
        var start = 0
        while (start < word.length) {
            var end = word.length
            var current: String? = null

            while (start < end) {
                val piece = if (start == 0) {
                    word.substring(start, end)
                } else {
                    "##" + word.substring(start, end)
                }

                if (vocab.containsKey(piece)) {
                    current = piece
                    break
                }
                end -= 1
            }

            if (current == null) return listOf(unkId)

            output += vocab.getValue(current)
            start = end
        }

        return output
    }
}

data class TokenizedInput(
    val inputIds: LongArray,
    val attentionMask: LongArray,
    val tokenTypeIds: LongArray,
)
