package com.example.localrag.embedding

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.LongBuffer
import kotlin.math.sqrt

class MiniLmOnnxEmbedder(
    private val context: Context,
    modelAssetPath: String = "models/minilm/model.onnx",
) {
    private val environment: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val tokenizer = WordPieceTokenizer(context)

    init {
        val modelBytes = context.assets.open(modelAssetPath).use { it.readBytes() }
        session = environment.createSession(modelBytes, OrtSession.SessionOptions())
    }

    fun embed(text: String): FloatArray {
        val tokenized = tokenizer.encode(text)
        val shape = longArrayOf(1L, tokenized.inputIds.size.toLong())

        OnnxTensor.createTensor(environment, LongBuffer.wrap(tokenized.inputIds), shape).use { inputIds ->
            OnnxTensor.createTensor(environment, LongBuffer.wrap(tokenized.attentionMask), shape).use { attentionMask ->
                OnnxTensor.createTensor(environment, LongBuffer.wrap(tokenized.tokenTypeIds), shape).use { tokenTypeIds ->
                    val inputs = mutableMapOf(
                        "input_ids" to inputIds,
                        "attention_mask" to attentionMask,
                    )
                    if (session.inputNames.contains("token_type_ids")) {
                        inputs["token_type_ids"] = tokenTypeIds
                    }

                    session.run(inputs).use { result ->
                        val tokenEmbeddings = result[0].value as Array<Array<FloatArray>>
                        return normalize(meanPool(tokenEmbeddings[0], tokenized.attentionMask))
                    }
                }
            }
        }
    }

    private fun meanPool(tokenEmbeddings: Array<FloatArray>, attentionMask: LongArray): FloatArray {
        val dim = tokenEmbeddings.first().size
        val pooled = FloatArray(dim)
        var count = 0f

        for (tokenIndex in tokenEmbeddings.indices) {
            if (attentionMask[tokenIndex] == 0L) continue
            count += 1f
            for (i in 0 until dim) {
                pooled[i] += tokenEmbeddings[tokenIndex][i]
            }
        }

        if (count == 0f) return pooled

        for (i in pooled.indices) {
            pooled[i] /= count
        }

        return pooled
    }

    private fun normalize(vector: FloatArray): FloatArray {
        var sum = 0f
        for (value in vector) {
            sum += value * value
        }

        val norm = sqrt(sum)
        if (norm == 0f) return vector

        for (i in vector.indices) {
            vector[i] /= norm
        }

        return vector
    }
}
