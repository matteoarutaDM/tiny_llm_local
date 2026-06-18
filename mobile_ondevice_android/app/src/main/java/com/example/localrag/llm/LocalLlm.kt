package com.example.localrag.llm

import android.content.Context
import com.example.localrag.rag.RagProfile
import java.io.File

interface LocalLlm {
    suspend fun generate(prompt: String, profile: RagProfile): String
}

class LlamaCppLocalLlm(
    private val modelPathProvider: () -> String?,
    private val threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
) : LocalLlm, AutoCloseable {
    private var handle: Long = 0L
    private var loadedModelPath: String? = null
    private var loadedContextSize: Int = 0

    override suspend fun generate(prompt: String, profile: RagProfile): String {
        val modelPath = modelPathProvider()
        require(!modelPath.isNullOrBlank()) {
            "Importa un modello GGUF nello storage privato dell'app prima di fare una domanda."
        }
        require(File(modelPath).exists()) {
            "Modello GGUF non trovato: $modelPath"
        }

        if (handle == 0L || loadedModelPath != modelPath || loadedContextSize != profile.contextSize) {
            close()
            handle = NativeLlamaBridge.create(modelPath, profile.contextSize, threads)
            loadedModelPath = modelPath
            loadedContextSize = profile.contextSize
        }

        return cleanOutput(
            NativeLlamaBridge.generate(
                handle = handle,
                prompt = prompt,
                maxTokens = profile.maxTokens,
                temperature = profile.temperature,
            ),
        )
    }

    override fun close() {
        if (handle != 0L) {
            NativeLlamaBridge.close(handle)
            handle = 0L
        }
        loadedModelPath = null
        loadedContextSize = 0
    }

    private fun cleanOutput(value: String): String {
        return value
            .substringBefore("<|im_end|>")
            .substringBefore("<|endoftext|>")
            .substringBefore("</s>")
            .replace("<|im_start|>", "")
            .replace("assistant", "")
            .trim()
    }
}

object NativeLlamaBridge {
    private val nativeLoaded: Boolean

    init {
        nativeLoaded = runCatching { System.loadLibrary("llama_jni") }.isSuccess
    }

    fun create(modelPath: String, contextSize: Int, threads: Int): Long {
        check(nativeLoaded) {
            "libllama_jni.so non e presente. Compila llama.cpp per Android e aggiungi la libreria JNI."
        }
        return nativeCreate(modelPath, contextSize, threads)
    }

    fun generate(handle: Long, prompt: String, maxTokens: Int, temperature: Float): String {
        check(nativeLoaded) {
            "libllama_jni.so non e presente. Compila llama.cpp per Android e aggiungi la libreria JNI."
        }
        return nativeGenerate(handle, prompt, maxTokens, temperature)
    }

    fun close(handle: Long) {
        if (nativeLoaded) {
            nativeClose(handle)
        }
    }

    private external fun nativeCreate(modelPath: String, contextSize: Int, threads: Int): Long
    private external fun nativeGenerate(handle: Long, prompt: String, maxTokens: Int, temperature: Float): String
    private external fun nativeClose(handle: Long)
}

class GgufModelStore(private val context: Context) {
    private val modelDir: File
        get() = File(context.filesDir, "models/llm")

    val modelFile: File
        get() = File(modelDir, "local-model.gguf")

    fun currentModelPath(): String? {
        return modelFile.takeIf { it.exists() && it.length() > 0L }?.absolutePath
    }

    fun importModel(inputName: String, openInput: () -> java.io.InputStream): File {
        modelDir.mkdirs()
        openInput().use { input ->
            modelFile.outputStream().use { output ->
                input.copyTo(output)
            }
        }

        return modelFile
    }
}
