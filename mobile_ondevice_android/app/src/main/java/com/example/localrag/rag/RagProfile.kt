package com.example.localrag.rag

enum class RagProfile(
    val label: String,
    val topK: Int,
    val maxContextChars: Int,
    val maxTokens: Int,
    val temperature: Float,
    val contextSize: Int,
) {
    Fast(
        label = "Veloce",
        topK = 5,
        maxContextChars = 3500,
        maxTokens = 128,
        temperature = 0.1f,
        contextSize = 2048,
    ),
    Balanced(
        label = "Bilanciata",
        topK = 10,
        maxContextChars = 6500,
        maxTokens = 256,
        temperature = 0.2f,
        contextSize = 4096,
    ),
    Deep(
        label = "Approfondita",
        topK = 16,
        maxContextChars = 10000,
        maxTokens = 512,
        temperature = 0.5f,
        contextSize = 8192,
    ),
}

