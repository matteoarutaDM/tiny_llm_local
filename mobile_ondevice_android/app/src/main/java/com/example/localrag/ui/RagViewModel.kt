package com.example.localrag.ui

import android.app.Application
import android.database.Cursor
import android.net.Uri
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.localrag.llm.GgufModelStore
import com.example.localrag.llm.LlamaCppLocalLlm
import com.example.localrag.rag.OnDeviceRagEngine
import com.example.localrag.rag.RagProfile
import com.example.localrag.vector.InMemoryVectorIndex
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class RagUiState(
    val selectedFiles: List<String> = emptyList(),
    val modelPath: String = "",
    val question: String = "",
    val answer: String = "",
    val profile: RagProfile = RagProfile.Deep,
    val indexedChunks: Int = 0,
    val isBusy: Boolean = false,
    val status: String = "Seleziona un PDF per creare l'indice sul telefono.",
)

class RagViewModel(application: Application) : AndroidViewModel(application) {
    private val modelStore = GgufModelStore(application)
    private val llm = LlamaCppLocalLlm(modelStore::currentModelPath)
    private val engine = OnDeviceRagEngine(
        context = application,
        vectorIndex = InMemoryVectorIndex(),
        llm = llm,
    )

    private val _state = MutableStateFlow(
        RagUiState(
            modelPath = modelStore.currentModelPath().orEmpty(),
            status = if (modelStore.currentModelPath() == null) {
                "Seleziona un PDF per creare l'indice sul telefono."
            } else {
                "GGUF gia presente nello storage privato. Seleziona un PDF per creare l'indice."
            },
        ),
    )
    val state: StateFlow<RagUiState> = _state

    fun setQuestion(value: String) {
        _state.update { it.copy(question = value) }
    }

    fun setProfile(value: RagProfile) {
        _state.update {
            it.copy(
                profile = value,
                status = "Modalita ${value.label}: topK ${value.topK}, contesto ${value.maxContextChars} caratteri, output ${value.maxTokens} token.",
            )
        }
    }

    fun importGguf(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            val displayName = displayName(uri)
            _state.update {
                it.copy(
                    isBusy = true,
                    answer = "",
                    status = "Importo il GGUF nello storage privato dell'app...",
                )
            }

            runCatching {
                llm.close()
                modelStore.importModel(displayName) {
                    requireNotNull(getApplication<Application>().contentResolver.openInputStream(uri)) {
                        "Impossibile aprire il file GGUF selezionato."
                    }
                }
            }.onSuccess { modelFile ->
                _state.update {
                    it.copy(
                        isBusy = false,
                        modelPath = modelFile.absolutePath,
                        status = "GGUF importato sul telefono: ${modelFile.name}",
                    )
                }
            }.onFailure { error ->
                _state.update {
                    it.copy(
                        isBusy = false,
                        status = "Errore import GGUF: ${error.message}",
                    )
                }
            }
        }
    }

    fun indexPdfs(uris: List<Uri>) {
        if (uris.isEmpty()) return

        viewModelScope.launch(Dispatchers.IO) {
            val documents = uris.map { uri -> uri to displayName(uri) }
            _state.update {
                it.copy(
                    isBusy = true,
                    selectedFiles = documents.map { (_, name) -> name },
                    answer = "",
                    indexedChunks = 0,
                    status = "Estraggo testo, creo chunk, calcolo embeddings e indicizzo sul telefono...",
                )
            }

            runCatching {
                engine.indexPdfs(documents)
            }.onSuccess {
                _state.update {
                    it.copy(
                        isBusy = false,
                        indexedChunks = engine.indexedChunks,
                        status = "Indicizzazione completata sul telefono: ${engine.indexedChunks} chunk.",
                    )
                }
            }.onFailure { error ->
                _state.update {
                    it.copy(
                        isBusy = false,
                        status = "Errore indicizzazione: ${error.message}",
                    )
                }
            }
        }
    }

    fun ask() {
        val question = state.value.question.trim()
        if (question.isEmpty()) {
            _state.update { it.copy(status = "Scrivi una domanda.") }
            return
        }

        viewModelScope.launch(Dispatchers.IO) {
            _state.update {
                it.copy(
                    isBusy = true,
                    answer = "",
                    status = "Eseguo retrieval locale e genero la risposta...",
                )
            }

            runCatching {
                engine.answer(question, state.value.profile)
            }.onSuccess { answer ->
                _state.update {
                    it.copy(
                        isBusy = false,
                        answer = answer,
                        status = "Risposta generata.",
                    )
                }
            }.onFailure { error ->
                _state.update {
                    it.copy(
                        isBusy = false,
                        answer = "",
                        status = error.message ?: "Errore durante la generazione.",
                    )
                }
            }
        }
    }

    override fun onCleared() {
        llm.close()
        super.onCleared()
    }

    private fun displayName(uri: Uri): String {
        val resolver = getApplication<Application>().contentResolver
        val cursor: Cursor? = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        cursor.use {
            if (it != null && it.moveToFirst()) {
                val index = it.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (index >= 0) {
                    return it.getString(index)
                }
            }
        }
        return uri.lastPathSegment ?: "documento.pdf"
    }
}
