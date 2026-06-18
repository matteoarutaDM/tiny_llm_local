package com.example.localrag

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import com.example.localrag.rag.RagProfile
import com.example.localrag.ui.RagViewModel

class MainActivity : ComponentActivity() {
    private val viewModel: RagViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    RagScreen(viewModel)
                }
            }
        }
    }
}

@Composable
private fun RagScreen(viewModel: RagViewModel) {
    val state by viewModel.state.collectAsState()
    val context = LocalContext.current
    val pdfLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { uris: List<Uri> ->
        if (uris.isNotEmpty()) {
            for (uri in uris) {
                context.contentResolver.takePersistableUriPermission(
                    uri,
                    Intent.FLAG_GRANT_READ_URI_PERMISSION,
                )
            }
            viewModel.indexPdfs(uris)
        }
    }
    val ggufLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) {
            context.contentResolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
            viewModel.importGguf(uri)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(
            text = "Local RAG",
            style = MaterialTheme.typography.headlineMedium,
        )

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Button(
                enabled = !state.isBusy,
                onClick = { pdfLauncher.launch(arrayOf("application/pdf")) },
            ) {
                Text("Seleziona PDF")
            }

            Button(
                enabled = !state.isBusy,
                onClick = { ggufLauncher.launch(arrayOf("application/octet-stream", "*/*")) },
            ) {
                Text("Importa GGUF")
            }

            if (state.isBusy) {
                CircularProgressIndicator()
            }
        }

        Text(text = state.status)

        if (state.modelPath.isNotBlank()) {
            Text(text = "Modello: ${state.modelPath}")
        }

        if (state.selectedFiles.isNotEmpty()) {
            Text(text = "PDF: ${state.selectedFiles.joinToString()}")
            Text(text = "Chunk indicizzati: ${state.indexedChunks}")
        }

        Text(
            text = "Modalita",
            style = MaterialTheme.typography.titleSmall,
        )
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            RagProfile.entries.forEach { profile ->
                val selected = state.profile == profile
                val modifier = Modifier.weight(1f)
                if (selected) {
                    Button(
                        modifier = modifier,
                        enabled = !state.isBusy,
                        onClick = { viewModel.setProfile(profile) },
                    ) {
                        Text(profile.label)
                    }
                } else {
                    OutlinedButton(
                        modifier = modifier,
                        enabled = !state.isBusy,
                        onClick = { viewModel.setProfile(profile) },
                    ) {
                        Text(profile.label)
                    }
                }
            }
        }

        OutlinedTextField(
            modifier = Modifier.fillMaxWidth(),
            value = state.question,
            onValueChange = viewModel::setQuestion,
            label = { Text("Domanda") },
            minLines = 3,
        )

        Button(
            enabled = !state.isBusy && state.indexedChunks > 0,
            onClick = viewModel::ask,
        ) {
            Text("Chiedi")
        }

        if (state.answer.isNotBlank()) {
            Text(
                text = "Risposta",
                style = MaterialTheme.typography.titleMedium,
            )
            Text(text = state.answer)
        }
    }
}
