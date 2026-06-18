package com.example.localrag.pdf

import android.content.Context
import android.net.Uri
import com.tom_roush.pdfbox.android.PDFBoxResourceLoader
import com.tom_roush.pdfbox.pdmodel.PDDocument
import com.tom_roush.pdfbox.text.PDFTextStripper

class PdfTextExtractor(private val context: Context) {
    init {
        PDFBoxResourceLoader.init(context)
    }

    fun extractPages(uri: Uri): List<String> {
        context.contentResolver.openInputStream(uri).use { input ->
            requireNotNull(input) { "Impossibile aprire il PDF selezionato" }

            PDDocument.load(input).use { document ->
                val stripper = PDFTextStripper()
                return (1..document.numberOfPages).map { page ->
                    stripper.startPage = page
                    stripper.endPage = page
                    cleanText(stripper.getText(document))
                }
            }
        }
    }

    private fun cleanText(value: String): String {
        return value
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .joinToString("\n")
            .trim()
    }
}
