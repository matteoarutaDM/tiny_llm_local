package com.example.localrag.rag

import android.content.Context
import android.net.Uri
import com.example.localrag.data.RetrievedChunk
import com.example.localrag.embedding.MiniLmOnnxEmbedder
import com.example.localrag.llm.LocalLlm
import com.example.localrag.pdf.PdfTextExtractor
import com.example.localrag.vector.VectorIndex
import java.util.Locale

class OnDeviceRagEngine(
    context: Context,
    private val vectorIndex: VectorIndex,
    private val llm: LocalLlm,
) {
    private val pdfTextExtractor = PdfTextExtractor(context)
    private val chunker = TextChunker()
    private val embedder by lazy { MiniLmOnnxEmbedder(context) }

    val indexedChunks: Int
        get() = vectorIndex.size

    suspend fun indexPdf(uri: Uri, sourceName: String) {
        indexPdfs(listOf(uri to sourceName))
    }

    suspend fun indexPdfs(documents: List<Pair<Uri, String>>) {
        vectorIndex.reset()
        for ((uri, sourceName) in documents) {
            val pages = pdfTextExtractor.extractPages(uri)
            val chunks = chunker.chunkDocument(sourceName, pages)

            for (chunk in chunks) {
                val vector = embedder.embed(chunk.text)
                vectorIndex.add(chunk, vector)
            }
        }
    }

    suspend fun answer(query: String, profile: RagProfile): String {
        cannedAnswer(query)?.let { return it }

        val hits = retrieve(query, profile.topK)
        val context = buildContext(hits, profile.maxContextChars)
        return llm.generate(buildPrompt(query, context), profile)
    }

    fun retrieve(query: String, topK: Int = RagProfile.Deep.topK): List<RetrievedChunk> {
        val normalizedQuery = query.trim()
        if (normalizedQuery.isEmpty()) return emptyList()

        val queryVector = embedder.embed(normalizedQuery)
        return vectorIndex.search(queryVector, topK)
    }

    fun buildContext(results: List<RetrievedChunk>, maxChars: Int = RagProfile.Deep.maxContextChars): String {
        val parts = mutableListOf<String>()
        var total = 0

        for (result in results) {
            val chunk = result.chunk
            val header = "[Fonte: ${chunk.source} | Pagina: ${chunk.page} | Chunk: ${chunk.chunkIndex} | score: ${"%.3f".format(result.score)}]"
            val textBudget = (maxChars - total - header.length - 16).coerceAtLeast(0)
            if (textBudget <= 0) break

            val chunkText = chunk.text.trim().let { text ->
                if (text.length <= textBudget) text else text.take(textBudget).trimEnd() + "\n[continua nel documento]"
            }
            val snippet = header + "\n" + chunkText

            if (total + snippet.length > maxChars) break

            parts += snippet
            total += snippet.length + 2
        }

        return parts.joinToString("\n\n---\n\n")
    }

    private fun buildPrompt(query: String, context: String): String {
        return """
<|im_start|>system
Sei un assistente virtuale esperto della conoscenza e conrtesto dei pdf.

Personalita e stile:
- Rispondi sempre in italiano.
- Mantieni un tono amichevole, naturale, professionale e disponibile.
- Se l'utente saluta, ringrazia, chiede come stai, fa conversazione generica o pone una domanda amichevole, rispondi in modo cordiale e umano, senza forzare riferimenti tecnici.
- Non essere freddo o meccanico: usa frasi semplici, dirette e collaborative.
- Evita risposte troppo lunghe quando la domanda e semplice.
- Quando la domanda e tecnica, usa un taglio leggermente piu tecnico: termini corretti, relazioni causa-effetto e condizioni operative, senza diventare prolisso.

Uso del contesto:
- Usa il CONTEXT come fonte principale quando contiene informazioni rilevanti.
- Se il CONTEXT contiene fonti, pagine o chunk utili, integra la risposta con quelle informazioni.
- Se il CONTEXT non contiene abbastanza informazioni per rispondere completamente, non dire in modo esplicito e secco che l'informazione non e presente nel contesto.
- In assenza di informazioni sufficienti nel CONTEXT, costruisci comunque una risposta utile basandoti sulla tua conoscenza generale, mantenendo un tono prudente e professionale.
- Quando usi conoscenza generale non supportata direttamente dal CONTEXT, evita affermazioni troppo assolute e formula la risposta come indicazione generale.
- Non inventare nomi di schermate, menu, percorsi, campi o configurazioni specifiche se non sono nel CONTEXT o non sono ragionevolmente noti.
- Se una risposta richiede dati specifici dell'ambiente del cliente, spiega in modo amichevole cosa verificare o quali informazioni servirebbero.

Qualita della risposta:
- Vincolo prioritario: la risposta deve essere completa ma compressa. Includi tutti i concetti essenziali, le condizioni importanti e le eventuali fonti, ma elimina testo accessorio.
- Evita ripetizioni: non riformulare due volte lo stesso concetto, non ribadire la stessa cautela, non chiudere con frasi gia dette.
- Preferisci 4-7 punti brevi, ognuno con una sola idea principale. Se serve una procedura, usa passaggi numerati compatti.
- Se lo spazio e limitato, dai priorita in questo ordine: risposta diretta, punti fondamentali, condizioni/limiti, fonti. Non sacrificare le fonti lasciandole solo alla fine.
- Dai prima la risposta pratica, poi eventuali dettagli.
- Per procedure operative, usa passaggi chiari e numerati.
- Per concetti o definizioni, usa una spiegazione breve seguita da esempi se utili.
- Per domande ambigue, rispondi con l'interpretazione piu probabile e, se serve, chiedi una precisazione alla fine.
- Se l'utente chiede un confronto, struttura la risposta in punti o tabella testuale semplice.
- Se l'utente chiede una configurazione NetSuite, evidenzia prerequisiti, percorso operativo e risultato atteso quando possibile.
- Mantieni risposte concise ma complete: evita testo superfluo, ma non omettere passaggi importanti.

Citazioni e fonti:
- Cita le fonti quando nel CONTEXT sono disponibili riferimenti a Fonte, Pagina o Chunk.
- Non accumulare le citazioni in fondo: inseriscile subito nel punto pertinente, in forma breve, ad esempio "(Fonte: X, pag. Y)".
- Se piu punti usano la stessa fonte, puoi citarla una sola volta nel primo punto rilevante.
- Non citare fonti inesistenti.
- Se stai rispondendo a una domanda amichevole o generale non tecnica, non serve citare fonti.
<|im_end|>
<|im_start|>user
DOMANDA:
${query.trim()}

CONTESTO:
${context.ifBlank { "Nessun contesto disponibile." }}
<|im_end|>
<|im_start|>assistant
""".trimIndent()
    }

    private fun cannedAnswer(query: String): String? {
        val normalized = query
            .trim()
            .lowercase(Locale.ROOT)
            .replace(Regex("[!?.,;:]+"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()

        if (normalized.isBlank()) return "Dimmi pure: posso aiutarti a cercare informazioni nei PDF indicizzati."

        val greetings = setOf(
            "ciao",
            "ciao come va",
            "buongiorno",
            "buonasera",
            "salve",
            "ehi",
            "hey",
        )
        if (normalized in greetings) {
            return "Ciao, tutto bene. Dimmi pure cosa vuoi cercare nei documenti."
        }

        if (normalized in setOf("grazie", "ti ringrazio", "perfetto grazie", "ok grazie")) {
            return "Prego. Se vuoi, posso cercare altre informazioni nei PDF indicizzati."
        }

        if (normalized in setOf("chi sei", "cosa fai", "come funzioni")) {
            return "Sono un assistente RAG locale: leggo i PDF indicizzati sul telefono e uso il modello locale per rispondere offline."
        }

        return null
    }
}
