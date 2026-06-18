# Local RAG Android On-Device

Questa cartella contiene una versione Android parallela del progetto RAG.
La pipeline runtime e autonoma sul telefono: non usa chunk, embeddings, indici FAISS o asset RAG generati su PC.

## Pipeline on-device

```text
PDF selezionati dall'utente
 -> lettura PDF via Storage Access Framework
 -> estrazione testo con pdfbox-android
 -> cleaning testo
 -> chunking locale
 -> embedding chunk con MiniLM ONNX e ONNX Runtime Android
 -> indice vettoriale locale runtime
 -> embedding query
 -> retrieval locale
 -> costruzione context
 -> generazione con GGUF locale via llama.cpp JNI
```

## Stato implementato

- UI Compose minima con selezione PDF multipla, import GGUF, domanda e risposta.
- Lettura PDF direttamente dal telefono.
- Estrazione testo e cleaning on-device.
- Chunking on-device.
- Tokenizer WordPiece locale basato su `vocab.txt`.
- Embeddings on-device con ONNX Runtime Android.
- Indice vettoriale locale `InMemoryVectorIndex` per retrieval offline.
- Wrapper `FaissVectorIndex` pronto per `libfaiss_jni.so`.
- Wrapper `LlamaCppLocalLlm` collegato a `libllama_jni.so`.
- Build NDK/CMake di llama.cpp inclusa nel progetto.
- Stub JNI FAISS in `app/src/main/cpp/` per sostituzione futura con FAISS reale.

## Modello embedding

L'app include questi file nell'APK:

```text
app/src/main/assets/models/minilm/model.onnx
app/src/main/assets/models/minilm/vocab.txt
```

Il modello deve essere una versione ONNX mobile compatibile con `sentence-transformers/all-MiniLM-L6-v2`.
La sessione ONNX usa `input_ids`, `attention_mask` e `token_type_ids` solo se presenti nel modello.

## Modello GGUF

Il GGUF non viene precomputato e non deve stare per forza negli assets.
Il flusso consigliato e:

1. Copia `qwen2.5-3b-instruct-q4_k_m.gguf` sul telefono, per esempio in Downloads.
2. Apri l'app.
3. Tocca `Importa GGUF`.
4. Seleziona il file GGUF.
5. L'app lo copia nello storage privato:

```text
filesDir/models/llm/local-model.gguf
```

La generazione usa `libllama_jni.so`, compilata da `third_party/llama.cpp`.

## llama.cpp Android

Il codice Kotlin chiama:

```text
com.example.localrag.llm.NativeLlamaBridge.nativeCreate
com.example.localrag.llm.NativeLlamaBridge.nativeGenerate
com.example.localrag.llm.NativeLlamaBridge.nativeClose
```

Il binding reale e in:

```text
app/src/main/cpp/llama_jni_stub.cpp
```

Il nome del file e rimasto `stub` solo per continuita, ma il codice chiama le API llama.cpp reali:

- `llama_model_load_from_file`
- `llama_tokenize`
- `llama_decode`
- `llama_sampler_sample`
- `llama_token_to_piece`

Per aggiornare llama.cpp:

1. Compila llama.cpp per Android `arm64-v8a`.
2. Verifica `app/src/main/cpp/CMakeLists.txt`.
3. Ricompila con `./gradlew assembleDebug`.

La build attuale richiede NDK `27.2.12479018` e CMake `3.22.1`.

## FAISS Android

Di default la app usa `InMemoryVectorIndex`, sufficiente per testare tutta la pipeline on-device su piccoli set di documenti.

Per usare FAISS reale:

1. Compila FAISS per Android `arm64-v8a`.
2. Implementa `app/src/main/cpp/faiss_jni_stub.cpp` usando `IndexFlatIP` o l'indice scelto.
3. Produci `libfaiss_jni.so`.
4. Cambia il ViewModel da `InMemoryVectorIndex()` a `FaissVectorIndex()`.

Non usare `index/faiss.index` del desktop come runtime mobile.

## Build APK

Da Android Studio:

1. Apri `mobile_ondevice_android/`.
2. Lascia sincronizzare Gradle.
3. Verifica che `app/src/main/assets/models/minilm/model.onnx` e `vocab.txt` siano presenti.
4. Esegui `Build > Build APK(s)`.

Da terminale, se Android Studio fornisce il JBR:

```bash
JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home" ./gradlew assembleDebug
```

APK generato:

```text
app/build/outputs/apk/debug/app-debug.apk
```

## Test su telefono

1. Installa `app-debug.apk`.
2. Apri l'app offline.
3. Tocca `Importa GGUF` e seleziona il modello sul telefono.
4. Tocca `Seleziona PDF` e scegli uno o piu PDF dal telefono.
5. Attendi `Indicizzazione completata sul telefono`.
6. Scrivi una domanda e tocca `Chiedi`.

Con un GGUF valido importato, anche la generazione avviene localmente e offline.

## Esclusioni deliberate

Il runtime Android non usa:

- `index/faiss.index`
- `index/chunks.jsonl`
- `mobile_assets/`
- notebook Python
- server
- API esterne
- upload PDF
