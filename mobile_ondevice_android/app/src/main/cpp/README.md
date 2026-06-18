# Native bindings

Questa cartella contiene la struttura JNI per collegare librerie native Android.

- `llama_jni_stub.cpp` espone i metodi chiamati da `LlamaCppLocalLlm` e collega llama.cpp reale. Il nome e rimasto `stub` solo per continuita storica.
- `faiss_jni_stub.cpp` espone la stessa interfaccia di `FaissVectorIndex` e usa un dot-product in memoria solo come stub NDK. Per FAISS reale va linkata una build Android di FAISS.
- `CMakeLists.txt` e pronto per essere collegato da Gradle quando CMake/NDK sono installati.
La build Gradle abilita CMake e compila `libllama_jni.so` per `arm64-v8a`.
