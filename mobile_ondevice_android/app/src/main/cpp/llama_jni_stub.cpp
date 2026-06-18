#include <jni.h>

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct LlamaHandle {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    int contextSize = 4096;
    int threads = 4;
};

static void throwIllegalState(JNIEnv *env, const char *message) {
    jclass clazz = env->FindClass("java/lang/IllegalStateException");
    if (clazz != nullptr) {
        env->ThrowNew(clazz, message);
    }
}

static std::string toString(JNIEnv *env, jstring value) {
    if (value == nullptr) {
        return "";
    }
    const char * chars = env->GetStringUTFChars(value, nullptr);
    std::string result(chars == nullptr ? "" : chars);
    if (chars != nullptr) {
        env->ReleaseStringUTFChars(value, chars);
    }
    return result;
}

static std::vector<llama_token> tokenize(llama_vocab const * vocab, const std::string & text) {
    const int count = -llama_tokenize(
            vocab,
            text.c_str(),
            static_cast<int32_t>(text.size()),
            nullptr,
            0,
            true,
            true);

    if (count <= 0) {
        return {};
    }

    std::vector<llama_token> tokens(count);
    const int actual = llama_tokenize(
            vocab,
            text.c_str(),
            static_cast<int32_t>(text.size()),
            tokens.data(),
            static_cast<int32_t>(tokens.size()),
            true,
            true);

    if (actual < 0) {
        return {};
    }

    tokens.resize(actual);
    return tokens;
}

static std::string tokenToPiece(llama_vocab const * vocab, llama_token token) {
    std::vector<char> buffer(128);
    int length = llama_token_to_piece(vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);
    if (length < 0) {
        buffer.resize(static_cast<size_t>(-length));
        length = llama_token_to_piece(vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, true);
    }
    if (length <= 0) {
        return "";
    }
    return std::string(buffer.data(), static_cast<size_t>(length));
}

static bool decodeTokens(llama_context * ctx, llama_token * tokens, int32_t count) {
    llama_batch batch = llama_batch_get_one(tokens, count);
    return llama_decode(ctx, batch) == 0;
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_localrag_llm_NativeLlamaBridge_nativeCreate(
        JNIEnv *env,
        jobject,
        jstring modelPath,
        jint contextSize,
        jint threads) {
    llama_backend_init();

    const std::string path = toString(env, modelPath);
    llama_model_params modelParams = llama_model_default_params();
    modelParams.n_gpu_layers = 0;

    llama_model * model = llama_model_load_from_file(path.c_str(), modelParams);
    if (model == nullptr) {
        throwIllegalState(env, "Impossibile caricare il modello GGUF locale con llama.cpp.");
        return 0;
    }

    auto * handle = new LlamaHandle();
    handle->model = model;
    handle->vocab = llama_model_get_vocab(model);
    handle->contextSize = std::max(512, static_cast<int>(contextSize));
    handle->threads = std::max(1, static_cast<int>(threads));
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_localrag_llm_NativeLlamaBridge_nativeGenerate(
        JNIEnv *env,
        jobject,
        jlong nativeHandle,
        jstring promptString,
        jint maxTokens,
        jfloat temperature) {
    auto * handle = reinterpret_cast<LlamaHandle *>(nativeHandle);
    if (handle == nullptr || handle->model == nullptr || handle->vocab == nullptr) {
        throwIllegalState(env, "Handle llama.cpp non valido.");
        return env->NewStringUTF("");
    }

    const std::string prompt = toString(env, promptString);
    std::vector<llama_token> promptTokens = tokenize(handle->vocab, prompt);
    if (promptTokens.empty()) {
        throwIllegalState(env, "Tokenizzazione prompt fallita.");
        return env->NewStringUTF("");
    }

    const int predict = std::max(1, std::min(512, static_cast<int>(maxTokens)));
    const int nCtx = std::max(512, handle->contextSize);
    const int maxPromptTokens = std::max(64, nCtx - predict - 8);
    if (static_cast<int>(promptTokens.size()) > maxPromptTokens) {
        promptTokens.erase(promptTokens.begin(), promptTokens.end() - maxPromptTokens);
    }
    const int nBatch = 64;

    llama_context_params ctxParams = llama_context_default_params();
    ctxParams.n_ctx = static_cast<uint32_t>(nCtx);
    ctxParams.n_batch = static_cast<uint32_t>(nBatch);
    ctxParams.n_threads = handle->threads;
    ctxParams.n_threads_batch = handle->threads;
    ctxParams.no_perf = true;

    llama_context * ctx = llama_init_from_model(handle->model, ctxParams);
    if (ctx == nullptr) {
        throwIllegalState(env, "Impossibile creare il context llama.cpp.");
        return env->NewStringUTF("");
    }

    llama_sampler_chain_params samplerParams = llama_sampler_chain_default_params();
    samplerParams.no_perf = true;
    llama_sampler * sampler = llama_sampler_chain_init(samplerParams);
    if (temperature <= 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(64, 1.15f, 0.05f, 0.0f));
        llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(64, 1.15f, 0.05f, 0.0f));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(static_cast<float>(temperature)));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    for (size_t offset = 0; offset < promptTokens.size(); offset += nBatch) {
        const int32_t count = static_cast<int32_t>(std::min<size_t>(nBatch, promptTokens.size() - offset));
        if (!decodeTokens(ctx, promptTokens.data() + offset, count)) {
            llama_sampler_free(sampler);
            llama_free(ctx);
            throwIllegalState(env, "llama_decode fallito durante la lettura del prompt.");
            return env->NewStringUTF("");
        }
    }

    std::string output;
    int decoded = 0;

    while (decoded < predict) {
        llama_token token = llama_sampler_sample(sampler, ctx, -1);
        llama_sampler_accept(sampler, token);

        if (llama_vocab_is_eog(handle->vocab, token)) {
            break;
        }

        output += tokenToPiece(handle->vocab, token);
        if (output.find("<|im_end|>") != std::string::npos ||
            output.find("<|endoftext|>") != std::string::npos ||
            output.find("</s>") != std::string::npos) {
            break;
        }

        if (!decodeTokens(ctx, &token, 1)) {
            llama_sampler_free(sampler);
            llama_free(ctx);
            throwIllegalState(env, "llama_decode fallito durante la generazione.");
            return env->NewStringUTF("");
        }
        decoded += 1;
    }

    llama_sampler_free(sampler);
    llama_free(ctx);
    return env->NewStringUTF(output.c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_localrag_llm_NativeLlamaBridge_nativeClose(JNIEnv *, jobject, jlong nativeHandle) {
    auto * handle = reinterpret_cast<LlamaHandle *>(nativeHandle);
    if (handle != nullptr) {
        if (handle->model != nullptr) {
            llama_model_free(handle->model);
        }
        delete handle;
    }
}
