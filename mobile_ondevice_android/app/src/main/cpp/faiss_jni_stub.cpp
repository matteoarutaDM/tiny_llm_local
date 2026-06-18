#include <jni.h>

#include <algorithm>
#include <numeric>
#include <vector>

static std::vector<std::vector<float>> vectors;

extern "C" JNIEXPORT void JNICALL
Java_com_example_localrag_vector_FaissVectorIndex_nativeReset(JNIEnv *, jobject) {
    vectors.clear();
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_localrag_vector_FaissVectorIndex_nativeAdd(JNIEnv *env, jobject, jfloatArray vector) {
    const jsize size = env->GetArrayLength(vector);
    std::vector<float> copy(size);
    env->GetFloatArrayRegion(vector, 0, size, copy.data());
    vectors.push_back(std::move(copy));
}

extern "C" JNIEXPORT jobject JNICALL
Java_com_example_localrag_vector_FaissVectorIndex_nativeSearch(JNIEnv *env, jobject, jfloatArray query, jint topK) {
    const jsize dim = env->GetArrayLength(query);
    std::vector<float> queryVector(dim);
    env->GetFloatArrayRegion(query, 0, dim, queryVector.data());

    std::vector<int> order(vectors.size());
    std::iota(order.begin(), order.end(), 0);

    std::vector<float> scores(vectors.size(), 0.0f);
    for (size_t row = 0; row < vectors.size(); ++row) {
        const size_t width = std::min(vectors[row].size(), queryVector.size());
        for (size_t col = 0; col < width; ++col) {
            scores[row] += vectors[row][col] * queryVector[col];
        }
    }

    std::sort(order.begin(), order.end(), [&scores](int left, int right) {
        return scores[left] > scores[right];
    });

    const int count = std::min(static_cast<int>(order.size()), static_cast<int>(topK));
    jintArray indicesArray = env->NewIntArray(count);
    jfloatArray scoresArray = env->NewFloatArray(count);

    std::vector<jint> outIndices(count);
    std::vector<jfloat> outScores(count);
    for (int i = 0; i < count; ++i) {
        outIndices[i] = order[i];
        outScores[i] = scores[order[i]];
    }

    env->SetIntArrayRegion(indicesArray, 0, count, outIndices.data());
    env->SetFloatArrayRegion(scoresArray, 0, count, outScores.data());

    jclass resultClass = env->FindClass("com/example/localrag/vector/FaissSearchResult");
    jmethodID constructor = env->GetMethodID(resultClass, "<init>", "([I[F)V");
    return env->NewObject(resultClass, constructor, indicesArray, scoresArray);
}

