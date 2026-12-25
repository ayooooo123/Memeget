package com.memeget.nativeapp.inference

/**
 * Low-level JNI bindings to libmemeget_inference.so (ExecuTorch 0.9.2 runtime plus llama.cpp b11588 for MiniCPM-V).
 */
internal class RawOcrDetection(
    val text: String,
    val confidence: Float,
    val x: Float,
    val y: Float,
    val width: Float,
    val height: Float,
)

internal class RawFastSamInstance(
    val x: Int,
    val y: Int,
    val width: Int,
    val height: Int,
    val score: Float,
    val mask: ByteArray,
)

internal object NativeBridge {
    init {
        System.loadLibrary("memeget_inference")
    }

    external fun nativeCreate(): Long
    external fun nativeDestroy(handle: Long)
    external fun nativeCancel(handle: Long)
    external fun nativeResetCancel(handle: Long)
    external fun nativeUnload(handle: Long)
    external fun nativeUnloadHeavy(handle: Long)
    external fun nativeDiagnostics(handle: Long): String

    external fun nativeEmbedImage(
        handle: Long,
        modelPath: String,
        imagePath: String,
        inputSize: Int,
        normalize: Boolean,
    ): FloatArray

    /** [tokenIds]: [ClipTokenizer.CONTEXT_LENGTH] MobileCLIP-S2 ids from [ClipTokenizer.encode]. */
    external fun nativeEmbedTextTokens(
        handle: Long,
        modelPath: String,
        tokenIds: LongArray,
    ): FloatArray

    external fun nativeRecognize(
        handle: Long,
        detectorPath: String,
        recognizerPath: String,
        imagePath: String,
    ): Array<RawOcrDetection>

    external fun nativeTranscribe(
        handle: Long,
        modelPath: String,
        tokenizerPath: String,
        pcmSamples: FloatArray,
    ): String

    external fun nativeSegment(
        handle: Long,
        modelPath: String,
        imagePath: String,
        maxInstances: Int,
        confThresh: Float,
        iouThresh: Float,
    ): Array<RawFastSamInstance>

    external fun nativeDescribe(
        handle: Long,
        modelPath: String,
        projectorPath: String,
        imagePath: String,
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int,
        temperature: Float,
        maxImagePixels: Int,
    ): String

    /** Writes an F16 copy of a BF16 GGUF projector; returns the number of converted tensors. */
    external fun nativeConvertProjector(
        handle: Long,
        sourcePath: String,
        destinationPath: String,
    ): Int

    external fun nativeEvaluateD1Gate(
        handle: Long,
        modelPath: String,
        renderedPrompt: String,
    ): FloatArray

    external fun nativeGateAndDescribe(
        handle: Long,
        modelPath: String,
        projectorPath: String,
        imagePath: String,
        ocrHint: String,
        candidateHints: String,
        maxTokens: Int,
        maxImagePixels: Int,
    ): String

    external fun nativeDetectPanelCrops(
        rgbBytes: ByteArray,
        width: Int,
        height: Int,
        channels: Int,
        ocrBoxCount: Int,
        allowMiner: Boolean,
    ): IntArray?

    /** For each row of [dim] floats in [vectors], how many other rows reach [minCos] with it. */
    external fun nativeLookalikeCounts(vectors: FloatArray, dim: Int, minCos: Float): IntArray

    /** Rows other than [row], not marked in [covered], that reach [minCos] with row [row]. */
    external fun nativeLookalikesOf(vectors: FloatArray, dim: Int, row: Int, covered: BooleanArray, minCos: Float): IntArray

    /** See [com.memeget.nativeapp.knowledge.LookalikeKernels.nearest]. */
    external fun nativeNearest(
        queries: FloatArray, queryOwners: LongArray, examples: FloatArray, exampleOwners: LongArray,
        dim: Int, k: Int, skipAtOrAbove: Float, outIndex: IntArray, outDot: FloatArray,
    )

    external fun nativeFitDecisionHead(
        baseLogits: FloatArray,
        scorerHidden: FloatArray,
        noneIndices: IntArray,
        targets: FloatArray,
        weights: FloatArray,
        numExamples: Int,
        numOptions: Int,
        hiddenDim: Int,
        epochs: Int,
        learningRate: Float,
        l2Decay: Float,
        deltaW: FloatArray,
        outDeltaBAndLoss: FloatArray,
    )

    external fun nativeBatchDenseScores(
        queryVec: FloatArray,
        protoVec: FloatArray?,
        imageMat: FloatArray,
        hasImage: BooleanArray,
        captionMat: FloatArray,
        hasCaption: BooleanArray,
        capHubness: FloatArray,
        count: Int,
        dim: Int,
        outScores: FloatArray,
    ): Int

    external fun nativeQuantizeVec512(
        srcFp32: FloatArray,
        dstInt8: ByteArray,
        dstRabit64: LongArray?,
    )

    external fun nativeComputeCslsHubness(
        imageVec: FloatArray,
        queryBankFlat: FloatArray,
        bankCount: Int,
        topK: Int,
    ): Float

    external fun nativeComputeCslsHubnessBatch(
        imagesFlat: FloatArray,
        count: Int,
        queryBankFlat: FloatArray,
        bankCount: Int,
        topK: Int,
        outHubness: FloatArray,
    ): Boolean

    external fun nativeDecodeFp16Be(
        srcBytes: ByteArray,
        dstFloats: FloatArray,
        dstOffset: Int,
        count: Int,
    ): Boolean

    /** [out] row r = dot(row r of the row-major [rows]×[dim] [matrix], [vec]); false on bad sizes. */
    external fun nativeMatVec(matrix: FloatArray, rows: Int, dim: Int, vec: FloatArray, out: FloatArray): Boolean

    external fun nativeBatchDenseScoresQuantized(
        queryVec: FloatArray,
        protoVec: FloatArray?,
        imageMatInt8: ByteArray,
        imageRabit64: LongArray?,
        hasImage: BooleanArray,
        imgCslsHubness: FloatArray?,
        scenePoolInt8: ByteArray?,
        sceneOffsets: IntArray?,
        captionMatInt8: ByteArray?,
        hasCaption: BooleanArray?,
        capHubness: FloatArray?,
        count: Int,
        cslsWeight: Float,
        cslsFloor: Float,
        outScores: FloatArray,
    ): Int

    /**
     * The library globe's tiles on screen for one frame (see GlobeKernels.cpp): writes four corners per tile to
     * [verts], its atlas corners from [tex] to [texs], its item to [items] and its (column, row) to [cellsOut], and
     * returns the tile count. [view]: centerU, centerV, cell px, flatness, centre x, centre y, width, height, tile
     * half-size in cells.
     */
    external fun nativeGlobeMesh(
        cells: IntArray,
        gridCols: Int,
        gridRows: Int,
        cols: Int,
        rows: Int,
        tex: FloatArray,
        view: FloatArray,
        verts: FloatArray,
        texs: FloatArray,
        items: IntArray,
        cellsOut: IntArray,
    ): Int
}
