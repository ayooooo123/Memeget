package com.memeget.nativeapp.knowledge

import android.content.Context
import com.memeget.nativeapp.LibraryStore
import com.memeget.nativeapp.LocalKnowledge
import com.memeget.nativeapp.Meme
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.data.TagMerge
import com.memeget.nativeapp.inference.ModelRegistry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.DataInputStream
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Display-only linear tag head (`assets/knowledge/display_tag_head.bin`), quantized per-row to symmetric INT8.
 *
 * Contract (from MemeBench):
 * - Scores the L2-normalized 512-d MobileCLIP-S2 image vector and returns top-5 [Tag] items with
 *   `source = "head"`, `scoreDomain = "head"`, `confirmation = "unreviewed"`, `provenance = "tag-head"`.
 * - Applied ONLY on display surfaces when [MemeGateEvaluator.evaluateStage1] produces `memeProbability >= 0.5`.
 * - NEVER persisted to `memes.tags`, `extra_terms`, FTS, `SearchVocab`, `VoteState`, or tag propagation.
 */
internal class DisplayTagHead private constructor(
    val labels: Array<String>,
    val categories: Array<String>,
    val dim: Int,
    private val scales: FloatArray,
    private val biases: FloatArray,
    private val weights: ByteArray,
) {
    val numLabels: Int
        get() = labels.size

    fun score(
        imageVec: FloatArray,
        k: Int = DEFAULT_TOP_K,
        minScore: Float = 0f,
    ): List<Tag> {
        if (k <= 0 || numLabels == 0 || imageVec.size != dim) return emptyList()
        val x = l2Normalize(imageVec) ?: return emptyList()
        val topK = minOf(k, numLabels)
        val topIndices = IntArray(topK) { -1 }
        val topLogits = FloatArray(topK) { Float.NEGATIVE_INFINITY }
        var minPos = 0
        var minVal = Float.NEGATIVE_INFINITY

        for (row in 0 until numLabels) {
            val logit = scoreRow(row, x)
            if (logit > minVal) {
                topIndices[minPos] = row
                topLogits[minPos] = logit
                minPos = findMinPosition(topLogits)
                minVal = topLogits[minPos]
            }
        }

        val order = (0 until topK)
            .filter { topIndices[it] >= 0 }
            .sortedWith(compareByDescending<Int> { topLogits[it] }.thenBy { topIndices[it] })

        val out = ArrayList<Tag>(order.size)
        for (slot in order) {
            val prob = sigmoid(topLogits[slot])
            if (prob < minScore) break
            val idx = topIndices[slot]
            out.add(
                Tag(
                    label = labels[idx],
                    category = categories[idx],
                    score = prob,
                    source = SOURCE,
                    scoreDomain = SCORE_DOMAIN,
                    confirmation = CONFIRMATION,
                    provenance = PROVENANCE,
                ),
            )
        }
        return out
    }

    /**
     * Merges top-[k] display-only head tags onto [storedTags] iff [stage1MemeProbability] reaches [gateThreshold].
     * Confirmed/human and higher-ranked stored tags always win via [TagMerge.mergeDurableTags], and any label
     * present in [rejectedLabels] is suppressed.
     */
    fun mergeDisplayTags(
        storedTags: List<Tag>,
        imageVec: FloatArray,
        stage1MemeProbability: Float,
        rejectedLabels: Collection<String> = emptyList(),
        k: Int = DEFAULT_TOP_K,
        gateThreshold: Float = DEFAULT_GATE_THRESHOLD,
    ): List<Tag> {
        if (stage1MemeProbability < gateThreshold) return storedTags
        val headTags = score(imageVec, k = k)
        if (headTags.isEmpty()) return storedTags
        val rejected = rejectedLabels.mapTo(HashSet(rejectedLabels.size * 2)) { TagMerge.normalizeTagLabel(it) }
        val filtered = if (rejected.isEmpty()) {
            headTags
        } else {
            headTags.filter { TagMerge.normalizeTagLabel(it.label) !in rejected }
        }
        if (filtered.isEmpty()) return storedTags
        return TagMerge.mergeDurableTags(storedTags + filtered)
    }

    private fun scoreRow(row: Int, unitVec: FloatArray): Float {
        val offset = row * dim
        var dot = 0f
        for (c in 0 until dim) {
            dot += weights[offset + c].toInt() * unitVec[c]
        }
        return dot * scales[row] + biases[row]
    }

    companion object {
        const val ASSET_PATH = "knowledge/display_tag_head.bin"
        const val MAGIC = 0x4D475448 // 'MGTH'
        const val VERSION = 1
        const val DIM = 512
        const val DEFAULT_TOP_K = 5
        const val DEFAULT_GATE_THRESHOLD = 0.5f

        const val SOURCE = "head"
        const val SCORE_DOMAIN = "head"
        const val CONFIRMATION = "unreviewed"
        const val PROVENANCE = "tag-head"

        private const val MAX_LABELS = 100_000
        private const val MAX_CATEGORIES = 256
        private const val MIN_NORM_SQ = 1e-12

        @Volatile
        private var cached: DisplayTagHead? = null

        /** Loads the optional bundled head asset; returns null cleanly when the asset is absent. */
        fun load(context: Context?): DisplayTagHead? {
            cached?.let { return it }
            val app = context ?: return null
            return synchronized(this) {
                cached?.let { return@synchronized it }
                loadAsset(app, ASSET_PATH)?.also { cached = it }
            }
        }

        /** Loads a head binary from [assetPath] without mutating the singleton cache; returns null when absent. */
        fun loadAsset(context: Context?, assetPath: String): DisplayTagHead? {
            val app = context ?: return null
            return runCatching {
                app.assets.open(assetPath).use { raw -> loadFromStream(raw) }
            }.getOrNull()
        }

        fun loadFromStream(raw: InputStream): DisplayTagHead {
            DataInputStream(raw.buffered()).use { input ->
                require(input.readInt() == MAGIC) { "Invalid display_tag_head magic" }
                require(input.readInt() == VERSION) { "Unsupported display_tag_head version" }
                val numLabels = input.readInt()
                val dim = input.readInt()
                val numCategories = input.readInt()
                require(numLabels in 1..MAX_LABELS) { "Invalid display_tag_head label count: $numLabels" }
                require(dim == DIM) { "Unsupported display_tag_head dim: $dim" }
                require(numCategories in 1..MAX_CATEGORIES) { "Invalid display_tag_head category count: $numCategories" }

                val palette = Array(numCategories) { readUtf8(input) }
                val labels = Array(numLabels) { "" }
                val categories = Array(numLabels) { "" }
                for (i in 0 until numLabels) {
                    labels[i] = readUtf8(input)
                    val catIdx = input.readUnsignedByte()
                    require(catIdx < numCategories) { "Category index out of range: $catIdx" }
                    categories[i] = palette[catIdx]
                }

                val scales = readFloatArrayBigEndian(input, numLabels)
                val biases = readFloatArrayBigEndian(input, numLabels)
                val weights = ByteArray(numLabels * dim)
                input.readFully(weights)
                return DisplayTagHead(labels, categories, dim, scales, biases, weights)
            }
        }

        /**
         * Resolves display-only tags for [meme] strictly off the caller's thread without ever mutating
         * [store], FTS, `SearchVocab`, or vote state. Returns immediately before touching `open_vocab_concepts.bin`
         * or vectors when the optional head asset is absent.
         */
        suspend fun displayTagsFor(
            context: Context?,
            store: LibraryStore,
            meme: Meme,
        ): List<Tag> = withContext(Dispatchers.Default) {
            val head = load(context) ?: return@withContext meme.tags
            displayTagsWithHead(
                context = context,
                store = store,
                meme = meme,
                head = head,
                openVocab = OpenVocabConcepts.load(context),
                gateAnchors = LocalKnowledge.loadBundledGateAnchors(context),
            )
        }

        /**
         * Explicit-dependency entry point for tests and [LocalKnowledge], keeping all scoring and gate
         * evaluation on [Dispatchers.Default]. Evaluates stage-1 on visual signals (`fullOcrText = ""`)
         * to match the measured MemeBench `p >= 0.5` gate contract so non-memes with incidental short OCR
         * cannot clear the threshold on text-line bonus alone.
         */
        suspend fun displayTagsWithHead(
            context: Context?,
            store: LibraryStore,
            meme: Meme,
            head: DisplayTagHead?,
            openVocab: OpenVocabConcepts? = null,
            gateAnchors: Pair<List<CuratedLabelDef>, List<NegativeAnchorDef>>? = null,
        ): List<Tag> = withContext(Dispatchers.Default) {
            val activeHead = head ?: return@withContext meme.tags
            val vectors = store.vectors(meme.id) ?: return@withContext meme.tags
            if (vectors.image.size != DIM || !ModelRegistry.isCompatiblePrimaryModel(vectors.model)) {
                return@withContext meme.tags
            }
            val anchors = gateAnchors ?: LocalKnowledge.loadBundledGateAnchors(context)
            val rejectedVecs = store.rejectedPhotoVectors(256)
            val stage1 = MemeGateEvaluator.evaluateStage1(
                width = 1080,
                height = 1080,
                isVideo = meme.kind == "video",
                durationMs = 0L,
                isScreenshotHint = false,
                imageVec = vectors.image,
                openVocab = openVocab,
                curatedAnchors = anchors?.second.orEmpty(),
                curatedLabels = anchors?.first.orEmpty(),
                rejectedUserVectors = rejectedVecs,
                detectedPanelCount = 0,
                hasPanelGutter = false,
                ocrRegions = emptyList(),
                fullOcrText = "",
            )
            activeHead.mergeDisplayTags(
                storedTags = meme.tags,
                imageVec = vectors.image,
                stage1MemeProbability = stage1.memeProbability,
                rejectedLabels = meme.rejectedLabels,
            )
        }

        private fun readUtf8(input: DataInputStream): String {
            val len = input.readUnsignedShort()
            val buf = ByteArray(len)
            input.readFully(buf)
            return String(buf, Charsets.UTF_8)
        }

        private fun readFloatArrayBigEndian(input: DataInputStream, count: Int): FloatArray {
            val bytes = ByteArray(count * 4)
            input.readFully(bytes)
            val floats = FloatArray(count)
            ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN).asFloatBuffer().get(floats)
            return floats
        }

        private fun l2Normalize(vec: FloatArray): FloatArray? {
            var normSq = 0.0
            for (v in vec) {
                normSq += v.toDouble() * v.toDouble()
            }
            if (normSq <= MIN_NORM_SQ || normSq.isNaN() || normSq.isInfinite()) return null
            val inv = (1.0 / sqrt(normSq)).toFloat()
            return FloatArray(vec.size) { vec[it] * inv }
        }

        private fun findMinPosition(values: FloatArray): Int {
            var minPos = 0
            var minVal = values[0]
            for (i in 1 until values.size) {
                if (values[i] < minVal) {
                    minVal = values[i]
                    minPos = i
                }
            }
            return minPos
        }

        private fun sigmoid(x: Float): Float {
            val clamped = x.coerceIn(-40f, 40f)
            return (1.0 / (1.0 + exp(-clamped.toDouble()))).toFloat()
        }
    }
}
