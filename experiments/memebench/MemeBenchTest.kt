package com.memeget.nativeapp.data

import android.app.Application
import com.memeget.nativeapp.InferenceEngine
import com.memeget.nativeapp.LocalAnalysis
import com.memeget.nativeapp.LocalKnowledge
import com.memeget.nativeapp.ModelProgress
import com.memeget.nativeapp.SqliteLibraryStore
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.TextRegion
import com.memeget.nativeapp.inference.ModelRegistry
import com.memeget.nativeapp.knowledge.MemeGateEvaluator
import com.memeget.nativeapp.knowledge.OpenVocabConcepts
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertNotNull
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File

/**
 * MemeBench runner (experiment harness, copied into a clean checkout; not an app test).
 *
 * `queries`: reads build/memebench/queries-in.json ({"queries":[{"qid","text"}]}) and writes queries-embed.json with
 * SocialReplyIntent.distill(text).embedText per query, the exact string the app embeds for a search.
 *
 * `run`: reads build/memebench/fixture.json and drives one mixed library through the app's real code:
 *  - gate:   MemeGateEvaluator.evaluateStage1 per item, with the production anchors (no OCR, panels or rejections on host);
 *  - index:  LocalKnowledge.classify (fresh install, real S2 prompt vectors via ProbeEngine) -> store.completeIndex;
 *            Fixture items may carry candidate head tags ("headTags"): [[label, score, category?], ...]. Top-level
 *            "tagPolicy": "merge" (default: merged tags + label terms feed the index) or "chips" (merged tags are
 *            displayed in index.jsonl only; search index keeps stock tags/terms), and optional "tagGateMinP" (apply
 *            head tags only when MemeGateEvaluator stage-1 memeProbability reaches this threshold).
 *  - search: store.search for caption queries (rank of the expected item) and tag queries (top 100 ids);
 *  - similar: store.similar(id, 24) for items in a near-duplicate group.
 * Writes JSONL per flow under build/memebench/out/. Scoring happens in score.py.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = Application::class)
class MemeBenchTest {

    private lateinit var store: SqliteLibraryStore
    private val model = ModelRegistry.PRIMARY_MODEL_FINGERPRINT
    private val dir = File("build/memebench")

    @Before
    fun setUp() {
        val context = RuntimeEnvironment.getApplication()
        context.databaseList().forEach { context.deleteDatabase(it) }
        context.filesDir.listFiles()?.forEach { it.deleteRecursively() }
        store = SqliteLibraryStore(context)
    }

    private fun vec(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }

    @Test
    fun queries() {
        val input = File(dir, "queries-in.json")
        if (!input.isFile) return
        val qs = JSONObject(input.readText(Charsets.UTF_8)).getJSONArray("queries")
        val out = JSONObject()
        for (i in 0 until qs.length()) {
            val q = qs.getJSONObject(i)
            out.put(q.getString("qid"), SocialReplyIntent.distill(q.getString("text")).embedText)
        }
        File(dir, "queries-embed.json").writeText(out.toString())
        println("[memebench] queries=${qs.length()}")
    }

    @Test
    fun run() = runBlocking {
        val fixture = File(dir, "fixture.json")
        if (!fixture.isFile) return@runBlocking
        val out = File(dir, "out").apply { deleteRecursively(); mkdirs() }
        val context = RuntimeEnvironment.getApplication()
        val openVocab = OpenVocabConcepts.load(context)
        assertNotNull("open_vocab_concepts.bin is required", openVocab)
        val root = JSONObject(fixture.readText(Charsets.UTF_8))
        val knowledge = LocalKnowledge(store, ProbeEngine(root.getJSONObject("textVecs")))
        val gateCurated = knowledge.curatedForGate()
        val items = root.getJSONArray("items")
        val tagPolicy = root.optString("tagPolicy", "merge")
        val tagGateMinP: Double? = if (root.has("tagGateMinP")) root.getDouble("tagGateMinP") else null
        val dbIds = HashMap<String, Long>(items.length() * 2)
        val idOf = HashMap<Long, String>(items.length() * 2)

        out.resolve("gate.jsonl").bufferedWriter().use { gate ->
            out.resolve("index.jsonl").bufferedWriter().use { index ->
                for (i in 0 until items.length()) {
                    val it = items.getJSONObject(i)
                    val id = it.getString("id")
                    val image = vec(it.getJSONArray("imageVec"))
                    val s1 = MemeGateEvaluator.evaluateStage1(
                        width = it.optInt("w", 1080), height = it.optInt("h", 1080), isVideo = false, durationMs = 0L,
                        isScreenshotHint = false, imageVec = image, openVocab = openVocab,
                        curatedAnchors = gateCurated?.second.orEmpty(), curatedLabels = gateCurated?.first.orEmpty(),
                        rejectedUserVectors = emptyList(), detectedPanelCount = 0, hasPanelGutter = false,
                        ocrRegions = emptyList<TextRegion>(), fullOcrText = "",
                    )
                    gate.write(JSONObject().put("id", id).put("verdict", s1.verdict.code).put("p", s1.memeProbability.toDouble()).toString())
                    gate.newLine()
                    val dbId = store.insertPending("file:///bench/$id", id, "image", 1_000L + i, "h$i".padEnd(64, '0'))
                    val (stockTags, stockTerms) = knowledge.classify(image, "", dbId)
                    var shownTags = stockTags
                    var searchTags = stockTags
                    var searchTerms = stockTerms
                    val headArr = it.optJSONArray("headTags")
                    if (headArr != null && (tagGateMinP == null || s1.memeProbability.toDouble() >= tagGateMinP)) {
                        val headTags = ArrayList<Tag>(headArr.length())
                        for (h in 0 until headArr.length()) {
                            val a = headArr.getJSONArray(h)
                            headTags.add(
                                Tag(
                                    label = a.getString(0),
                                    category = if (a.length() > 2) a.getString(2) else "topic",
                                    score = a.getDouble(1).toFloat(),
                                    source = "head",
                                    scoreDomain = "head",
                                    confirmation = "unreviewed",
                                    provenance = "tag-head",
                                )
                            )
                        }
                        val merged = TagMerge.mergeDurableTags(stockTags + headTags)
                        var mergedTerms = stockTerms
                        for (t in merged) {
                            if (t.source == "head") mergedTerms = TagMerge.termsWithLabel(mergedTerms, t.label)
                        }
                        shownTags = merged
                        if (tagPolicy != "chips") {
                            searchTags = merged
                            searchTerms = mergedTerms
                        }
                    }
                    store.completeIndex(dbId, LocalAnalysis(image, "", searchTags, searchTerms), model, "")
                    dbIds[id] = dbId
                    idOf[dbId] = id
                    val tj = JSONArray()
                    for (t in shownTags) tj.put(JSONArray().put(t.label).put(t.category).put(t.score.toDouble()).put(t.source))
                    index.write(JSONObject().put("id", id).put("tags", tj).put("terms", searchTerms).toString())
                    index.newLine()
                }
            }
        }

        val queries = root.optJSONArray("queries") ?: JSONArray()
        out.resolve("search.jsonl").bufferedWriter().use { w ->
            for (q in 0 until queries.length()) {
                val o = queries.getJSONObject(q)
                val hits = store.search(o.getString("text").replace(",", " "), vec(o.getJSONArray("queryVec")), limit = 100)
                val ids = JSONArray()
                for (h in hits) ids.put(idOf[h.meme.id])
                w.write(JSONObject().put("qid", o.getString("qid")).put("hits", ids).toString())
                w.newLine()
            }
        }

        val similar = root.optJSONArray("similarIds") ?: JSONArray()
        out.resolve("similar.jsonl").bufferedWriter().use { w ->
            for (s in 0 until similar.length()) {
                val id = similar.getString(s)
                val hits = store.similar(dbIds.getValue(id), 24)
                val ids = JSONArray()
                for (h in hits) ids.put(idOf[h.meme.id])
                w.write(JSONObject().put("id", id).put("hits", ids).toString())
                w.newLine()
            }
        }
        println("[memebench] items=${items.length()} queries=${queries.length()} similar=${similar.length()}")
    }

    /** Text vectors come from the fixture; a text the fixture lacks fails the run instead of tagging with a fake vector. */
    private class ProbeEngine(private val textVecs: JSONObject) : InferenceEngine {
        override val progress: StateFlow<ModelProgress> = MutableStateFlow(ModelProgress())
        override val primaryModel: String = ModelRegistry.PRIMARY_MODEL_FINGERPRINT
        override suspend fun embedImage(uri: String): FloatArray = throw UnsupportedOperationException(uri)
        override suspend fun embedText(text: String): FloatArray {
            val a = textVecs.optJSONArray(text) ?: error("no bench vector for text: $text")
            return FloatArray(a.length()) { a.getDouble(it).toFloat() }
        }
        override suspend fun embedVisual(uri: String): FloatArray = throw UnsupportedOperationException(uri)
        override suspend fun recognize(uri: String): List<TextRegion> = emptyList()
        override suspend fun describe(uri: String, grounding: String): String = ""
        override suspend fun transcribe(uri: String): String = ""
        override suspend fun segment(uri: String, requestId: String): expo.modules.memegetbg.SubjectCutoutResult =
            throw UnsupportedOperationException()
        override suspend fun unload() {}
        override fun cancel() {}
        override fun close() {}
    }
}
