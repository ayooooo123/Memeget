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
 * Search probe for tagger round r1220 against the real indexer tags, store and ranker (not an app test; copied in for one run).
 *
 * Library: COCO val2017 photos with odd image ids, indexed on a fresh install. One query per photo: its lowest-id caption,
 * with its MobileCLIP-S2 text vector; the expected hit is that photo. Tags per arm:
 *  - stock: LocalKnowledge.classify, as IndexCoordinator indexes a photo with no OCR (tags and extra terms). The engine
 *    returns MobileCLIP-S2 vectors for the label-prompts.json prompts and anchors, so prompt tags are real.
 *  - add:   stock plus the blend tagger's top 5 labels, added the way IndexCoordinator adds hint tags (extra terms unchanged).
 * Writes the 1-based rank of the expected photo per query (0 = not in the top 100) to build/coco-probe/ranks-ARM.json.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = Application::class)
class CocoSearchProbeTest {

    private lateinit var store: SqliteLibraryStore
    private val model = ModelRegistry.PRIMARY_MODEL_FINGERPRINT
    private val dir = File("build/coco-probe")

    @Before
    fun setUp() {
        val context = RuntimeEnvironment.getApplication()
        context.databaseList().forEach { context.deleteDatabase(it) }
        context.filesDir.listFiles()?.forEach { it.deleteRecursively() }
        store = SqliteLibraryStore(context)
    }

    @Test fun stock() = run("stock")

    @Test fun add() = run("add")

    private fun vec(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }

    private fun run(arm: String) = runBlocking {
        val fixture = File(dir, "fixture.json")
        if (!fixture.isFile) return@runBlocking
        assertNotNull("open_vocab_concepts.bin is required", OpenVocabConcepts.load(RuntimeEnvironment.getApplication()))
        val root = JSONObject(fixture.readText(Charsets.UTF_8))
        val textVecs = root.getJSONObject("textVecs")
        val knowledge = LocalKnowledge(store, ProbeEngine(textVecs))
        val photos = root.getJSONArray("photos")
        val queries = root.getJSONArray("queries")
        val dbIds = HashMap<String, Long>(photos.length() * 2)
        var stockTags = 0
        var tagCount = 0
        for (i in 0 until photos.length()) {
            val p = photos.getJSONObject(i)
            val id = p.getString("id")
            val image = vec(p.getJSONArray("imageVec"))
            val dbId = store.insertPending("file:///coco/$id", id, "image", 1_000L + i, "h$i".padEnd(64, '0'))
            val (local, terms) = knowledge.classify(image, "", dbId)
            val blendJson = p.getJSONArray("blendTags")
            val blend = (0 until blendJson.length()).map {
                val t = blendJson.getJSONArray(it)
                Tag(label = t.getString(0), score = t.getDouble(1).toFloat(), source = "tagger-r1220")
            }
            val tags = if (arm == "stock") local else local + blend.filterNot { b -> local.any { it.label.equals(b.label, true) } }
            stockTags += local.size
            tagCount += tags.size
            store.completeIndex(dbId, LocalAnalysis(image, "", tags, terms), model, "")
            dbIds[id] = dbId
        }
        val ranks = JSONArray()
        for (q in 0 until queries.length()) {
            val o = queries.getJSONObject(q)
            val expected = dbIds.getValue(o.getString("expected"))
            val hits = store.search(o.getString("query").replace(",", " "), vec(o.getJSONArray("queryVec")), limit = 100)
            ranks.put(hits.indexOfFirst { it.meme.id == expected } + 1)
        }
        File(dir, "ranks-$arm.json").writeText(
            JSONObject().put("arm", arm).put("stockTags", stockTags).put("tags", tagCount).put("ranks", ranks).toString(),
        )
        println("[coco-probe] $arm photos=${photos.length()} queries=${queries.length()} stockTags=$stockTags tags=$tagCount")
    }

    /** Text vectors come from the fixture; a text the fixture lacks fails the run instead of tagging with a fake vector. */
    private class ProbeEngine(private val textVecs: JSONObject) : InferenceEngine {
        override val progress: StateFlow<ModelProgress> = MutableStateFlow(ModelProgress())
        override val primaryModel: String = ModelRegistry.PRIMARY_MODEL_FINGERPRINT
        override suspend fun embedImage(uri: String): FloatArray = throw UnsupportedOperationException(uri)
        override suspend fun embedText(text: String): FloatArray {
            val a = textVecs.optJSONArray(text) ?: error("no probe vector for text: $text")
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
