package com.memeget.nativeapp.data

import android.app.Application
import com.memeget.nativeapp.LocalAnalysis
import com.memeget.nativeapp.SqliteLibraryStore
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.inference.ModelRegistry
import com.memeget.nativeapp.knowledge.OpenVocabConcepts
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
 * Search probe for tagger round r1220, run against the real store and ranker (not an app test; copied in for one run).
 *
 * Library: COCO val2017 photos with odd image ids. One query per photo: its lowest-id caption, with its
 * MobileCLIP-S2 text vector; the expected hit is that photo. Each arm indexes the same photos with different tags:
 *  - stock:   the app's own tags (OpenVocabConcepts.classifyLibraryMeme, as GoldenSearchRecallTest does);
 *  - add:     stock tags plus the blend tagger's top 5 labels;
 *  - replace: the blend tagger's top 5 labels only.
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
        store = SqliteLibraryStore(context)
    }

    @Test fun stock() = run("stock")

    @Test fun add() = run("add")

    @Test fun replace() = run("replace")

    private fun vec(a: JSONArray) = FloatArray(a.length()) { a.getDouble(it).toFloat() }

    private fun run(arm: String) = runBlocking {
        val fixture = File(dir, "fixture.json")
        if (!fixture.isFile) return@runBlocking
        val concepts = listOf("src/main/assets/knowledge/open_vocab_concepts.bin", "app/src/main/assets/knowledge/open_vocab_concepts.bin")
            .map(::File).firstOrNull { it.isFile }?.inputStream()?.use { OpenVocabConcepts.loadFromStream(it) }
        assertNotNull("open_vocab_concepts.bin is required for the stock tags", concepts)
        val root = JSONObject(fixture.readText(Charsets.UTF_8))
        val photos = root.getJSONArray("photos")
        val queries = root.getJSONArray("queries")
        val dbIds = HashMap<String, Long>(photos.length() * 2)
        var tagCount = 0
        for (i in 0 until photos.length()) {
            val p = photos.getJSONObject(i)
            val id = p.getString("id")
            val image = vec(p.getJSONArray("imageVec"))
            val stock = concepts!!.classifyLibraryMeme(image = image, ocrAndText = "", allowReferenceMatch = false)
            val blendJson = p.getJSONArray("blendTags")
            val blend = (0 until blendJson.length()).map {
                val t = blendJson.getJSONArray(it)
                Tag(label = t.getString(0), score = t.getDouble(1).toFloat(), source = "tagger-r1220")
            }
            val tags = when (arm) {
                "stock" -> stock
                "add" -> stock + blend.filter { b -> stock.none { it.label.equals(b.label, ignoreCase = true) } }
                else -> blend
            }
            tagCount += tags.size
            val extra = buildString {
                for (t in tags) {
                    append(t.label).append(' ')
                    for (alias in OpenVocabConcepts.parentAliasesFor(t.label)) append(alias).append(' ')
                }
            }.trim()
            val dbId = store.insertPending("file:///coco/$id", id, "image", 1_000L + i, "h$i".padEnd(64, '0'))
            store.completeIndex(dbId, LocalAnalysis(image, "", tags, extra), model, "")
            dbIds[id] = dbId
        }
        val ranks = JSONArray()
        for (q in 0 until queries.length()) {
            val o = queries.getJSONObject(q)
            val expected = dbIds.getValue(o.getString("expected"))
            val hits = store.search(o.getString("query").replace(",", " "), vec(o.getJSONArray("queryVec")), limit = 100)
            ranks.put(hits.indexOfFirst { it.meme.id == expected } + 1)
        }
        File(dir, "ranks-$arm.json").writeText(JSONObject().put("arm", arm).put("tags", tagCount).put("ranks", ranks).toString())
        println("[coco-probe] $arm photos=${photos.length()} queries=${queries.length()} tags=$tagCount")
    }
}
