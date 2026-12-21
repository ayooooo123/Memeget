package com.memeget.nativeapp.knowledge

import android.app.Application
import com.memeget.nativeapp.LocalAnalysis
import com.memeget.nativeapp.SqliteLibraryStore
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.data.SqliteLibraryDbHelper
import com.memeget.nativeapp.inference.ModelRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.json.JSONObject
import org.junit.Assume
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = Application::class)
class DisplayTagHeadTest {

    private lateinit var store: SqliteLibraryStore
    private val model = ModelRegistry.PRIMARY_MODEL_FINGERPRINT

    @Before
    fun setUp() {
        val context = RuntimeEnvironment.getApplication()
        context.databaseList().forEach { context.deleteDatabase(it) }
        store = SqliteLibraryStore(context)
    }

    private data class SyntheticRow(
        val label: String,
        val category: String,
        val scale: Float,
        val bias: Float,
        val weights: ByteArray,
    )

    private fun buildBinary(
        rows: List<SyntheticRow>,
        magic: Int = DisplayTagHead.MAGIC,
        version: Int = DisplayTagHead.VERSION,
        dim: Int = DisplayTagHead.DIM,
    ): ByteArray {
        val palette = rows.map { it.category }.distinct().sorted()
        val catToIdx = palette.withIndex().associate { (idx, cat) -> cat to idx }
        val baos = ByteArrayOutputStream()
        DataOutputStream(baos).use { out ->
            out.writeInt(magic)
            out.writeInt(version)
            out.writeInt(rows.size)
            out.writeInt(dim)
            out.writeInt(palette.size)
            for (cat in palette) {
                val bytes = cat.toByteArray(Charsets.UTF_8)
                out.writeShort(bytes.size)
                out.write(bytes)
            }
            for (row in rows) {
                val bytes = row.label.toByteArray(Charsets.UTF_8)
                out.writeShort(bytes.size)
                out.write(bytes)
                out.writeByte(catToIdx.getValue(row.category))
            }
            val scaleBuf = ByteBuffer.allocate(rows.size * 4).order(ByteOrder.BIG_ENDIAN)
            rows.forEach { scaleBuf.putFloat(it.scale) }
            out.write(scaleBuf.array())

            val biasBuf = ByteBuffer.allocate(rows.size * 4).order(ByteOrder.BIG_ENDIAN)
            rows.forEach { biasBuf.putFloat(it.bias) }
            out.write(biasBuf.array())

            for (row in rows) {
                require(row.weights.size == dim)
                out.write(row.weights)
            }
        }
        return baos.toByteArray()
    }

    private fun unitVec(vararg entries: Pair<Int, Float>): FloatArray {
        val v = FloatArray(DisplayTagHead.DIM)
        for ((idx, value) in entries) v[idx] = value
        var normSq = 0.0
        for (x in v) normSq += x.toDouble() * x.toDouble()
        val norm = sqrt(normSq).toFloat()
        if (norm > 0f) {
            for (i in v.indices) v[i] /= norm
        }
        return v
    }

    private fun rowWithWeights(
        label: String,
        category: String,
        scale: Float,
        bias: Float,
        vararg entries: Pair<Int, Int>,
    ): SyntheticRow {
        val w = ByteArray(DisplayTagHead.DIM)
        for ((idx, value) in entries) w[idx] = value.toByte()
        return SyntheticRow(label, category, scale, bias, w)
    }

    private fun sigmoidRef(x: Float): Float = (1.0 / (1.0 + exp(-x.toDouble()))).toFloat()

    @Test
    fun binaryReaderAndScoringMathParity() {
        val rows = listOf(
            rowWithWeights("pepe the frog", "character", 0.02f, -0.5f, 0 to 100, 1 to 50),
            rowWithWeights("wojak", "character", 0.02f, -0.2f, 0 to 80, 1 to 100),
            rowWithWeights("image macro", "format", 0.01f, 0.3f, 0 to 40, 2 to 60),
            rowWithWeights("nintendo", "topic", 0.03f, -1.0f, 0 to 120),
            rowWithWeights("cat", "topic", 0.015f, -0.1f, 1 to 90),
            rowWithWeights("anime", "topic", 0.01f, -2.5f, 0 to 10),
            rowWithWeights("low_negative", "topic", 0.02f, -3.0f, 0 to -100),
        )
        val raw = buildBinary(rows)
        val head = DisplayTagHead.loadFromStream(ByteArrayInputStream(raw))
        assertEquals(rows.size, head.numLabels)
        assertEquals(DisplayTagHead.DIM, head.dim)

        // Pass an unnormalized vector (scaled by 7.5x) to prove L2 normalization happens before dot product.
        val base = FloatArray(DisplayTagHead.DIM).apply {
            this[0] = 3.0f
            this[1] = 4.0f
        }
        val unnormalized = FloatArray(DisplayTagHead.DIM) { base[it] * 7.5f }
        val unit = unitVec(0 to 3.0f, 1 to 4.0f)

        val expected = rows.map { row ->
            var dot = 0f
            for (c in 0 until DisplayTagHead.DIM) dot += row.weights[c].toInt() * unit[c]
            val prob = sigmoidRef(dot * row.scale + row.bias)
            Triple(row.label, row.category, prob)
        }.sortedByDescending { it.third }.take(5)

        val scored = head.score(unnormalized, k = 5)
        assertEquals(5, scored.size)
        for (i in 0 until 5) {
            assertEquals(expected[i].first, scored[i].label)
            assertEquals(expected[i].second, scored[i].category)
            assertEquals(expected[i].third, scored[i].score, 1e-5f)
            assertEquals("head", scored[i].source)
            assertEquals("head", scored[i].scoreDomain)
            assertEquals("unreviewed", scored[i].confirmation)
            assertEquals("tag-head", scored[i].provenance)
        }

        // Edge cases: zero vector and wrong dimension return empty cleanly.
        assertTrue(head.score(FloatArray(DisplayTagHead.DIM)).isEmpty())
        assertTrue(head.score(FloatArray(128) { 1f }).isEmpty())

        // Invalid magic and version must fail loudly in loadFromStream.
        val badMagic = runCatching {
            DisplayTagHead.loadFromStream(ByteArrayInputStream(buildBinary(rows, magic = 0x12345678)))
        }
        assertTrue(badMagic.isFailure)
        val badVersion = runCatching {
            DisplayTagHead.loadFromStream(ByteArrayInputStream(buildBinary(rows, version = 99)))
        }
        assertTrue(badVersion.isFailure)
    }

    @Test
    fun missingAssetGracefullyNoOps() = runBlocking {
        val context = RuntimeEnvironment.getApplication()
        assertNull(DisplayTagHead.loadAsset(context, "knowledge/nonexistent_display_tag_head.bin"))

        val id = store.insertPending("file:///synthetic/no-asset.png", "no-asset.png", "image", 10L, "1".repeat(64))
        val stockTag = Tag("cat", "topic", 0.42f, source = "prompt", scoreDomain = "prompt", confirmation = "unreviewed")
        store.completeIndex(id, LocalAnalysis(unitVec(0 to 1f), "", listOf(stockTag), ""), model, "")
        val meme = requireNotNull(store.meme(id))

        val shown = DisplayTagHead.displayTagsWithHead(context, store, meme, head = null)
        assertEquals(meme.tags, shown)
    }

    @Test
    fun gateThresholdAndMergePrecedence() = runBlocking {
        val rows = listOf(
            rowWithWeights("pepe the frog", "character", 0.03f, 0.8f, 0 to 120),
            rowWithWeights("wojak", "character", 0.03f, 0.5f, 0 to 110),
            rowWithWeights("reaction image", "format", 0.03f, 0.3f, 0 to 100),
            rowWithWeights("comic", "topic", 0.03f, 0.2f, 0 to 90),
            rowWithWeights("4chan", "topic", 0.03f, 0.1f, 0 to 80),
            rowWithWeights("tail_sixth", "topic", 0.03f, -2.0f, 0 to 10),
        )
        val head = DisplayTagHead.loadFromStream(ByteArrayInputStream(buildBinary(rows)))
        val vec = unitVec(0 to 1f)

        val humanPepe = Tag(
            label = "pepe the frog",
            category = "character",
            score = 0.25f,
            source = "manual",
            scoreDomain = "user",
            confirmation = "confirmed",
            provenance = "user",
        )
        val openVocabWojak = Tag(
            label = "wojak",
            category = "character",
            score = 0.35f,
            source = "open_vocab",
            scoreDomain = "open-vocab",
            confirmation = "unreviewed",
            provenance = "open-vocab",
        )
        val stored = listOf(humanPepe, openVocabWojak)

        // Below threshold (p < 0.5): 0 head tags added.
        val belowGate = head.mergeDisplayTags(stored, vec, stage1MemeProbability = 0.499f)
        assertEquals(stored, belowGate)
        assertTrue(belowGate.none { it.source == DisplayTagHead.SOURCE })

        // At/above threshold (p >= 0.5): top-5 merged, confirmed human & open_vocab tags win, rejected suppressed.
        val atGate = head.mergeDisplayTags(
            storedTags = stored,
            imageVec = vec,
            stage1MemeProbability = 0.500f,
            rejectedLabels = listOf("4chan"),
        )
        val byLabel = atGate.associateBy { it.label }
        assertEquals("manual", byLabel["pepe the frog"]?.source)
        assertEquals("confirmed", byLabel["pepe the frog"]?.confirmation)
        assertEquals("open_vocab", byLabel["wojak"]?.source)
        assertEquals("head", byLabel["reaction image"]?.source)
        assertEquals("head", byLabel["comic"]?.source)
        assertFalse("Rejected label must not appear in display tags", "4chan" in byLabel)
        assertFalse("6th label outside top-5 must not appear", "tail_sixth" in byLabel)

        // End-to-end stage-1 gate evaluation via DisplayTagHead.displayTagsFor.
        val context = RuntimeEnvironment.getApplication()
        val memeVec = unitVec(0 to 0.95f, 1 to 0.30f)
        val photoVec = unitVec(10 to 0.95f, 11 to 0.30f)
        val gateAnchors = listOf(
            CuratedLabelDef("meme_anchor_0", "meme", "format", emptyList(), memeVec, emptyList()),
        ) to listOf(
            NegativeAnchorDef("ordinary_anchor_0", photoVec),
        )

        val memeId = store.insertPending("file:///synthetic/meme.png", "meme.png", "image", 100L, "2".repeat(64))
        store.completeIndex(memeId, LocalAnalysis(memeVec, "", emptyList(), ""), model, "")
        // Non-meme visual vector carrying short incidental OCR (e.g., street sign) must NOT clear p >= 0.5 on OCR bonus.
        val signPhotoVec = unitVec(25 to 1f)
        val signPhotoId = store.insertPending("file:///synthetic/sign.png", "sign.png", "image", 101L, "3".repeat(64))
        store.completeIndex(signPhotoId, LocalAnalysis(signPhotoVec, "EXIT OPEN 24 HOURS", emptyList(), ""), model, "")
        val photoId = store.insertPending("file:///synthetic/photo.png", "photo.png", "image", 102L, "4".repeat(64))
        store.completeIndex(photoId, LocalAnalysis(photoVec, "", emptyList(), ""), model, "")
        val wrongModelId = store.insertPending("file:///synthetic/old.png", "old.png", "image", 103L, "5".repeat(64))
        store.completeIndex(wrongModelId, LocalAnalysis(memeVec, "", emptyList(), ""), "legacy-incompatible-model", "")

        val memeShown = DisplayTagHead.displayTagsWithHead(context, store, requireNotNull(store.meme(memeId)), head, openVocab = null, gateAnchors = gateAnchors)
        assertEquals(5, memeShown.count { it.source == DisplayTagHead.SOURCE })

        val signPhotoShown = DisplayTagHead.displayTagsWithHead(context, store, requireNotNull(store.meme(signPhotoId)), head, openVocab = null, gateAnchors = gateAnchors)
        assertTrue("Non-meme with short incidental OCR must stay below p=0.5 gate", signPhotoShown.none { it.source == DisplayTagHead.SOURCE })

        val photoShown = DisplayTagHead.displayTagsWithHead(context, store, requireNotNull(store.meme(photoId)), head, openVocab = null, gateAnchors = gateAnchors)
        assertTrue("Stage-1 rejected photo must get 0 head tags", photoShown.none { it.source == DisplayTagHead.SOURCE })

        val wrongModelShown = DisplayTagHead.displayTagsWithHead(context, store, requireNotNull(store.meme(wrongModelId)), head, openVocab = null, gateAnchors = gateAnchors)
        assertTrue("Incompatible embedding model must get 0 head tags", wrongModelShown.none { it.source == DisplayTagHead.SOURCE })
    }

    @Test
    fun displayHeadTagsNeverContaminateSearchOrFtsOrVoteState() = runBlocking {
        val context = RuntimeEnvironment.getApplication()
        val memeVec = unitVec(0 to 0.95f, 1 to 0.30f)
        val photoVec = unitVec(10 to 0.95f, 11 to 0.30f)
        val gateAnchors = listOf(
            CuratedLabelDef("meme_anchor_0", "meme", "format", emptyList(), memeVec, emptyList()),
        ) to listOf(
            NegativeAnchorDef("ordinary_anchor_0", photoVec),
        )
        val rows = listOf(
            rowWithWeights("xylophone_head_only", "topic", 0.03f, 0.9f, 0 to 125),
            rowWithWeights("quokka_head_only", "character", 0.03f, 0.7f, 0 to 115),
            rowWithWeights("zephyr_head_only", "format", 0.03f, 0.5f, 0 to 105),
            rowWithWeights("narwhal_head_only", "topic", 0.03f, 0.3f, 0 to 95),
            rowWithWeights("platypus_head_only", "topic", 0.03f, 0.1f, 0 to 85),
        )
        val head = DisplayTagHead.loadFromStream(ByteArrayInputStream(buildBinary(rows)))

        val catTag = Tag("cat", "topic", 0.45f, source = "prompt", scoreDomain = "prompt", confirmation = "unreviewed")
        val trainTag = Tag("train", "topic", 0.45f, source = "prompt", scoreDomain = "prompt", confirmation = "unreviewed")

        val idA = store.insertPending("file:///synthetic/a.png", "a.png", "image", 200L, "a".repeat(64))
        store.completeIndex(idA, LocalAnalysis(memeVec, "POV WHEN YOUR CAT STEALS THE KEYBOARD", listOf(catTag), "keyboard"), model, "")
        store.setCaption(idA, "orange cat sleeping on a mechanical keyboard", emptyList(), null)

        val idB = store.insertPending("file:///synthetic/b.png", "b.png", "image", 201L, "b".repeat(64))
        store.completeIndex(idB, LocalAnalysis(photoVec, "", listOf(trainTag), "railway"), model, "")
        store.setCaption(idB, "blue train crossing a mountain bridge", emptyList(), null)

        val idC = store.insertPending("file:///synthetic/c.png", "c.png", "image", 202L, "c".repeat(64))
        store.completeIndex(idC, LocalAnalysis(photoVec, "", listOf(catTag), "tabby"), model, "")
        store.setCaption(idC, "orange tabby cat napping on a couch", emptyList(), null)

        // Baseline search & store state before computing display tags.
        val baseCaptionHits = store.search("orange cat sleeping", null)
        val baseTagHits = store.search("", null, tag = "cat")
        val baseTagLabels = store.tagLabels()
        val baseTagCounts = store.tagCounts()
        val baseHumanLabels = store.humanLabels()

        // Resolve display tags for meme A (passes stage-1 gate p >= 0.5).
        val memeA = requireNotNull(store.meme(idA))
        val displayTags = DisplayTagHead.displayTagsWithHead(context, store, memeA, head, openVocab = null, gateAnchors = gateAnchors)
        assertTrue(
            "Head tag must appear on display surface when gate p >= 0.5",
            displayTags.any { it.label == "xylophone_head_only" && it.source == DisplayTagHead.SOURCE },
        )

        // Exact invariance on caption search, tag search, tag vocab, human labels, and stored tags.
        val afterCaptionHits = store.search("orange cat sleeping", null)
        val afterTagHits = store.search("", null, tag = "cat")
        assertEquals(baseCaptionHits.map { it.meme.id to it.score }, afterCaptionHits.map { it.meme.id to it.score })
        assertEquals(baseTagHits.map { it.meme.id to it.score }, afterTagHits.map { it.meme.id to it.score })

        assertTrue("Head-only tag must not match caption/text search", store.search("xylophone_head_only", null).isEmpty())
        assertTrue("Head-only tag must not match tag filter search", store.search("", null, tag = "xylophone_head_only").isEmpty())
        assertEquals(baseTagLabels, store.tagLabels())
        assertEquals(baseTagCounts, store.tagCounts())
        assertEquals(baseHumanLabels.size, store.humanLabels().size)

        val storedAfter = requireNotNull(store.meme(idA))
        assertTrue(storedAfter.tags.none { it.source == DisplayTagHead.SOURCE || it.label == "xylophone_head_only" })
        assertFalse(storedAfter.extraTerms.contains("xylophone_head_only"))

        // Verify FTS and SearchVocab backing table contain 0 entries for head-only tags.
        SqliteLibraryDbHelper(context).use { helper ->
            val db = helper.readableDatabase
            db.rawQuery(
                "SELECT COUNT(*) FROM meme_search_fts WHERE tags LIKE ? OR extra_terms LIKE ?",
                arrayOf("%xylophone_head_only%", "%xylophone_head_only%"),
            ).use { cursor ->
                assertTrue(cursor.moveToFirst())
                assertEquals(0, cursor.getInt(0))
            }
            db.rawQuery(
                "SELECT COUNT(*) FROM meme_search_terms WHERE term LIKE ?",
                arrayOf("%xylophone%"),
            ).use { cursor ->
                assertTrue(cursor.moveToFirst())
                assertEquals(0, cursor.getInt(0))
            }
        }
    }

    @Test
    fun realExportedBinaryMatchesPythonGoldenWhenProvided() {
        val binPath = System.getenv("DISPLAY_TAG_HEAD_VERIFY_BIN")
        val goldenPath = System.getenv("DISPLAY_TAG_HEAD_VERIFY_GOLDEN")
        Assume.assumeTrue("Set DISPLAY_TAG_HEAD_VERIFY_BIN to verify real exported weights", !binPath.isNullOrBlank())

        val file = File(requireNotNull(binPath))
        assertTrue("Expected exported bin at $binPath", file.isFile)
        val head = file.inputStream().use { DisplayTagHead.loadFromStream(it) }
        assertEquals(5990, head.numLabels)
        assertEquals(DisplayTagHead.DIM, head.dim)
        assertNotNull(head.labels.firstOrNull())

        val goldenFile = goldenPath?.takeIf { it.isNotBlank() }?.let(::File)
        assertNotNull("DISPLAY_TAG_HEAD_VERIFY_GOLDEN must accompany DISPLAY_TAG_HEAD_VERIFY_BIN", goldenFile)
        assertTrue("Expected golden JSON at $goldenPath", requireNotNull(goldenFile).isFile)
        val root = JSONObject(goldenFile.readText(Charsets.UTF_8))
        val k = root.getInt("k")
        val cases = root.getJSONArray("cases")
        assertTrue(cases.length() >= 3)
        for (c in 0 until cases.length()) {
            val item = cases.getJSONObject(c)
            val vecArr = item.getJSONArray("vector")
            val vec = FloatArray(vecArr.length()) { vecArr.getDouble(it).toFloat() }
            val expectedTop = item.getJSONArray("top")
            val actual = head.score(vec, k = k)
            assertEquals(expectedTop.length(), actual.size)
            for (i in 0 until expectedTop.length()) {
                val exp = expectedTop.getJSONObject(i)
                assertEquals("case $c slot $i label", exp.getString("label"), actual[i].label)
                assertEquals("case $c slot $i category", exp.getString("category"), actual[i].category)
                assertEquals("case $c slot $i score", exp.getDouble("score").toFloat(), actual[i].score, 1e-4f)
                assertEquals(DisplayTagHead.SOURCE, actual[i].source)
                assertEquals(DisplayTagHead.SCORE_DOMAIN, actual[i].scoreDomain)
                assertEquals(DisplayTagHead.CONFIRMATION, actual[i].confirmation)
                assertEquals(DisplayTagHead.PROVENANCE, actual[i].provenance)
            }
        }
    }
}
