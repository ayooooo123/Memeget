package com.memeget.nativeapp.data

import android.app.Application
import com.memeget.nativeapp.LocalAnalysis
import com.memeget.nativeapp.SqliteLibraryStore
import com.memeget.nativeapp.Tag
import com.memeget.nativeapp.inference.ModelRegistry
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = Application::class)
class SearchPreloadAndLatencyTest {

    private fun unitVec(seed: Int): FloatArray {
        val v = FloatArray(512) { d -> sin((seed * 31 + d) * 0.037).toFloat() + cos((seed + d * 7) * 0.019).toFloat() }
        var sum = 0.0
        for (x in v) sum += x * x
        val inv = (1.0 / sqrt(sum.coerceAtLeast(1e-12))).toFloat()
        for (d in v.indices) v[d] *= inv
        return v
    }

    @Test
    fun stage1ColdLexicalAndColdHybridMatchWarmIndexExactlyAcrossParallelChunks() = runBlocking {
        val ctx = RuntimeEnvironment.getApplication()
        val store = SqliteLibraryStore(ctx)
        val model = ModelRegistry.PRIMARY_MODEL_FINGERPRINT

        // 320 memes crosses the parallel chunk threshold (>= 256) in both Stage-1 tokenization and Stage-2 hydration.
        val queries = listOf(
            "angry cat" to unitVec(17),
            "side eye" to unitVec(83),
            "rare air" to unitVec(211),
            "reaction face" to unitVec(305),
        )
        for (i in 0 until 320) {
            val ocr = when (i) {
                17 -> "angry cat staring at salad"
                83 -> "awkward side eye glance"
                211 -> "we are breathing rare air here"
                305 -> "shocked reaction face in meeting"
                else -> "meme item $i with text token_${i % 19}"
            }
            val caption = if (i % 3 == 0) "funny meme about topic_${i % 23}" else ""
            val tags = listOf(
                Tag(if (i == 17) "angry cat" else "topic_${i % 29}", "topic", 0.9f, "auto"),
                Tag("reaction", "reaction", 0.7f, "auto"),
            )
            val id = store.insertPending("content://test/m$i", "m$i.jpg", "image", 1_700_000_000_000L + i)
            store.completeIndex(id, LocalAnalysis(unitVec(i), ocr, tags, "extra_${i % 13}"), model, "")
            if (caption.isNotEmpty()) store.setCaption(id, caption, tags, null)
        }

        // Fresh store instance: resident index is completely cold (neither Stage 1 nor Stage 2 built).
        val coldStore = SqliteLibraryStore(ctx)
        val coldLex = queries.map { (q, _) -> coldStore.search(q, null, null, null, 25, null) }

        // Cold hybrid search on a brand-new store must hydrate Stage 2 rather than fall back to diverging SQLite scores.
        val coldHybridStore = SqliteLibraryStore(ctx)
        val coldHyb = queries.map { (q, vec) -> coldHybridStore.search(q, vec, null, null, 25, null) }

        // Explicitly warm index on a third store and compare exact IDs and scores.
        val warmStore = SqliteLibraryStore(ctx)
        warmStore.warmSearchIndex()
        val warmLex = queries.map { (q, _) -> warmStore.search(q, null, null, null, 25, null) }
        val warmHyb = queries.map { (q, vec) -> warmStore.search(q, vec, null, null, 25, null) }

        for (qi in queries.indices) {
            assertEquals("lexical IDs differ for ${queries[qi].first}", warmLex[qi].map { it.meme.id }, coldLex[qi].map { it.meme.id })
            for (k in warmLex[qi].indices) {
                assertEquals(warmLex[qi][k].score, coldLex[qi][k].score, 1e-6f)
            }
            assertEquals("hybrid IDs differ for ${queries[qi].first}", warmHyb[qi].map { it.meme.id }, coldHyb[qi].map { it.meme.id })
            for (k in warmHyb[qi].indices) {
                assertEquals(warmHyb[qi][k].score, coldHyb[qi][k].score, 1e-6f)
            }
        }
    }

    @Test
    fun concurrentWarmSearchFormatAndMutationStayConsistent() = runBlocking {
        val ctx = RuntimeEnvironment.getApplication()
        val store = SqliteLibraryStore(ctx)
        val model = ModelRegistry.PRIMARY_MODEL_FINGERPRINT
        val sharedVec = unitVec(42)
        val ids = ArrayList<Long>()
        for (i in 0 until 8) {
            val id = store.insertPending("content://test/c$i", "c$i.jpg", "image", 1_700_000_000_000L + i)
            val vec = if (i < 3) sharedVec else unitVec(100 + i)
            store.completeIndex(id, LocalAnalysis(vec, "cluster phrase $i", listOf(Tag("cat", "topic", 0.9f)), ""), model, "")
            ids.add(id)
        }

        val cold = SqliteLibraryStore(ctx)
        val warmJob = async { cold.warmSearchIndex() }
        val lexJob = async { cold.search("cluster phrase", null, null, null, 10, null) }
        val hybJob = async { cold.search("cluster phrase", sharedVec, null, null, 10, null) }
        val fmtJob = async { cold.memeFormats() }

        warmJob.await()
        assertTrue(lexJob.await().isNotEmpty())
        assertTrue(hybJob.await().isNotEmpty())
        // Three identical vectors must form a format group even when requested concurrently with cold Stage-1/Stage-2 warmup.
        assertTrue("memeFormats must wait for Stage-2 vectors", fmtJob.await().any { it.ids.size >= 3 })

        // Mutate a row and delete another; subsequent search must reflect both immediately.
        cold.manualTag(listOf(ids[0]), "xylophone_unique", "topic")
        val taggedHits = cold.search("xylophone_unique", null, null, null, 10, null)
        assertEquals(listOf(ids[0]), taggedHits.map { it.meme.id })

        cold.delete(listOf(ids[0]))
        val afterDelete = cold.search("xylophone_unique", null, null, null, 10, null)
        assertTrue(afterDelete.isEmpty())
    }

    @Test
    fun paddedPhraseHelperMatchesContainsPhraseOnBoundaries() {
        val docs = listOf("", "angry", "angry cat", "very angry cat meme", "angrycat")
        val phrases = listOf("", "angry", "angry cat", "cat meme", "angrycat", "gry ca")
        for (doc in docs) {
            val paddedDoc = SearchText.padPhraseDoc(doc)
            for (phrase in phrases) {
                val expected = SearchText.containsPhrase(doc, phrase)
                val paddedQuery = if (phrase.isBlank()) "" else " $phrase "
                assertEquals("mismatch doc='$doc' phrase='$phrase'", expected, SearchText.containsPaddedPhrase(paddedDoc, paddedQuery))
            }
        }
    }

    @Test
    fun vocabCorrectionsAndBatchCslsMatchScalarExactly() {
        val vocab = SearchVocab.fromCounts(mapOf("angry" to 12, "angri" to 2, "angel" to 5, "banana" to 10))
        assertEquals(listOf("angry", "angri"), vocab.corrections("angr", limit = 2))
        assertFalse(vocab.has("angr"))

        val bank = FloatArray(16 * 512)
        for (b in 0 until 16) System.arraycopy(unitVec(500 + b), 0, bank, b * 512, 512)
        val count = 6
        val flat = FloatArray(count * 512)
        for (i in 0 until count) System.arraycopy(unitVec(700 + i), 0, flat, i * 512, 512)
        val batch = SearchRanking.computeCandidateCslsHubnessBatch(flat, count, bank, 16, 10)
        for (i in 0 until count) {
            val scalar = SearchRanking.computeCandidateCslsHubness(unitVec(700 + i), bank, 16, 10)
            assertEquals(scalar, batch[i], 0.0f)
        }
    }
}
