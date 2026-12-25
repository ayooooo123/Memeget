package com.memeget.nativeapp

import android.app.Application
import android.content.ContentValues
import android.content.Context
import android.content.ContextWrapper
import android.database.sqlite.SQLiteDatabase
import android.graphics.Bitmap
import androidx.work.testing.WorkManagerTestInitHelper
import com.memeget.nativeapp.data.FloatBlob
import com.memeget.nativeapp.data.OcrRegionCodec
import com.memeget.nativeapp.data.SqliteLibraryDbHelper
import com.memeget.nativeapp.editor.CaptionCacheOutcome
import com.memeget.nativeapp.editor.CaptionDetectionController
import com.memeget.nativeapp.editor.CaptionDetectionState
import com.memeget.nativeapp.editor.CaptionEntryDecision
import com.memeget.nativeapp.inference.ModelRegistry
import com.memeget.nativeapp.util.DebugTimingLog
import com.memeget.nativeapp.util.SearchPassKind
import com.memeget.nativeapp.util.ShareMediaKind
import expo.modules.memegetbg.SubjectCutoutResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], application = Application::class)
class OcrRegionsCacheAndTimingTest {
    @get:Rule val temporary = TemporaryFolder()

    private lateinit var context: Context
    private lateinit var store: SqliteLibraryStore
    private lateinit var files: LibraryFiles
    private lateinit var engine: FakeInferenceEngine
    private lateinit var knowledge: LocalKnowledge
    private lateinit var cloud: CloudAssistant
    private val model = ModelRegistry.PRIMARY_MODEL_FINGERPRINT

    @Before
    fun setUp() = runBlocking {
        val base = RuntimeEnvironment.getApplication()
        val filesRoot = temporary.newFolder("files")
        val cacheRoot = temporary.newFolder("cache")
        context = object : ContextWrapper(base) {
            override fun getFilesDir(): File = filesRoot
            override fun getCacheDir(): File = cacheRoot
        }
        context.databaseList().forEach { context.deleteDatabase(it) }
        WorkManagerTestInitHelper.initializeTestWorkManager(context)
        store = SqliteLibraryStore(context)
        store.setSetting("background.enabled", "1")
        store.setSetting("background.pauseLowBattery", "0")
        store.setSetting("background.pauseHot", "0")
        files = LibraryFiles(context, store)
        engine = FakeInferenceEngine()
        knowledge = LocalKnowledge(context, store, engine)
        cloud = CloudAssistant(context, store, engine)
    }

    @After
    fun tearDown() {
        WorkManagerTestInitHelper.closeWorkDatabase()
    }

    private fun writeTinyJpeg(name: String): File {
        val out = File(temporary.newFolder("img_$name"), name)
        val bmp = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        FileOutputStream(out).use { bmp.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        bmp.recycle()
        return out
    }

    private fun unitAxis(axis: Int = 0): FloatArray = FloatArray(512).apply { this[axis % 512] = 1f }

    // -----------------------------------------------------------------------
    // 1. Three-state OCR cache tests (not indexed, OCR failed, OCR succeeded empty)
    // -----------------------------------------------------------------------

    @Test
    fun case1_notIndexedYetWithBlankOcrMustNotSkipOcr() = runBlocking {
        val img = writeTinyJpeg("unindexed.jpg")
        val id = store.insertPending("file://${img.absolutePath}", "unindexed.jpg", "image", 1_000L)

        val meme = requireNotNull(store.meme(id))
        assertEquals("", meme.ocr)
        assertTrue(meme.pending)
        assertNull("Unindexed meme must keep ocrRegions == null", meme.ocrRegions)
        assertNull("Direct DB lookup must return null for unindexed meme", store.ocrRegions(id))
        assertEquals(
            CaptionEntryDecision.RunOcr,
            CaptionDetectionController.resolveCachedEntry(meme.ocrRegions),
        )
    }

    @Test
    fun case2_ocrFailureDuringIndexingLeavesRegionsNullAndMustNotSkipOcr() = runBlocking {
        val img = writeTinyJpeg("ocr_fail.jpg")
        val id = store.insertPending("file://${img.absolutePath}", "ocr_fail.jpg", "image", 2_000L)

        engine.onRecognize = { throw IllegalStateException("CRAFT model failed") }
        val coordinator = IndexCoordinator(context, store, files, engine, knowledge, cloud)
        coordinator.runPending()

        val meme = requireNotNull(store.meme(id))
        assertEquals("", meme.ocr)
        assertTrue("Expected index_error recorded after OCR failure", meme.indexError.isNotBlank())
        assertNull("Failed OCR must NOT store empty [] proof", meme.ocrRegions)
        assertNull("DB lookup must stay null after OCR failure", store.ocrRegions(id))
        assertEquals(
            CaptionEntryDecision.RunOcr,
            CaptionDetectionController.resolveCachedEntry(store.ocrRegions(id)),
        )
    }

    @Test
    fun case3_ocrSucceededWithZeroTextPersistsEmptyProofAndSkipsOcr() = runBlocking {
        val img = writeTinyJpeg("blank_template.jpg")
        val id = store.insertPending("file://${img.absolutePath}", "blank_template.jpg", "image", 3_000L)

        val calls = AtomicInteger(0)
        engine.onRecognize = {
            calls.incrementAndGet()
            emptyList()
        }
        val coordinator = IndexCoordinator(context, store, files, engine, knowledge, cloud)
        coordinator.runPending()

        assertEquals(1, calls.get())
        val meme = requireNotNull(store.meme(id))
        assertEquals("", meme.ocr)
        assertFalse(meme.pending)
        val savedRegions = requireNotNull(meme.ocrRegions) {
            "Completed zero-text OCR must store non-null emptyList proof"
        }
        assertTrue(savedRegions.isEmpty())
        assertEquals(emptyList<TextRegion>(), store.ocrRegions(id))
        assertEquals(
            CaptionEntryDecision.SkipOcrEmpty,
            CaptionDetectionController.resolveCachedEntry(store.ocrRegions(id)),
        )
    }

    @Test
    fun indexTimeSavesTextRegionsAndReusesThemWithoutRerunningOcr() = runBlocking {
        val img = writeTinyJpeg("with_caption.jpg")
        val id = store.insertPending("file://${img.absolutePath}", "with_caption.jpg", "image", 4_000L)

        val expected = listOf(
            TextRegion("TOP LINE", 0.94f, 0.12f, 0.05f, 0.76f, 0.08f),
            TextRegion("BOTTOM LINE", 0.91f, 0.14f, 0.84f, 0.72f, 0.09f),
        )
        engine.onRecognize = { expected }
        val coordinator = IndexCoordinator(context, store, files, engine, knowledge, cloud)
        coordinator.runPending()

        val meme = requireNotNull(store.meme(id))
        assertEquals("TOP LINE BOTTOM LINE", meme.ocr)
        assertEquals(expected, meme.ocrRegions)
        val decision = CaptionDetectionController.resolveCachedEntry(store.ocrRegions(id))
        assertTrue(decision is CaptionEntryDecision.UseCachedSlots)
        val slots = (decision as CaptionEntryDecision.UseCachedSlots).slots
        assertEquals(2, slots.size)
        assertEquals("TOP LINE", slots[0].text)
        assertEquals("BOTTOM LINE", slots[1].text)
    }

    @Test
    fun importedAnalysisWithBlankOcrDoesNotFakeEmptyRegionProof() = runBlocking {
        val img = writeTinyJpeg("imported_no_boxes.jpg")
        val id = store.insertPending("file://${img.absolutePath}", "imported_no_boxes.jpg", "image", 5_000L)
        store.completeIndex(
            id = id,
            analysis = LocalAnalysis(unitAxis(2), "", emptyList(), "", emptyList(), ocrRegions = null),
            model = model,
            thumbUri = "",
        )
        assertNull("Imported/legacy completeIndex without ocrRegions must leave column NULL", store.ocrRegions(id))
        assertEquals(
            CaptionEntryDecision.RunOcr,
            CaptionDetectionController.resolveCachedEntry(store.ocrRegions(id)),
        )
    }

    @Test
    fun corruptOrBlankRegionJsonFailsClosedToNull() {
        assertNull(OcrRegionCodec.deserialize(null))
        assertNull(OcrRegionCodec.deserialize(""))
        assertNull(OcrRegionCodec.deserialize("   "))
        assertNull(OcrRegionCodec.deserialize("not-json"))
        assertNull(OcrRegionCodec.deserialize("{\"bad\":true}"))
        assertNull(OcrRegionCodec.deserialize("[{\"t\":\"missing_coords\"}]"))
        assertEquals(emptyList<TextRegion>(), OcrRegionCodec.deserialize("[]"))
    }

    // -----------------------------------------------------------------------
    // 2. Non-blocking Caption open + late-box overwrite protection
    // -----------------------------------------------------------------------

    @Test
    fun captionOpensUsableImmediatelyWhileDetectionIsInFlight() {
        val initial = CaptionDetectionController.startDetection(CaptionDetectionState())
        assertTrue(initial.isDetecting)
        assertTrue(
            "Quick-add Top/Bottom Caption must stay usable immediately while OCR runs",
            CaptionDetectionController.shouldShowQuickAdd(initial),
        )
    }

    @Test
    fun lateBoxesNeverOverwriteTextAlreadyTypedByUser() {
        val detecting = CaptionDetectionController.startDetection(CaptionDetectionState())
        val afterTyping = CaptionDetectionController.onUserTyped(detecting, "WHEN THE BUILD PASSES")

        val lateRegions = listOf(TextRegion("OLD MEME CAPTION", 0.95f, 0.1f, 0.05f, 0.8f, 0.1f))
        val outcome = CaptionDetectionController.applyDetectionResult(
            state = afterTyping,
            regions = lateRegions,
            isAutoDetect = true,
            externalUserEdited = false,
        )

        assertNull("Late auto-detect must not steal selection", outcome.autoSelectedSlot)
        assertEquals("WHEN THE BUILD PASSES", outcome.state.replaceText)
        assertNull(outcome.state.selectedSlot)
        assertEquals(1, outcome.state.detectedSlots.size)
        assertFalse(outcome.state.isDetecting)
    }

    @Test
    fun lateBoxesNeverOverwriteManualBoxOrMovedCanvasLayer() {
        val detecting = CaptionDetectionController.startDetection(CaptionDetectionState())
        val afterManualMove = CaptionDetectionController.onUserMovedManualBox(
            CaptionDetectionController.onUserToggledManual(detecting, true),
        )
        val lateRegions = listOf(TextRegion("DETECTED TEXT", 0.95f, 0.1f, 0.05f, 0.8f, 0.1f))

        val manualOutcome = CaptionDetectionController.applyDetectionResult(
            state = afterManualMove,
            regions = lateRegions,
            isAutoDetect = true,
            externalUserEdited = false,
        )
        assertNull(manualOutcome.autoSelectedSlot)
        assertTrue(manualOutcome.state.manualMode)
        assertEquals("", manualOutcome.state.replaceText)

        val canvasEditedOutcome = CaptionDetectionController.applyDetectionResult(
            state = detecting,
            regions = lateRegions,
            isAutoDetect = true,
            externalUserEdited = true,
        )
        assertNull("Canvas layer edit must block late auto-select", canvasEditedOutcome.autoSelectedSlot)
        assertNull(canvasEditedOutcome.state.selectedSlot)
        assertEquals("", canvasEditedOutcome.state.replaceText)
    }

    @Test
    fun untouchedSessionAutoSelectsFirstSlotOnCompletion() {
        val detecting = CaptionDetectionController.startDetection(CaptionDetectionState())
        val regions = listOf(TextRegion("FIRST SLOT", 0.95f, 0.1f, 0.06f, 0.8f, 0.1f))
        val outcome = CaptionDetectionController.applyDetectionResult(
            state = detecting,
            regions = regions,
            isAutoDetect = true,
            externalUserEdited = false,
        )
        assertNotNull(outcome.autoSelectedSlot)
        assertEquals("FIRST SLOT", outcome.state.replaceText)
        assertEquals(outcome.autoSelectedSlot, outcome.state.selectedSlot)
    }

    // -----------------------------------------------------------------------
    // 3. Real-size additive DB upgrade test (2,500 memes, 1,445 exemplars, 15 settings)
    // -----------------------------------------------------------------------

    @Test
    fun additiveSchemaUpgradePreservesRealSize2500MemeDatabase() = runBlocking {
        val totalMemes = 2_500
        val totalExemplars = 1_445
        val totalSettings = 15

        val dbFile = context.getDatabasePath(SqliteLibraryDbHelper.DATABASE_NAME)
        dbFile.parentFile?.mkdirs()
        context.deleteDatabase(SqliteLibraryDbHelper.DATABASE_NAME)
        createLegacyPreChangeDatabase(dbFile, totalMemes, totalExemplars, totalSettings)

        val upgraded = SqliteLibraryStore(context)
        assertEquals(totalMemes, upgraded.count())
        assertEquals(totalExemplars, upgraded.exemplars().size)
        for (s in 1..totalSettings) {
            assertEquals("val_$s", upgraded.setting("setting_$s"))
        }

        // Every migrated legacy row must start with ocrRegions == null (never falsely marked empty)
        assertNull(upgraded.ocrRegions(3L))
        assertNull(upgraded.ocrRegions(1337L))
        val sentinel = requireNotNull(upgraded.meme(1337L))
        assertEquals("rare_migration_sentinel_phrase", sentinel.ocr)
        assertNull(sentinel.ocrRegions)

        // Existing FTS search continues working after upgrade
        val hits = upgraded.search("rare_migration_sentinel_phrase", null)
        assertEquals(listOf(1337L), hits.map { it.meme.id })

        // Lazy backfill on first open persists cleanly
        val filled = listOf(TextRegion("BACKFILLED", 0.92f, 0.1f, 0.1f, 0.8f, 0.1f))
        upgraded.setOcrRegions(1337L, filled)
        assertEquals(filled, upgraded.ocrRegions(1337L))
        assertEquals(filled, requireNotNull(upgraded.meme(1337L)).ocrRegions)

        assertDatabaseIntegrityAndCounts(dbFile, totalMemes)
    }

    private fun createLegacyPreChangeDatabase(
        dbFile: File,
        totalMemes: Int,
        totalExemplars: Int,
        totalSettings: Int,
    ) {
        SQLiteDatabase.openOrCreateDatabase(dbFile, null).use { raw ->
            raw.version = SqliteLibraryDbHelper.DATABASE_VERSION
            createLegacyTables(raw)
            populateLegacyRows(raw, totalMemes, totalExemplars, totalSettings)
        }
    }

    private fun createLegacyTables(raw: SQLiteDatabase) {
        raw.execSQL(
            """
            CREATE TABLE memes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                uri TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                ocr_text TEXT NOT NULL DEFAULT '',
                caption TEXT NOT NULL DEFAULT '',
                transcript TEXT NOT NULL DEFAULT '',
                tags TEXT NOT NULL DEFAULT '[]',
                extra_terms TEXT NOT NULL DEFAULT '',
                thumb_uri TEXT NOT NULL DEFAULT '',
                indexed_at INTEGER NOT NULL,
                modified_at INTEGER NOT NULL DEFAULT 0,
                pending INTEGER NOT NULL DEFAULT 0,
                index_error TEXT NOT NULL DEFAULT '',
                vision_state TEXT NOT NULL DEFAULT 'pending',
                audio_state TEXT NOT NULL DEFAULT 'none',
                content_hash TEXT NOT NULL DEFAULT '',
                cloud_caption TEXT NOT NULL DEFAULT '',
                cloud_terms TEXT NOT NULL DEFAULT '',
                legacy_imported INTEGER NOT NULL DEFAULT 0,
                embedding BLOB,
                visual_embedding BLOB,
                visual_model TEXT NOT NULL DEFAULT '',
                caption_embedding BLOB,
                cloud_observation TEXT NOT NULL DEFAULT '',
                rejected_labels TEXT NOT NULL DEFAULT '[]',
                analysis_imported INTEGER NOT NULL DEFAULT 0,
                vlm_ocr TEXT NOT NULL DEFAULT '',
                copy_count INTEGER NOT NULL DEFAULT 0,
                last_copied_at INTEGER NOT NULL DEFAULT 0
            );
            """.trimIndent()
        )
        raw.execSQL(
            """
            CREATE TABLE vectors (
                id INTEGER PRIMARY KEY,
                image BLOB NOT NULL,
                caption BLOB,
                visual BLOB,
                visual_model TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL,
                scenes BLOB
            );
            """.trimIndent()
        )
        raw.execSQL(
            """
            CREATE TABLE exemplars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                category TEXT NOT NULL,
                vector BLOB NOT NULL,
                associations TEXT NOT NULL DEFAULT '[]',
                source_uri TEXT NOT NULL DEFAULT '',
                is_positive INTEGER NOT NULL DEFAULT 1,
                origin TEXT NOT NULL DEFAULT 'self',
                pack TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL DEFAULT 'MobileCLIP-S2:stock',
                created_at INTEGER NOT NULL
            );
            """.trimIndent()
        )
        raw.execSQL("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);")
        raw.execSQL("CREATE TABLE content_hashes (hash TEXT PRIMARY KEY, uri TEXT NOT NULL);")
        raw.execSQL(
            """
            CREATE VIRTUAL TABLE meme_search_fts USING fts4(
                name, ocr, caption, transcript, tags, extra_terms, tokenize=unicode61
            );
            """.trimIndent()
        )
    }

    private fun populateLegacyRows(
        raw: SQLiteDatabase,
        totalMemes: Int,
        totalExemplars: Int,
        totalSettings: Int,
    ) {
        val vecBytes = FloatBlob.toBytes(unitAxis(3))
        raw.beginTransaction()
        try {
            insertLegacyMemes(raw, totalMemes, vecBytes)
            for (e in 1..totalExemplars) {
                val ecv = ContentValues().apply {
                    put("label", "label_${e % 100}")
                    put("category", "topic")
                    put("vector", vecBytes)
                    put("associations", "[]")
                    put("source_uri", "file:///synthetic/library/meme_${(e % totalMemes) + 1}.jpg")
                    put("is_positive", 1)
                    put("origin", "self")
                    put("pack", "")
                    put("model", model)
                    put("created_at", 1_700_000_000_000L + e)
                }
                raw.insertOrThrow("exemplars", null, ecv)
            }
            for (s in 1..totalSettings) {
                val scv = ContentValues().apply {
                    put("key", "setting_$s")
                    put("value", "val_$s")
                }
                raw.insertOrThrow("settings", null, scv)
            }
            raw.setTransactionSuccessful()
        } finally {
            raw.endTransaction()
        }
    }

    private fun insertLegacyMemes(raw: SQLiteDatabase, totalMemes: Int, vecBytes: ByteArray) {
        for (i in 1..totalMemes) {
            val ocr = when {
                i == 1337 -> "rare_migration_sentinel_phrase"
                i % 3 == 0 -> ""
                else -> "caption $i"
            }
            val cv = ContentValues().apply {
                put("id", i.toLong())
                put("uri", "file:///synthetic/library/meme_$i.jpg")
                put("name", "meme_$i.jpg")
                put("kind", if (i % 10 == 0) "video" else "image")
                put("ocr_text", ocr)
                put("indexed_at", 1_700_000_000_000L + i)
                put("modified_at", 1_700_000_000_000L + i)
                put("pending", 0)
                put("copy_count", if (i % 50 == 0) 2 else 0)
            }
            raw.insertOrThrow("memes", null, cv)
            val vcv = ContentValues().apply {
                put("id", i.toLong())
                put("image", vecBytes)
                put("model", model)
            }
            raw.insertOrThrow("vectors", null, vcv)
            val fcv = ContentValues().apply {
                put("docid", i.toLong())
                put("name", "meme_$i.jpg")
                put("ocr", ocr)
                put("caption", "")
                put("transcript", "")
                put("tags", "")
                put("extra_terms", "")
            }
            raw.insertOrThrow("meme_search_fts", null, fcv)
        }
    }

    private fun assertDatabaseIntegrityAndCounts(dbFile: File, totalMemes: Int) {
        SQLiteDatabase.openDatabase(dbFile.path, null, SQLiteDatabase.OPEN_READONLY).use { checkDb ->
            checkDb.rawQuery("PRAGMA integrity_check", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals("ok", c.getString(0))
            }
            checkDb.rawQuery("SELECT COUNT(*) FROM memes WHERE ocr_regions_json IS NULL", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(totalMemes - 1, c.getInt(0))
            }
            checkDb.rawQuery("SELECT COUNT(*) FROM vectors", null).use { c ->
                assertTrue(c.moveToFirst())
                assertEquals(totalMemes, c.getInt(0))
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Debug-only privacy-safe timing log tests
    // -----------------------------------------------------------------------

    @Test
    fun debugTimingLogEmitsOnlyWhenEnabledAndContainsDurationsOnly() {
        val captured = ArrayList<Pair<String, String>>()
        val sink: (String, String) -> Unit = { tag, msg -> captured += tag to msg }

        val searchLine = DebugTimingLog.formatSearch(
            pass = SearchPassKind.HYBRID,
            totalMs = 218L,
            debounceMs = 150L,
            embedMs = 52L,
            queryMs = 16L,
            cachedVec = false,
            hits = 42,
        )
        val captionLine = DebugTimingLog.formatCaptionOpen(
            totalMs = 9L,
            cacheLookupMs = 2L,
            ocrMs = 0L,
            groupMs = 7L,
            cache = CaptionCacheOutcome.HIT_REGIONS,
            slots = 2,
        )
        val shareLine = DebugTimingLog.formatShareExport(
            totalMs = 310L,
            renderMs = 265L,
            launchMs = 45L,
            kind = ShareMediaKind.IMAGE,
            ok = true,
        )

        // Release mode (enabled = false) must emit nothing
        DebugTimingLog.emit(searchLine, enabled = false, sink = sink)
        DebugTimingLog.emit(captionLine, enabled = false, sink = sink)
        DebugTimingLog.emit(shareLine, enabled = false, sink = sink)
        assertTrue("Release builds must emit zero timing logs", captured.isEmpty())

        // Debug mode (enabled = true) emits strict key=value numeric/enum telemetry only
        DebugTimingLog.emit(searchLine, enabled = true, sink = sink)
        DebugTimingLog.emit(captionLine, enabled = true, sink = sink)
        DebugTimingLog.emit(shareLine, enabled = true, sink = sink)
        assertEquals(3, captured.size)
        val safePattern = Regex("^[a-z0-9_= ]+$")
        for ((tag, line) in captured) {
            assertEquals(DebugTimingLog.TAG, tag)
            assertTrue("Unexpected characters in timing line: $line", safePattern.matches(line))
        }
        assertEquals(
            "event=search_hybrid total_ms=218 debounce_ms=150 embed_ms=52 query_ms=16 cached_vec=0 hits=42",
            captured[0].second,
        )
        assertEquals(
            "event=caption_open total_ms=9 cache_lookup_ms=2 ocr_ms=0 group_ms=7 cache=hit_regions slots=2",
            captured[1].second,
        )
        assertEquals(
            "event=share_export total_ms=310 render_ms=265 launch_ms=45 kind=image ok=1",
            captured[2].second,
        )
    }

    private class FakeInferenceEngine : InferenceEngine {
        val cancelled = AtomicBoolean(false)
        var onRecognize: (suspend (String) -> List<TextRegion>)? = null
        private val _progress = MutableStateFlow(ModelProgress())
        override val progress: StateFlow<ModelProgress> = _progress.asStateFlow()
        override val primaryModel: String = ModelRegistry.PRIMARY_MODEL_FINGERPRINT

        override suspend fun embedImage(uri: String): FloatArray {
            if (cancelled.get()) throw CancellationException("Cancelled")
            return FloatArray(512).apply { this[0] = 1f }
        }

        override suspend fun embedText(text: String): FloatArray {
            if (cancelled.get()) throw CancellationException("Cancelled")
            return FloatArray(512).apply { this[1] = 1f }
        }

        override suspend fun embedVisual(uri: String): FloatArray = FloatArray(768).apply { this[0] = 1f }

        override suspend fun recognize(uri: String): List<TextRegion> {
            if (cancelled.get()) throw CancellationException("Cancelled")
            return onRecognize?.invoke(uri) ?: emptyList()
        }

        override suspend fun describe(uri: String, grounding: String): String = "test"
        override suspend fun transcribe(uri: String): String = ""
        override suspend fun segment(uri: String, requestId: String): SubjectCutoutResult {
            throw UnsupportedOperationException("Not needed in cache tests")
        }
        override fun cancel() { cancelled.set(true) }
        override suspend fun unload() = Unit
        override fun close() { cancel() }
    }
}
