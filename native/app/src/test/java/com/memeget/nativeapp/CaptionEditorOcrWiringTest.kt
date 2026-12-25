package com.memeget.nativeapp

import android.app.Application
import android.content.Context
import android.content.ContextWrapper
import android.graphics.Bitmap
import androidx.work.testing.WorkManagerTestInitHelper
import com.memeget.nativeapp.editor.CaptionDetectionController
import com.memeget.nativeapp.editor.CaptionDetectionState
import com.memeget.nativeapp.editor.MediaEditKind
import com.memeget.nativeapp.editor.resolveAutoDetectEntry
import com.memeget.nativeapp.editor.runCaptionOcrAndUpdate
import com.memeget.nativeapp.editor.shouldUseCachedOcrRegions
import com.memeget.nativeapp.inference.ModelRegistry
import com.memeget.nativeapp.storage.CameraRollAsset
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
class CaptionEditorOcrWiringTest {
    @get:Rule val temporary = TemporaryFolder()

    private lateinit var context: Context
    private lateinit var store: SqliteLibraryStore
    private lateinit var files: LibraryFiles
    private lateinit var engine: WiringFakeEngine
    private lateinit var knowledge: LocalKnowledge
    private lateinit var cloud: CloudAssistant

    @Before
    fun setUp() {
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
        files = LibraryFiles(context, store)
        engine = WiringFakeEngine()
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

    @Test
    fun singleFrameImageGatePersistsRegionsOnlyForSingleFrameImages() = runBlocking {
        val expected = listOf(TextRegion("FRAME TEXT", 0.94f, 0.1f, 0.1f, 0.8f, 0.1f))
        engine.onRecognize = { expected }
        val coordinator = IndexCoordinator(context, store, files, engine, knowledge, cloud)

        val (imgText, imgRegions) = coordinator.recognizeFramesForIndex("image", listOf("file:///a.jpg"))
        assertEquals("FRAME TEXT", imgText)
        assertEquals(expected, imgRegions)

        val (multiText, multiRegions) = coordinator.recognizeFramesForIndex("image", listOf("file:///a.jpg", "file:///b.jpg"))
        assertEquals("FRAME TEXT", multiText)
        assertNull("Multi-frame image must not persist single-frame boxes", multiRegions)

        val (videoText, videoRegions) = coordinator.recognizeFramesForIndex("video", listOf("file:///v.jpg"))
        assertEquals("FRAME TEXT", videoText)
        assertNull("Video frames must not persist image caption boxes", videoRegions)
    }

    @Test
    fun cameraRollPromotionPersistsOcrRegionsForImagesAndLeavesNullForVideos() = runBlocking {
        val img = writeTinyJpeg("gate_img.jpg")
        val vid = writeTinyJpeg("gate_vid.jpg")
        val regions = listOf(TextRegion("PROMOTED", 0.92f, 0.15f, 0.08f, 0.7f, 0.1f))
        val coordinator = IndexCoordinator(context, store, files, engine, knowledge, cloud)

        val imageAsset = CameraRollAsset(
            sourceKey = "img_1",
            uri = "file://${img.absolutePath}",
            name = "gate_img.jpg",
            kind = "image",
            modifiedAt = 1_000L,
            width = 64,
            height = 64,
            durationMs = 0L,
            isScreenshotHint = false,
        )
        val imageId = coordinator.promoteAcceptedGateAsset(
            asset = imageAsset,
            imageVec = unitAxis(1),
            sceneVecs = emptyList(),
            ocrText = "PROMOTED",
            regions = regions,
        )
        assertEquals(regions, store.ocrRegions(imageId))

        val videoAsset = CameraRollAsset(
            sourceKey = "vid_1",
            uri = "file://${vid.absolutePath}",
            name = "gate_vid.mp4",
            kind = "video",
            modifiedAt = 2_000L,
            width = 64,
            height = 64,
            durationMs = 3_000L,
            isScreenshotHint = false,
        )
        val videoId = coordinator.promoteAcceptedGateAsset(
            asset = videoAsset,
            imageVec = unitAxis(2),
            sceneVecs = emptyList(),
            ocrText = "PROMOTED",
            regions = regions,
        )
        assertNull("Video camera-roll promotion must leave ocr_regions_json NULL", store.ocrRegions(videoId))
    }

    @Test
    fun resolveAutoDetectEntryUsesCachedRegionsOrEmptyProofWithoutRunningOcr() = runBlocking {
        val regions = listOf(TextRegion("CACHED TOP", 0.95f, 0.1f, 0.05f, 0.8f, 0.1f))
        var state = CaptionDetectionState()
        val liveOcrCalls = AtomicInteger(0)
        var selectedText: String? = null

        resolveAutoDetectEntry(
            initialOcrRegions = regions,
            readState = { state },
            writeState = { state = it },
            onAutoSelect = { selectedText = it.text },
            onRunLiveOcr = { liveOcrCalls.incrementAndGet() },
        )
        assertEquals(0, liveOcrCalls.get())
        assertTrue(state.hasDetected)
        assertEquals(1, state.detectedSlots.size)
        assertEquals("CACHED TOP", selectedText)

        var emptyState = CaptionDetectionState()
        resolveAutoDetectEntry(
            initialOcrRegions = emptyList(),
            readState = { emptyState },
            writeState = { emptyState = it },
            onRunLiveOcr = { liveOcrCalls.incrementAndGet() },
        )
        assertEquals(0, liveOcrCalls.get())
        assertTrue(emptyState.hasDetected)
        assertTrue(emptyState.detectedSlots.isEmpty())
        assertTrue(CaptionDetectionController.shouldShowQuickAdd(emptyState))

        // Canvas already edited must suppress auto-select on cached hit too
        var editedState = CaptionDetectionState()
        var editedAutoSelected = false
        resolveAutoDetectEntry(
            initialOcrRegions = regions,
            readState = { editedState },
            writeState = { editedState = it },
            isCanvasEdited = { true },
            onAutoSelect = { editedAutoSelected = true },
            onRunLiveOcr = { liveOcrCalls.incrementAndGet() },
        )
        assertFalse("Edited canvas must not auto-select cached slot", editedAutoSelected)
        assertNull(editedState.selectedSlot)
    }

    @Test
    fun runCaptionOcrAndUpdateLazyBackfillsStoreAndRespectsCanvasEditAndErrors() = runBlocking {
        val img = writeTinyJpeg("lazy_backfill.jpg")
        val id = store.insertPending("file://${img.absolutePath}", "lazy_backfill.jpg", "image", 5_000L)
        assertNull(store.ocrRegions(id))

        val regions = listOf(TextRegion("BACKFILLED CAPTION", 0.93f, 0.12f, 0.06f, 0.76f, 0.1f))
        engine.onRecognize = { regions }

        var state = CaptionDetectionState()
        var autoSelected: String? = null
        val liveTriggered = AtomicBoolean(false)
        resolveAutoDetectEntry(
            initialOcrRegions = null,
            loadCachedOcrRegions = { store.ocrRegions(id) },
            readState = { state },
            writeState = { state = it },
            onRunLiveOcr = { liveTriggered.set(true) },
        )
        assertTrue("Cache miss must request live OCR", liveTriggered.get())

        runCaptionOcrAndUpdate(
            sourceUri = "file://${img.absolutePath}",
            engine = engine,
            isAutoDetect = true,
            onPersistOcrRegions = { files.setOcrRegions(id, it) },
            readState = { state },
            writeState = { state = it },
            onAutoSelect = { autoSelected = it.text },
        )
        assertEquals(regions, store.ocrRegions(id))
        assertEquals("BACKFILLED CAPTION", autoSelected)
        assertEquals("BACKFILLED CAPTION", state.replaceText)

        // When canvas is already edited — even with empty replaceText — late OCR must not auto-select or overwrite text.
        var editedState = CaptionDetectionState(replaceText = "")
        var editedAutoSelect = false
        runCaptionOcrAndUpdate(
            sourceUri = "file://${img.absolutePath}",
            engine = engine,
            isAutoDetect = true,
            onPersistOcrRegions = { files.setOcrRegions(id, it) },
            readState = { editedState },
            writeState = { editedState = it },
            isCanvasEdited = { true },
            onAutoSelect = { editedAutoSelect = true },
        )
        assertFalse("Empty replaceText with isCanvasEdited=true must still suppress auto-select", editedAutoSelect)
        assertNull(editedState.selectedSlot)
        assertEquals("", editedState.replaceText)

        // Failure must NOT persist empty proof; CancellationException must rethrow.
        val persistedOnFail = AtomicBoolean(false)
        engine.onRecognize = { throw IllegalStateException("OCR failed") }
        var failState = CaptionDetectionState()
        runCaptionOcrAndUpdate(
            sourceUri = "file://${img.absolutePath}",
            engine = engine,
            isAutoDetect = true,
            onPersistOcrRegions = { persistedOnFail.set(true) },
            readState = { failState },
            writeState = { failState = it },
        )
        assertFalse(persistedOnFail.get())
        assertNotNull(failState.errorMessage)

        engine.onRecognize = { throw CancellationException("cancelled") }
        var cancelState = CaptionDetectionState()
        var rethrewCancel = false
        try {
            runCaptionOcrAndUpdate(
                sourceUri = "file://${img.absolutePath}",
                engine = engine,
                isAutoDetect = true,
                onPersistOcrRegions = { persistedOnFail.set(true) },
                readState = { cancelState },
                writeState = { cancelState = it },
            )
        } catch (_: CancellationException) {
            rethrewCancel = true
        }
        assertTrue(rethrewCancel)
        assertFalse("Cancellation must clear isDetecting so panel cannot stick on Detecting", cancelState.isDetecting)
        assertFalse(persistedOnFail.get())

        assertTrue(shouldUseCachedOcrRegions(MediaEditKind.IMAGE))
        assertFalse(shouldUseCachedOcrRegions(MediaEditKind.VIDEO))
    }

    @Test
    fun nativeOcrCancelMappingAndCameraRollStage1CallSiteAreWired() = runBlocking {
        // 1) NativeInferenceEngine.mapNativeOcrFailure maps native cancel + inactive context to CancellationException
        //    and leaves non-cancel failures untouched.
        val nativeCancel = RuntimeException("OCR cancelled by user")
        val mappedCancel = NativeInferenceEngine.mapNativeOcrFailure(nativeCancel, isActive = true)
        assertTrue(mappedCancel is CancellationException)

        val inactiveErr = IllegalStateException("CRAFT runner aborted")
        val mappedInactive = NativeInferenceEngine.mapNativeOcrFailure(inactiveErr, isActive = false)
        assertTrue(mappedInactive is CancellationException)

        val realFailure = IllegalStateException("CRAFT model file missing")
        val mappedFailure = NativeInferenceEngine.mapNativeOcrFailure(realFailure, isActive = true)
        assertEquals(realFailure, mappedFailure)

        // 2) Stage-1 camera-roll gate acceptance persists exact recognized OCR boxes via evaluateAndApplyStage1GateItem.
        val gateImg = writeTinyJpeg("camera_roll_stage1_meme.jpg")
        val expectedRegions = listOf(TextRegion("POV: ME WHEN BRO LMAO", 0.96f, 0.08f, 0.04f, 0.84f, 0.09f))
        engine.onRecognize = { expectedRegions }
        val gateAsset = CameraRollAsset(
            sourceKey = "stage1:meme:1",
            uri = "file://${gateImg.absolutePath}",
            name = "camera_roll_stage1_meme.jpg",
            kind = "image",
            modifiedAt = 9_000L,
            width = 768,
            height = 768,
            durationMs = 0L,
            isScreenshotHint = false,
        )
        val candidate = IndexCoordinator.Stage1GateCandidate(
            asset = gateAsset,
            uprightFile = gateImg,
            imageVec = FloatArray(512).apply { this[0] = 1f },
            sceneVecs = emptyList(),
            panelCount = 2,
            hasGutter = true,
        )
        val coordinator = IndexCoordinator(context, store, files, engine, knowledge, cloud)
        val promotedId = requireNotNull(
            coordinator.evaluateAndApplyStage1GateItem(
                item = candidate,
                openVocab = null,
                curatedAnchors = emptyList(),
                curatedLabels = emptyList(),
                rejectedUserVectors = emptyList(),
            )
        ) { "Stage-1 meme with panel gutter + lexical cues must be ACCEPTED" }
        assertEquals(expectedRegions, store.ocrRegions(promotedId))
    }

    private class WiringFakeEngine : InferenceEngine {
        private val _progress = MutableStateFlow(ModelProgress())
        override val progress: StateFlow<ModelProgress> = _progress.asStateFlow()
        override val primaryModel: String = ModelRegistry.PRIMARY_MODEL_FINGERPRINT

        var onRecognize: (String) -> List<TextRegion> = { emptyList() }

        override suspend fun embedImage(uri: String): FloatArray = FloatArray(512).apply { this[0] = 1f }
        override suspend fun embedText(text: String): FloatArray = FloatArray(512).apply { this[1] = 1f }
        override suspend fun embedVisual(uri: String): FloatArray = FloatArray(768).apply { this[0] = 1f }
        override suspend fun recognize(uri: String): List<TextRegion> = onRecognize(uri)
        override suspend fun describe(uri: String, grounding: String): String = "test"
        override suspend fun transcribe(uri: String): String = ""
        override suspend fun segment(uri: String, requestId: String): SubjectCutoutResult =
            throw UnsupportedOperationException("Not needed in wiring tests")
        override fun cancel() = Unit
        override suspend fun unload() = Unit
        override fun close() = Unit
    }
}
