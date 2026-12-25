package com.memeget.nativeapp.editor

import android.app.Application
import android.graphics.Bitmap
import android.graphics.Color
import com.memeget.nativeapp.Meme
import com.memeget.nativeapp.TextRegion
import com.memeget.nativeapp.CAPTION_EDIT_INITIAL_TOOL
import com.memeget.nativeapp.LibraryFiles
import com.memeget.nativeapp.SqliteLibraryStore
import com.memeget.nativeapp.resolveCaptionEditLaunchTool
import com.memeget.nativeapp.shouldShowQuickCaptionAction
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class CaptionReplyFlowUiWiringTest {

    private lateinit var app: Application
    private lateinit var tempDir: File
    private lateinit var store: SqliteLibraryStore
    private lateinit var files: LibraryFiles

    @Before
    fun setUp() {
        app = RuntimeEnvironment.getApplication()
        tempDir = File(app.cacheDir, "caption_reply_wiring_${System.nanoTime()}").apply { mkdirs() }
        store = SqliteLibraryStore(app)
        files = LibraryFiles(app, store)
    }

    @After
    fun tearDown() {
        tempDir.deleteRecursively()
    }

    private fun testMeme(kind: String): Meme = Meme(
        id = 1L,
        uri = "file://${tempDir.absolutePath}/sample.$kind",
        name = "sample.$kind",
        kind = kind,
        modifiedAt = 1_000L,
    )

    private fun fakeBuiltMask(rect: NormalizedRect): LogoMask.Built = LogoMask.Built(
        workingRect = rect,
        sourceRect = rect,
        pixels = ByteArray(16) { 1 },
        trackPixels = ByteArray(16) { 1 },
        width = 4,
        height = 4,
        uri = "file://${tempDir.absolutePath}/mask.png",
    )

    private fun writeBitmapPng(name: String, bitmap: Bitmap): String {
        val out = File(tempDir, name)
        FileOutputStream(out).use { stream ->
            assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream))
        }
        return "file://${out.absolutePath}"
    }

    // -----------------------------------------------------------------------
    // Must-fix #1: ViewerModal image-only Caption button gate
    // -----------------------------------------------------------------------
    @Test
    fun quickCaptionActionShownOnlyForImages() {
        assertTrue(shouldShowQuickCaptionAction("image"))
        assertFalse(shouldShowQuickCaptionAction("video"))
        assertFalse(shouldShowQuickCaptionAction("gif"))
        assertFalse(shouldShowQuickCaptionAction(""))
    }

    // -----------------------------------------------------------------------
    // Must-fix #2: RemixStudio replace-text clamp for videos
    // -----------------------------------------------------------------------
    @Test
    fun initialRemixToolClampsReplaceTextForVideoAndPreservesForImage() {
        assertEquals("timeline", resolveInitialRemixTool(MediaEditKind.VIDEO, "replace-text"))
        assertEquals("timeline", resolveInitialRemixTool(MediaEditKind.VIDEO, null))
        assertEquals("crop", resolveInitialRemixTool(MediaEditKind.VIDEO, "crop"))

        assertEquals("replace-text", resolveInitialRemixTool(MediaEditKind.IMAGE, "replace-text"))
        assertEquals("text", resolveInitialRemixTool(MediaEditKind.IMAGE, null))
    }

    // -----------------------------------------------------------------------
    // Must-fix #3: CancellationException rethrown across clean cover & replace
    // -----------------------------------------------------------------------
    @Test
    fun buildCleanCaptionCoverLayerRethrowsCancellationAtMaskAndInpainterStages() = runBlocking {
        val rect = NormalizedRect(0.1f, 0.1f, 0.8f, 0.15f)
        try {
            buildCleanCaptionCoverLayerWith(
                sourceKind = MediaEditKind.IMAGE,
                workingRect = rect,
                fallbackColor = "#FFFFFF",
                buildMask = { throw CancellationException("mask cancelled") },
                openInpainter = { AutoCloseable {} },
                fillPatch = { _, _ -> "file:///unused" },
            )
            fail("Expected CancellationException from buildMask to propagate")
        } catch (expected: CancellationException) {
            assertEquals("mask cancelled", expected.message)
        }

        try {
            buildCleanCaptionCoverLayerWith(
                sourceKind = MediaEditKind.IMAGE,
                workingRect = rect,
                fallbackColor = "#FFFFFF",
                buildMask = { fakeBuiltMask(rect) },
                openInpainter = { throw CancellationException("inpainter cancelled") },
                fillPatch = { _, _ -> "file:///unused" },
            )
            fail("Expected CancellationException from openInpainter to propagate")
        } catch (expected: CancellationException) {
            assertEquals("inpainter cancelled", expected.message)
        }
    }

    @Test
    fun runCaptionReplaceActionRethrowsCancellationWithoutCallingOnFailure() = runBlocking {
        val failureCalls = AtomicInteger(0)
        try {
            runCaptionReplaceAction(
                block = { throw CancellationException("replace cancelled") },
                onFailure = { failureCalls.incrementAndGet() },
            )
            fail("Expected CancellationException from runCaptionReplaceAction to propagate")
        } catch (expected: CancellationException) {
            assertEquals("replace cancelled", expected.message)
        }
        assertEquals(0, failureCalls.get())
    }

    // -----------------------------------------------------------------------
    // Must-fix #4: Solid-cover fallback on video, missing mask, missing MI-GAN
    // -----------------------------------------------------------------------
    @Test
    fun buildCleanCaptionCoverLayerFallsBackToSolidCoverForVideoMaskOrInpainterFailure() = runBlocking {
        val rect = NormalizedRect(0.1f, 0.05f, 0.8f, 0.14f)
        val maskCalls = AtomicInteger(0)
        val inpaintCalls = AtomicInteger(0)

        val videoCover = buildCleanCaptionCoverLayerWith(
            sourceKind = MediaEditKind.VIDEO,
            workingRect = rect,
            fallbackColor = "#112233",
            buildMask = {
                maskCalls.incrementAndGet()
                fakeBuiltMask(rect)
            },
            openInpainter = {
                inpaintCalls.incrementAndGet()
                AutoCloseable {}
            },
            fillPatch = { _, _ -> "file:///patch.png" },
            coverId = "cover_video",
        )
        assertEquals("solid", videoCover.mode)
        assertEquals("#112233", videoCover.color)
        assertEquals(0, maskCalls.get())
        assertEquals(0, inpaintCalls.get())

        val nullMaskCover = buildCleanCaptionCoverLayerWith(
            sourceKind = MediaEditKind.IMAGE,
            workingRect = rect,
            fallbackColor = "#ABCDEF",
            buildMask = { null },
            openInpainter = { AutoCloseable {} },
            fillPatch = { _, _ -> "file:///patch.png" },
            coverId = "cover_null_mask",
        )
        assertEquals("solid", nullMaskCover.mode)
        assertEquals("#ABCDEF", nullMaskCover.color)

        val throwingMaskCover = buildCleanCaptionCoverLayerWith(
            sourceKind = MediaEditKind.IMAGE,
            workingRect = rect,
            fallbackColor = "#ABCDEF",
            buildMask = { throw IllegalStateException("mask failed") },
            openInpainter = { AutoCloseable {} },
            fillPatch = { _, _ -> "file:///patch.png" },
            coverId = "cover_throw_mask",
        )
        assertEquals("solid", throwingMaskCover.mode)
        assertEquals("#ABCDEF", throwingMaskCover.color)

        val unavailableInpainterCover = buildCleanCaptionCoverLayerWith(
            sourceKind = MediaEditKind.IMAGE,
            workingRect = rect,
            fallbackColor = "#445566",
            buildMask = { fakeBuiltMask(rect) },
            openInpainter = { throw IOException("MI-GAN download offline") },
            fillPatch = { _, _ -> "file:///patch.png" },
            coverId = "cover_no_migan",
        )
        assertEquals("solid", unavailableInpainterCover.mode)
        assertEquals("#445566", unavailableInpainterCover.color)

        // Happy path returns remove cover and closes inpainter.
        val closed = AtomicBoolean(false)
        val removeCover = buildCleanCaptionCoverLayerWith(
            sourceKind = MediaEditKind.IMAGE,
            workingRect = rect,
            fallbackColor = "#FFFFFF",
            buildMask = { fakeBuiltMask(rect) },
            openInpainter = { AutoCloseable { closed.set(true) } },
            fillPatch = { _, _ -> "file://${tempDir.absolutePath}/patch.png" },
            coverId = "cover_clean",
        )
        assertEquals("remove", removeCover.mode)
        assertEquals("file://${tempDir.absolutePath}/mask.png", removeCover.maskUri)
        assertEquals("file://${tempDir.absolutePath}/patch.png", removeCover.patchUri)
        assertTrue("Inpainter must always be closed", closed.get())
    }

    // -----------------------------------------------------------------------
    // Must-fix #5: Fixed failure toast with no raw path leak
    // -----------------------------------------------------------------------
    @Test
    fun runCaptionReplaceActionEmitsFixedErrorMessageWithoutLeakingPaths() = runBlocking {
        var shownMessage: String? = null
        runCaptionReplaceAction(
            block = {
                throw IOException("ENOENT: /data/user/0/com.memeget.nativeapp/cache/private_inpaint.png")
            },
            onFailure = { shownMessage = it },
        )
        assertEquals(CAPTION_REPLACE_ERROR_MESSAGE, shownMessage)
        assertFalse(shownMessage.orEmpty().contains("/data/"))
        assertFalse(shownMessage.orEmpty().contains("ENOENT"))
    }

    // -----------------------------------------------------------------------
    // Must-fix #6: One-tap Caption -> replace-text -> auto-detect -> sampling -> share wiring
    // -----------------------------------------------------------------------
    @Test
    fun captionLaunchToAutoDetectSamplingAndShareExportWiring() = runBlocking {
        val imageMeme = testMeme("image")
        val videoMeme = testMeme("video")

        val launchTool = resolveCaptionEditLaunchTool(imageMeme)
        assertEquals(CAPTION_EDIT_INITIAL_TOOL, launchTool)
        assertNull(resolveCaptionEditLaunchTool(videoMeme))

        val resolvedTool = resolveInitialRemixTool(MediaEditKind.IMAGE, launchTool)
        assertEquals("replace-text", resolvedTool)
        val autoDetect = shouldAutoDetectCaptionOnEntry(launchTool)
        assertTrue(autoDetect)
        assertFalse(shouldAutoDetectCaptionOnEntry(null))
        assertTrue(CaptionDetectEntry.shouldAutoDetect(autoDetect, hasDetected = false))
        assertFalse(CaptionDetectEntry.shouldAutoDetect(autoDetect, hasDetected = true))
        assertFalse(CaptionDetectEntry.shouldAutoDetect(autoDetectOnEntry = false, hasDetected = false))

        // Auto-detect pass groups real captions and drops corner watermarks, and rethrows cancellation.
        var detected: List<CaptionSlotGrouper.CaptionSlot> = emptyList()
        var detectError: String? = null
        CaptionDetectEntry.runDetectPass(
            sourceUri = imageMeme.uri,
            recognize = {
                listOf(
                    TextRegion("TOP CAPTION", 0.95f, 0.10f, 0.04f, 0.80f, 0.08f),
                    TextRegion("imgflip.com", 0.90f, 0.01f, 0.95f, 0.16f, 0.03f),
                )
            },
            onSlots = { detected = it },
            onError = { detectError = it },
        )
        assertNull(detectError)
        assertEquals(listOf("TOP CAPTION"), detected.map { it.text })

        try {
            CaptionDetectEntry.runDetectPass(
                sourceUri = imageMeme.uri,
                recognize = { throw CancellationException("detect cancelled") },
                onSlots = {},
                onError = { detectError = it },
            )
            fail("Expected CancellationException in runDetectPass to propagate")
        } catch (expected: CancellationException) {
            assertEquals("detect cancelled", expected.message)
        }

    }

    @Test
    fun pixelSamplingAndShareExportDestinationWiring() = runBlocking {
        // Pixel sampling distinguishes uniform solid caption bar from colorful photo.
        val solidBarBitmap = Bitmap.createBitmap(80, 80, Bitmap.Config.ARGB_8888).apply {
            eraseColor(Color.WHITE)
        }
        val solidUri = writeBitmapPng("solid_bar.png", solidBarBitmap)
        solidBarBitmap.recycle()
        val solidStyle = sampleCaptionSlotStyle(
            context = app,
            sourceUri = solidUri,
            slot = CaptionSlotGrouper.CaptionSlot(
                label = "Top caption",
                text = "WHITE BAR",
                rect = NormalizedRect(0.05f, 0.05f, 0.90f, 0.25f),
                lineCount = 1,
            ),
        )
        assertFalse("Uniform solid bar should prefer solid cover over MI-GAN", solidStyle.preferCleanRemove)

        val photoBitmap = Bitmap.createBitmap(80, 80, Bitmap.Config.ARGB_8888).apply {
            for (y in 0 until 80) {
                for (x in 0 until 80) {
                    setPixel(x, y, Color.rgb((x * 3) % 255, (y * 3) % 255, ((x + y) * 5) % 255))
                }
            }
        }
        val photoUri = writeBitmapPng("colorful_photo.png", photoBitmap)
        photoBitmap.recycle()
        val photoStyle = sampleCaptionSlotStyle(
            context = app,
            sourceUri = photoUri,
            slot = CaptionSlotGrouper.CaptionSlot(
                label = "Top caption",
                text = "PHOTO CAPTION",
                rect = NormalizedRect(0.05f, 0.05f, 0.90f, 0.30f),
                lineCount = 1,
            ),
        )
        assertTrue("Colorful photo background should prefer MI-GAN clean remove", photoStyle.preferCleanRemove)

        // SHARE export destination dispatches to shareFile with image/png or video/mp4 and fires onShared.
        val rendered = File(tempDir, "rendered_reply.png").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
        val sharedCalls = mutableListOf<Triple<File, String, String>>()
        val sharedFlag = AtomicBoolean(false)
        dispatchStudioExport(
            destination = StudioExportDestination.SHARE,
            output = rendered,
            displayName = "Remix_reply.png",
            isVideo = false,
            files = files,
            context = app,
            onShared = { sharedFlag.set(true) },
            shareFile = { file, name, mime -> sharedCalls += Triple(file, name, mime) },
        )
        assertTrue(sharedFlag.get())
        assertEquals(listOf(Triple(rendered, "Remix_reply.png", "image/png")), sharedCalls)

        dispatchStudioExport(
            destination = StudioExportDestination.SHARE,
            output = rendered,
            displayName = "Remix_reply.mp4",
            isVideo = true,
            files = files,
            context = app,
            shareFile = { file, name, mime -> sharedCalls += Triple(file, name, mime) },
        )
        assertEquals("video/mp4", sharedCalls.last().third)
    }

    @Test
    fun blankTemplateQuickAddAndDetectErrorPathsAreWired() = runBlocking {
        // Quick-add row appears only after detection completes with zero detected slots in auto mode.
        assertTrue(
            CaptionDetectEntry.shouldShowBlankTemplateQuickAdd(
                manualMode = false,
                detectedSlots = emptyList(),
                hasDetected = true,
                hasCallback = true,
            )
        )
        assertFalse(
            CaptionDetectEntry.shouldShowBlankTemplateQuickAdd(
                manualMode = true,
                detectedSlots = emptyList(),
                hasDetected = true,
                hasCallback = true,
            )
        )
        assertFalse(
            CaptionDetectEntry.shouldShowBlankTemplateQuickAdd(
                manualMode = false,
                detectedSlots = emptyList(),
                hasDetected = false,
                hasCallback = true,
            )
        )
        val nonEmptySlot = listOf(
            CaptionSlotGrouper.CaptionSlot("Top", "HELLO", NormalizedRect(0.1f, 0.1f, 0.8f, 0.1f), 1)
        )
        assertFalse(
            CaptionDetectEntry.shouldShowBlankTemplateQuickAdd(
                manualMode = false,
                detectedSlots = nonEmptySlot,
                hasDetected = true,
                hasCallback = true,
            )
        )
        assertFalse(
            CaptionDetectEntry.shouldShowBlankTemplateQuickAdd(
                manualMode = false,
                detectedSlots = emptyList(),
                hasDetected = true,
                hasCallback = false,
            )
        )

        val topRect = CaptionSlotGrouper.defaultBlankCaptionRect(top = true)
        val topLayer = buildBlankCaptionLayer(rect = topRect, defaultText = "TOP CAPTION", id = "blank_top")
        assertEquals("blank_top", topLayer.id)
        assertEquals("TOP CAPTION", topLayer.text)
        assertEquals("impact", topLayer.style.preset)
        assertEquals(0.095f, topLayer.fontSize, 1e-5f)
        assertEquals(0.50f, topLayer.keyframes.first().center.x, 1e-4f)
        assertEquals(0.11f, topLayer.keyframes.first().center.y, 1e-4f)

        val bottomRect = CaptionSlotGrouper.defaultBlankCaptionRect(top = false)
        val bottomLayer = buildBlankCaptionLayer(rect = bottomRect, defaultText = "BOTTOM CAPTION", id = "blank_bottom")
        assertEquals("BOTTOM CAPTION", bottomLayer.text)
        assertEquals(0.875f, bottomLayer.keyframes.first().center.y, 1e-4f)

    }

    @Test
    fun detectPassReportsNonCancellationErrorsWithoutEmittingSlots() = runBlocking {
        // Non-cancellation OCR failure reports error via onError and does not emit slots.
        var emittedSlots = false
        val errors = mutableListOf<String>()
        CaptionDetectEntry.runDetectPass(
            sourceUri = "file:///tmp/bad.png",
            recognize = { throw IllegalStateException("OCR model missing") },
            onSlots = { emittedSlots = true },
            onError = { errors += it },
        )
        assertFalse(emittedSlots)
        assertEquals(listOf("OCR model missing"), errors)

        CaptionDetectEntry.runDetectPass(
            sourceUri = "file:///tmp/bad2.png",
            recognize = { throw IllegalStateException() },
            onSlots = { emittedSlots = true },
            onError = { errors += it },
        )
        assertEquals("Failed to recognize text", errors.last())
    }
}
