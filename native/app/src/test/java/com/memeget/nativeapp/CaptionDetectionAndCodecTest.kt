package com.memeget.nativeapp

import com.memeget.nativeapp.data.OcrRegionCodec
import com.memeget.nativeapp.editor.CaptionDetectionController
import com.memeget.nativeapp.editor.CaptionDetectionState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Pure unit tests for [OcrRegionCodec] fail-closed validation and
 * [CaptionDetectionController] non-blocking open / late-box overwrite protection.
 */
class CaptionDetectionAndCodecTest {

    @Test
    fun corruptOrBlankRegionJsonFailsClosedToNull() {
        assertNull(OcrRegionCodec.deserialize(null))
        assertNull(OcrRegionCodec.deserialize(""))
        assertNull(OcrRegionCodec.deserialize("   "))
        assertNull(OcrRegionCodec.deserialize("not-json"))
        assertNull(OcrRegionCodec.deserialize("{\"bad\":true}"))
        assertNull(OcrRegionCodec.deserialize("[{\"t\":\"missing_coords\"}]"))
        assertNull(OcrRegionCodec.deserialize("[{\"t\":null,\"x\":0.1,\"y\":0.1,\"w\":0.2,\"h\":0.2}]"))
        assertNull(OcrRegionCodec.deserialize("[{\"t\":\"oob_x\",\"x\":-0.1,\"y\":0.1,\"w\":0.2,\"h\":0.2}]"))
        assertNull(OcrRegionCodec.deserialize("[{\"t\":\"oob_w\",\"x\":0.1,\"y\":0.1,\"w\":1.5,\"h\":0.2}]"))
        assertEquals(emptyList<TextRegion>(), OcrRegionCodec.deserialize("[]"))
    }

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
    fun userInteractedBlocksLateAutoSelectEvenAfterClearingTextOrLeavingManualMode() {
        val detecting = CaptionDetectionController.startDetection(CaptionDetectionState())
        val lateRegions = listOf(TextRegion("LATE AUTO BOX", 0.96f, 0.1f, 0.05f, 0.8f, 0.1f))

        // Quick-add / canvas action with empty replaceText and manualMode=false
        val afterQuickAdd = CaptionDetectionController.onUserCanvasAction(detecting)
        val quickAddOutcome = CaptionDetectionController.applyDetectionResult(
            state = afterQuickAdd,
            regions = lateRegions,
            isAutoDetect = true,
            externalUserEdited = false,
        )
        assertNull("Quick-add interaction must block late auto-select", quickAddOutcome.autoSelectedSlot)
        assertNull(quickAddOutcome.state.selectedSlot)

        // Typed then cleared text
        val afterClear = CaptionDetectionController.onUserTyped(
            CaptionDetectionController.onUserTyped(detecting, "TEMP"),
            "",
        )
        val clearOutcome = CaptionDetectionController.applyDetectionResult(
            state = afterClear,
            regions = lateRegions,
            isAutoDetect = true,
            externalUserEdited = false,
        )
        assertNull("Typed-then-cleared text must still block late auto-select", clearOutcome.autoSelectedSlot)

        // Toggled manual on then back off
        val afterManualRoundTrip = CaptionDetectionController.onUserToggledManual(
            CaptionDetectionController.onUserToggledManual(detecting, true),
            false,
        )
        val manualRoundTripOutcome = CaptionDetectionController.applyDetectionResult(
            state = afterManualRoundTrip,
            regions = lateRegions,
            isAutoDetect = true,
            externalUserEdited = false,
        )
        assertNull("Manual toggle round-trip must still block late auto-select", manualRoundTripOutcome.autoSelectedSlot)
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
}
