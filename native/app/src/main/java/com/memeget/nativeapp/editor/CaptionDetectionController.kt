package com.memeget.nativeapp.editor

import com.memeget.nativeapp.TextRegion

internal enum class CaptionCacheOutcome(val wireName: String) {
    HIT_REGIONS("hit_regions"),
    HIT_EMPTY("hit_empty"),
    MISS("miss"),
    ERROR("error"),
}

internal sealed interface CaptionEntryDecision {
    /** Row has no proven OCR completion (`null`): must run OCR asynchronously while keeping UI usable. */
    data object RunOcr : CaptionEntryDecision

    /** Row explicitly proves OCR finished and found zero text regions (`emptyList()`): skip OCR. */
    data object SkipOcrEmpty : CaptionEntryDecision

    /** Row has persisted [TextRegion] boxes: group directly and skip OCR. */
    data class UseCachedSlots(val slots: List<CaptionSlotGrouper.CaptionSlot>) : CaptionEntryDecision
}

internal data class CaptionDetectionState(
    val isDetecting: Boolean = false,
    val hasDetected: Boolean = false,
    val detectedSlots: List<CaptionSlotGrouper.CaptionSlot> = emptyList(),
    val selectedSlot: CaptionSlotGrouper.CaptionSlot? = null,
    val replaceText: String = "",
    val manualMode: Boolean = false,
    val userInteracted: Boolean = false,
    val errorMessage: String? = null,
)

internal data class DetectionApplyOutcome(
    val state: CaptionDetectionState,
    val autoSelectedSlot: CaptionSlotGrouper.CaptionSlot?,
)

/**
 * Pure state machine for one-tap Caption detection:
 * 1. Skips OCR ONLY when persisted [cachedRegions] is non-null (proven completion).
 *    Never skips based on blank `ocrText` alone, which can mean unindexed or failed OCR.
 * 2. Keeps quick-add caption actions usable immediately while OCR runs asynchronously.
 * 3. Guarantees late OCR results never overwrite text, selections, manual box mode,
 *    or canvas layers that the person already typed or moved.
 */
internal object CaptionDetectionController {

    fun resolveCachedEntry(cachedRegions: List<TextRegion>?): CaptionEntryDecision {
        if (cachedRegions == null) return CaptionEntryDecision.RunOcr
        if (cachedRegions.isEmpty()) return CaptionEntryDecision.SkipOcrEmpty
        val slots = CaptionSlotGrouper.group(cachedRegions)
        return if (slots.isEmpty()) {
            CaptionEntryDecision.SkipOcrEmpty
        } else {
            CaptionEntryDecision.UseCachedSlots(slots)
        }
    }

    /** Quick-add top/bottom buttons stay available immediately even while background detection runs. */
    fun shouldShowQuickAdd(state: CaptionDetectionState): Boolean =
        !state.manualMode && state.detectedSlots.isEmpty()

    fun startDetection(state: CaptionDetectionState): CaptionDetectionState =
        state.copy(isDetecting = true, errorMessage = null)

    fun onUserTyped(state: CaptionDetectionState, text: String): CaptionDetectionState =
        state.copy(replaceText = text, userInteracted = true)

    fun onUserToggledManual(state: CaptionDetectionState, enabled: Boolean): CaptionDetectionState =
        state.copy(manualMode = enabled, userInteracted = true)

    fun onUserMovedManualBox(state: CaptionDetectionState): CaptionDetectionState =
        state.copy(userInteracted = true)

    fun onUserSelectedSlot(
        state: CaptionDetectionState,
        slot: CaptionSlotGrouper.CaptionSlot,
    ): CaptionDetectionState = state.copy(
        selectedSlot = slot,
        replaceText = slot.text,
        userInteracted = true,
    )

    fun onUserCanvasAction(state: CaptionDetectionState): CaptionDetectionState =
        state.copy(userInteracted = true)

    fun applyDetectionResult(
        state: CaptionDetectionState,
        regions: List<TextRegion>,
        isAutoDetect: Boolean,
        externalUserEdited: Boolean = false,
    ): DetectionApplyOutcome {
        val slots = CaptionSlotGrouper.group(regions)
        val blockedByUser = externalUserEdited ||
            state.manualMode ||
            state.replaceText.isNotEmpty() ||
            (isAutoDetect && state.userInteracted)

        val autoSelect = if (!blockedByUser) slots.firstOrNull() else null
        val next = state.copy(
            isDetecting = false,
            hasDetected = true,
            detectedSlots = slots,
            selectedSlot = autoSelect ?: state.selectedSlot,
            replaceText = autoSelect?.text ?: state.replaceText,
            errorMessage = null,
        )
        return DetectionApplyOutcome(state = next, autoSelectedSlot = autoSelect)
    }

    fun applyDetectionFailure(
        state: CaptionDetectionState,
        message: String,
    ): CaptionDetectionState = state.copy(
        isDetecting = false,
        errorMessage = message,
    )
}
