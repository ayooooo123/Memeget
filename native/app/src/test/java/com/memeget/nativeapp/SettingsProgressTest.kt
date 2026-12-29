package com.memeget.nativeapp

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class SettingsProgressTest {
    private val library = EnrichmentCounts(total = 100, indexed = 25, waiting = 70, indexFailed = 5)

    @Test
    fun imageAndTextPassesShowIndexedShareNotTheMovingBatchBoundary() {
        val images = WorkProgress("embedding", done = 3, total = 4, running = true)
        val text = images.copy(stage = "reading text", total = 6)
        assertEquals(0.25f, requireNotNull(images.settingsFraction(library)), 0f)
        assertEquals(0.25f, requireNotNull(text.settingsFraction(library)), 0f)
        assertNull(images.settingsFraction(null))
        assertNull(text.settingsFraction(EnrichmentCounts()))
    }

    @Test
    fun transcriptsUseTheirOwnTotalAndStoppingRemovesTheActiveProgressValue() {
        val speech = WorkProgress("local transcription", done = 3, total = 8, running = true)
        assertEquals(0.375f, requireNotNull(speech.settingsFraction(library)), 0f)
        assertNull(speech.copy(stage = "cancelled", running = false).settingsFraction(library))
        assertNull(WorkProgress("preparing media", running = true).settingsFraction(library))
    }
}
