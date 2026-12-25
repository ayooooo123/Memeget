package com.memeget.nativeapp.editor

import com.memeget.nativeapp.TextRegion
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptionSlotGrouperTest {

    @Test
    fun groupsStackedLinesIntoTopAndBottomSlotsAndDropsCornerWatermark() {
        val regions = listOf(
            TextRegion("Serena Williams?", 0.95f, 0.25f, 0.04f, 0.50f, 0.09f),
            TextRegion("The forward deployed", 0.92f, 0.14f, 0.78f, 0.70f, 0.08f),
            TextRegion("engineer?", 0.93f, 0.30f, 0.87f, 0.40f, 0.08f),
            TextRegion("TEAM PODCASTS", 0.88f, 0.76f, 0.89f, 0.20f, 0.03f),
            TextRegion("M", 0.80f, 0.68f, 0.50f, 0.02f, 0.03f),
        )

        val slots = CaptionSlotGrouper.group(regions)
        assertEquals(2, slots.size)
        assertEquals("Top caption", slots[0].label)
        assertEquals("Serena Williams?", slots[0].text)
        assertEquals(1, slots[0].lineCount)

        assertEquals("Bottom caption", slots[1].label)
        assertEquals("The forward deployed\nengineer?", slots[1].text)
        assertEquals(2, slots[1].lineCount)
        assertTrue(slots[1].rect.x <= 0.141f)
        assertTrue(slots[1].rect.y + slots[1].rect.height >= 0.949f)
    }

    @Test
    fun normalizesArgbHexToRgbHexWithoutReadingAlphaAsRed() {
        val normalized = CaptionSlotGrouper.normalizeSampledHexColors(
            listOf("#FF102030", "#80AABBCC", "#FFFFFF", "bad")
        )
        assertEquals(listOf("#102030", "#AABBCC", "#FFFFFF"), normalized)
    }

    @Test
    fun distinguishesUniformSolidCaptionBarFromVariedPhotoPixels() {
        val whiteBar = List(12) { "#FFFAFAFA" }
        assertTrue(CaptionSlotGrouper.isUniformSolidBackground(whiteBar))

        val darkBar = List(12) { "#FF101010" }
        assertTrue(CaptionSlotGrouper.isUniformSolidBackground(darkBar))

        val colorfulPhoto = listOf(
            "#FF2A3B1E", "#FF6E513A", "#FFC89B7B", "#FF182230",
            "#FF455A33", "#FF9A7755", "#FF202820", "#FFB08866",
        )
        assertFalse(CaptionSlotGrouper.isUniformSolidBackground(colorfulPhoto))
    }

    @Test
    fun returnsEmptySlotsWhenOnlyNoiseOrEmpty() {
        assertTrue(CaptionSlotGrouper.group(emptyList()).isEmpty())
        assertTrue(
            CaptionSlotGrouper.group(
                listOf(
                    TextRegion("C", 0.9f, 0.4f, 0.4f, 0.03f, 0.03f),
                    TextRegion("imgflip.com", 0.9f, 0.01f, 0.95f, 0.15f, 0.03f),
                    TextRegion("HBO", 0.9f, 0.80f, 0.86f, 0.14f, 0.04f),
                )
            ).isEmpty()
        )
        val withGenericCornerNoise = CaptionSlotGrouper.group(
            listOf(
                TextRegion("MAIN CAPTION", 0.95f, 0.10f, 0.05f, 0.80f, 0.08f),
                TextRegion("TINY BUG", 0.90f, 0.02f, 0.94f, 0.14f, 0.03f),
            )
        )
        assertEquals(listOf("MAIN CAPTION"), withGenericCornerNoise.map { it.text })
    }

    @Test
    fun keepsRealCaptionsContainingWatermarkSubstringsOrNonCornerBrandWords() {
        val regions = listOf(
            TextRegion("MY NEIGHBOR", 0.95f, 0.02f, 0.03f, 0.30f, 0.06f),
            TextRegion("NETFLIX AND CHILL", 0.94f, 0.10f, 0.45f, 0.80f, 0.06f),
            TextRegion("example.community", 0.92f, 0.20f, 0.62f, 0.45f, 0.06f),
            TextRegion("DASHBOARD LIGHTS UP", 0.93f, 0.12f, 0.84f, 0.76f, 0.06f),
        )
        val slots = CaptionSlotGrouper.group(regions)
        assertEquals(
            listOf("MY NEIGHBOR", "NETFLIX AND CHILL", "example.community", "DASHBOARD LIGHTS UP"),
            slots.map { it.text },
        )
    }

    @Test
    fun defaultBlankCaptionRectPlacesTopAtTopAndBottomAtBottom() {
        val top = CaptionSlotGrouper.defaultBlankCaptionRect(top = true)
        val bottom = CaptionSlotGrouper.defaultBlankCaptionRect(top = false)
        assertEquals(0.06f, top.x, 1e-5f)
        assertEquals(0.04f, top.y, 1e-5f)
        assertEquals(0.88f, top.width, 1e-5f)
        assertEquals(0.14f, top.height, 1e-5f)
        assertEquals(0.06f, bottom.x, 1e-5f)
        assertEquals(0.80f, bottom.y, 1e-5f)
        assertEquals(0.88f, bottom.width, 1e-5f)
        assertEquals(0.15f, bottom.height, 1e-5f)
        assertTrue("Top blank caption must sit above bottom blank caption", top.y < 0.20f && bottom.y > 0.70f)
    }
}
