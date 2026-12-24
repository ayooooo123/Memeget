package com.memeget.nativeapp.knowledge

import com.memeget.nativeapp.TextRegion
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AtlasContextIdentifierTest {

    private fun sampleAtlas(): MemeAtlas {
        val json = """
            {
              "format": "memeget-atlas-cards",
              "version": 2,
              "entities": [
                {"id":"Q1","name":"Serena Williams","aliases":[],"kind":"person","summary":"Tennis player","basedOn":[],"license":"CC0","source":"wikidata"},
                {"id":"Q2","name":"Silicon Valley","aliases":[],"kind":"work","summary":"Comedy series","basedOn":[],"license":"CC0","source":"wikidata"},
                {"id":"Q3","name":"Alex Rivera","aliases":[],"kind":"person","summary":"TV host","basedOn":[],"license":"CC0","source":"wikidata"}
              ]
            }
        """.trimIndent()
        return MemeAtlas.loadFromStream(json.byteInputStream())
    }

    @Test
    fun splitRegionsSeparatesImpactCaptionCornerWatermarkAndChyron() {
        val regions = listOf(
            TextRegion("WHEN SERENA WILLIAMS PLAYS", 0.95f, 40f, 20f, 920f, 80f),
            TextRegion("HBO", 0.90f, 860f, 30f, 110f, 45f),
            TextRegion("HOST: ALEX RIVERA", 0.92f, 120f, 540f, 500f, 55f),
            TextRegion("BOTTOM IMPACT LINE", 0.94f, 60f, 880f, 880f, 75f),
        )
        val split = AtlasContextIdentifier.splitRegions(regions, imageWidth = 1000, imageHeight = 1000)

        assertEquals(2, split.captionRegions.size)
        assertEquals(1, split.watermarkRegions.size)
        assertEquals(1, split.inframeRegions.size)
        assertTrue(split.captionText.contains("SERENA WILLIAMS"))
        assertEquals("HBO", split.watermarkText)
        assertTrue(split.inframeText.contains("ALEX RIVERA"))
    }

    @Test
    fun captionOnlyPersonMentionIsSuppressedFromDepictedAndAbstains() {
        val atlas = sampleAtlas()
        val serena = atlas.cards[0]
        val siliconValley = atlas.cards[1]

        val layout = AtlasContextIdentifier.splitRegions(
            regions = listOf(
                TextRegion("SERENA WILLIAMS AT THE PODCAST", 0.96f, 50f, 30f, 900f, 90f),
                TextRegion("LIVE", 0.85f, 880f, 25f, 90f, 40f),
            ),
            imageWidth = 1000,
            imageHeight = 1000,
        )
        val baseHits = listOf(
            AtlasPackHit(index = 0, card = serena, score = 0.82f),
            AtlasPackHit(index = 1, card = siliconValley, score = 0.61f),
        )
        val maskedHits = listOf(
            AtlasPackHit(index = 0, card = serena, score = 0.41f),
            AtlasPackHit(index = 1, card = siliconValley, score = 0.60f),
        )

        val result = AtlasContextIdentifier.identify(
            atlas = atlas,
            baseHits = baseHits,
            maskedHits = maskedHits,
            layout = layout,
            enabled = true,
        )

        assertEquals(listOf("Q1"), result.mentionedCards.map { it.id })
        assertEquals(listOf("Q2"), result.depictedHits.map { it.card.id })
        assertTrue(result.abstainedPerson)
        assertEquals("caption_only_person_mention", result.abstainReason)
    }

    @Test
    fun multiLineTopWhiteCaptionBarContinuesIntoSecondLineAndSuppressesPerson() {
        val atlas = sampleAtlas()
        val serena = atlas.cards[0]
        val siliconValley = atlas.cards[1]
        val layout = AtlasContextIdentifier.splitRegions(
            regions = listOf(
                TextRegion("WHEN SOMEONE MENTIONS", 0.95f, 80f, 190f, 840f, 60f),
                TextRegion("SERENA WILLIAMS ON A PODCAST", 0.95f, 80f, 270f, 840f, 60f),
            ),
            imageWidth = 1000,
            imageHeight = 1000,
        )
        assertEquals(2, layout.captionRegions.size)
        assertTrue(layout.inframeRegions.isEmpty())
        assertTrue(layout.captionText.contains("SERENA WILLIAMS"))

        val result = AtlasContextIdentifier.identify(
            atlas = atlas,
            baseHits = listOf(
                AtlasPackHit(index = 0, card = serena, score = 0.80f),
                AtlasPackHit(index = 1, card = siliconValley, score = 0.62f),
            ),
            maskedHits = null,
            layout = layout,
            enabled = true,
        )
        assertEquals(listOf("Q1"), result.mentionedCards.map { it.id })
        assertEquals(listOf("Q2"), result.depictedHits.map { it.card.id })
        assertTrue(result.abstainedPerson)
    }

    @Test
    fun broadcastWatermarkAndLowerThirdChyronInBottomStripCorroboratePerson() {
        val atlas = sampleAtlas()
        val alex = atlas.cards[2]
        val layout = AtlasContextIdentifier.splitRegions(
            regions = listOf(
                TextRegion("HBO", 0.91f, 860f, 35f, 100f, 40f),
                TextRegion("ALEX RIVERA | HOST", 0.93f, 120f, 840f, 640f, 50f),
            ),
            imageWidth = 1000,
            imageHeight = 1000,
        )
        assertTrue(layout.captionRegions.isEmpty())
        assertEquals(1, layout.inframeRegions.size)

        val baseHits = listOf(AtlasPackHit(index = 2, card = alex, score = 0.77f))
        val result = AtlasContextIdentifier.identify(
            atlas = atlas,
            baseHits = baseHits,
            maskedHits = null,
            layout = layout,
            enabled = true,
        )

        assertEquals(listOf("hbo"), result.watermarksMatched)
        assertEquals(listOf("Q3"), result.mentionedCards.map { it.id })
        assertEquals(listOf("Q3"), result.depictedHits.map { it.card.id })
        assertFalse(result.abstainedPerson)
    }

    @Test
    fun identifyDefaultsToOffPreservingFrozenStep6Baseline() {
        assertFalse(AtlasContextIdentifier.DEFAULT_CONTEXT_IDENTIFICATION_ENABLED)

        val atlas = sampleAtlas()
        val serena = atlas.cards[0]
        val siliconValley = atlas.cards[1]
        val layout = AtlasContextIdentifier.splitRegions(
            regions = listOf(
                TextRegion("SERENA WILLIAMS AT THE PODCAST", 0.96f, 50f, 30f, 900f, 90f),
                TextRegion("LIVE", 0.85f, 880f, 25f, 90f, 40f),
            ),
            imageWidth = 1000,
            imageHeight = 1000,
        )
        val baseHits = listOf(
            AtlasPackHit(index = 0, card = serena, score = 0.82f),
            AtlasPackHit(index = 1, card = siliconValley, score = 0.61f),
        )
        val maskedHits = listOf(
            AtlasPackHit(index = 0, card = serena, score = 0.41f),
            AtlasPackHit(index = 1, card = siliconValley, score = 0.60f),
        )

        val result = AtlasContextIdentifier.identify(
            atlas = atlas,
            baseHits = baseHits,
            maskedHits = maskedHits,
            layout = layout,
        )

        assertEquals(baseHits, result.depictedHits)
        assertTrue(result.mentionedCards.isEmpty())
        assertTrue(result.watermarksMatched.isEmpty())
        assertFalse(result.abstainedPerson)
        assertEquals("disabled_default_off", result.abstainReason)
    }
}
