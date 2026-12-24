package com.memeget.nativeapp.knowledge

import com.memeget.nativeapp.TextRegion
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.exp
import kotlin.math.ln

class AtlasOcrFusionTest {

    private fun card(
        id: String,
        name: String,
        kind: String = "work",
        aliases: List<String> = emptyList(),
    ): AtlasCard = AtlasCard(
        id = id,
        name = name,
        aliases = aliases,
        kind = kind,
        year = null,
        summary = "Synthetic test card",
        basedOn = emptyList(),
    )

    @Test
    fun defaultOffPreservesFrozenStep6BaseHitsUntouched() {
        assertFalse(AtlasOcrFusion.DEFAULT_OCR_FUSION_ENABLED)
        assertEquals(0.04f, AtlasOcrFusion.DEFAULT_OCR_FUSION_ALPHA, 1e-6f)

        val c1 = card("Q1", "Serena Williams", kind = "person")
        val c2 = card("Q2", "Silicon Valley", kind = "work")
        val layout = AtlasOcrFusion.splitRegions(
            regions = listOf(
                TextRegion("SILICON VALLEY SEASON FINALE", 0.96f, 50f, 30f, 900f, 90f),
                TextRegion("HBO", 0.90f, 860f, 25f, 100f, 40f),
            ),
            imageWidth = 1000,
            imageHeight = 1000,
        )
        val baseHits = listOf(
            AtlasPackHit(index = 0, card = c1, score = 0.80f),
            AtlasPackHit(index = 1, card = c2, score = 0.78f),
        )

        val result = AtlasOcrFusion.fuse(
            baseHits = baseHits,
            cards = listOf(c1, c2),
            layout = layout,
        )

        assertFalse(result.enabled)
        assertEquals(baseHits, result.depictedHits)
        assertTrue(result.mentionedCards.isEmpty())
        assertTrue(result.watermarksMatched.isEmpty())
    }

    @Test
    fun stripMemeHostBoilerplateRemovesHostAndStockTags() {
        val raw = "ifunny.co WHEN THE CODE COMPILES imgflip.com made with mematic shutterstock"
        val cleaned = AtlasOcrFusion.stripMemeHostBoilerplate(raw)
        assertEquals("WHEN THE CODE COMPILES", cleaned)
    }

    @Test
    fun stopwordGuardBlocksCommonWordsAndTheStopwordTitles() {
        val cards = listOf(
            card("Q_IT", "It", kind = "work"),
            card("Q_YOU", "You", kind = "work"),
            card("Q_LIFE", "Life", kind = "work"),
            card("Q_CAR", "The Car", kind = "work"),
            card("Q_SV", "Silicon Valley", kind = "work"),
            card("Q_POKEMON", "Pokemon", kind = "work"),
        )
        val ocr = "It is your life and you bought the car while watching Silicon Valley and Pokemon"
        val matches = AtlasOcrFusion.matchCatalog(cards = cards, ocrText = ocr)
        val ids = matches.map { it.card.id }

        assertFalse("Q_IT" in ids)
        assertFalse("Q_YOU" in ids)
        assertFalse("Q_LIFE" in ids)
        assertFalse("Q_CAR" in ids)
        assertTrue("Q_SV" in ids)
        assertTrue("Q_POKEMON" in ids)
    }

    @Test
    fun gluedMultiWordRecoveryMatchesLongCanonicalNames() {
        val cards = listOf(
            card("Q_KJ", "Kylie Jenner", kind = "person"),
            card("Q_SWRC", "Star Wars Republic Commando", kind = "work"),
        )
        val matches = AtlasOcrFusion.matchCatalog(
            cards = cards,
            ocrText = "KYLIEJENNERSURPRISES FANS WITH Starwars republic commando",
        )
        val byId = matches.associateBy { it.card.id }

        assertEquals("glued_multi", byId["Q_KJ"]?.matchType)
        assertEquals(0.90f, byId["Q_KJ"]?.strength ?: 0f, 1e-6f)
        assertEquals("glued_multi", byId["Q_SWRC"]?.matchType)
        assertEquals(0.90f, byId["Q_SWRC"]?.strength ?: 0f, 1e-6f)
    }

    @Test
    fun cleanWatermarkMatchingHitsBrandsAndRejectsShortWorkTitlesInCorners() {
        val hbo = card("Q_HBO", "HBO", kind = "brand")
        val upMovie = card("Q_UP", "Up", kind = "work")
        val herMovie = card("Q_HER", "Her", kind = "work")
        val cards = listOf(hbo, upMovie, herMovie)

        val matches = AtlasOcrFusion.matchCatalog(
            cards = cards,
            ocrText = "REGULAR CAPTION",
            watermarkText = "HBO UP HER",
        )

        assertEquals(listOf("Q_HBO"), matches.map { it.card.id })
        assertEquals("watermark", matches.first().matchType)
        assertEquals(0.80f, matches.first().strength, 1e-6f)
    }

    @Test
    fun additiveFusionPromotesOcrCorroboratedHitAndSeparatesMentionedFromDepicted() {
        val visualTop = card("Q1", "Generic Show", kind = "work")
        val ocrBacked = card("Q2", "Silicon Valley", kind = "work")
        val mentionedOnly = card("Q3", "Serena Williams", kind = "person")
        val hbo = card("Q4", "HBO", kind = "brand")
        val cards = listOf(visualTop, ocrBacked, mentionedOnly, hbo)

        val layout = AtlasOcrFusion.splitRegions(
            regions = listOf(
                TextRegion("SILICON VALLEY FEATURING SERENA WILLIAMS", 0.95f, 40f, 20f, 920f, 80f),
                TextRegion("HBO", 0.92f, 860f, 30f, 100f, 40f),
            ),
            imageWidth = 1000,
            imageHeight = 1000,
        )
        val baseHits = listOf(
            AtlasPackHit(index = 0, card = visualTop, score = 0.80f),
            AtlasPackHit(index = 1, card = ocrBacked, score = 0.78f),
        )

        val result = AtlasOcrFusion.fuse(
            baseHits = baseHits,
            cards = cards,
            layout = layout,
            enabled = true,
            alpha = 0.04f,
            topK = 2,
        )

        assertTrue(result.enabled)
        assertEquals(listOf("Q2", "Q1"), result.depictedHits.map { it.card.id })
        assertEquals(0.82f, result.depictedHits[0].score, 1e-5f)
        assertEquals(0.80f, result.depictedHits[1].score, 1e-5f)
        assertTrue(result.mentionedCards.map { it.id }.containsAll(listOf("Q2", "Q3", "Q4")))
        assertEquals(listOf("hbo"), result.watermarksMatched)
    }

    @Test
    fun calibratorFailClosedRejectsAllAndFiniteThresholdMatchesSigmoidMath() {
        val features = OcrFusionCalibrator.extractFeatures(
            fusedScores = floatArrayOf(0.84f, 0.74f, 0.70f, 0.68f, 0.64f),
            visualScores = floatArrayOf(0.80f, 0.74f, 0.70f, 0.68f, 0.64f),
            ocrTop1Strength = 1.0f,
            ocrMatchCount = 2,
        )
        assertEquals(8, features.size)
        assertEquals(0.84f, features[0], 1e-6f)
        assertEquals(0.10f, features[1], 1e-6f)
        assertEquals(0.20f, features[3], 1e-6f)
        assertEquals(0.80f, features[4], 1e-6f)
        assertEquals(0.06f, features[5], 1e-6f)
        assertEquals(1.0f, features[6], 1e-6f)
        assertEquals(ln(3.0).toFloat(), features[7], 1e-6f)

        val failClosed = OcrFusionCalibrator(
            weights = FloatArray(8) { 1.0f },
            bias = 5.0f,
            featMean = FloatArray(8) { 0.0f },
            featStd = FloatArray(8) { 1.0f },
            threshold = Float.POSITIVE_INFINITY,
        )
        assertFalse(failClosed.isAccepted(features))

        val weights = floatArrayOf(1.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.5f, 0.0f)
        val mean = FloatArray(8) { 0.0f }
        val std = FloatArray(8) { 1.0f }
        val bias = -0.5f
        val expectedLogit = 1.0 * 0.84 + 0.5 * 0.10 + 0.5 * 1.0 - 0.5
        val expectedProb = (1.0 / (1.0 + exp(-expectedLogit))).toFloat()

        val calibrator = OcrFusionCalibrator(
            weights = weights,
            bias = bias,
            featMean = mean,
            featStd = std,
            threshold = 0.65f,
        )
        val prob = calibrator.predictProba(features)
        assertEquals(expectedProb, prob, 1e-5f)
        assertTrue(calibrator.isAccepted(features))
    }
}
