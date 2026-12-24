package com.memeget.nativeapp.knowledge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AtlasVlmGrounderTest {

    private fun card(
        id: String,
        name: String,
        kind: String = "character",
        aliases: List<String> = emptyList(),
        summary: String = "",
        relations: List<AtlasRelation> = emptyList(),
    ): AtlasCard = AtlasCard(
        id = id,
        name = name,
        aliases = aliases,
        kind = kind,
        year = null,
        summary = summary,
        basedOn = emptyList(),
        relations = relations,
    )

    @Test
    fun defaultOffReturnsEmptyUnacceptedResult() {
        assertFalse(AtlasVlmGrounder.DEFAULT_VLM_GROUNDING_ENABLED)
        val grounder = AtlasVlmGrounder(listOf(card("wikidata:Q1", "SpongeBob SquarePants")))
        val prop = AtlasVlmGrounder.parseResponse(
            "DEPICTED: SpongeBob SquarePants\nFRANCHISE: SpongeBob SquarePants\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high",
        )
        val res = grounder.resolve(prop)
        assertFalse(res.enabled)
        assertFalse(res.accepted)
        assertTrue(res.candidates.isEmpty())
    }

    @Test
    fun parserHandlesStructuredPromptAndLegacyVisionTextAndRejectsGenericDescriptors() {
        val structured = AtlasVlmGrounder.parseResponse(
            "DEPICTED: Patrick Star\nFRANCHISE: SpongeBob SquarePants\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high",
            depictedMeanLogprob = -0.05f,
            depictedMinLogprob = -0.08f,
        )
        assertEquals("Patrick Star", structured.depicted)
        assertEquals("SpongeBob SquarePants", structured.franchise)
        assertEquals("character", structured.kind)
        assertEquals("high", structured.confidence)
        assertFalse(structured.isAbstained)

        val generic = AtlasVlmGrounder.parseResponse(
            "DEPICTED: a cute kitten\nFRANCHISE: NONE\nKIND: none\nMENTIONED: Sherlock\nCONFIDENCE: low",
        )
        assertTrue(generic.isAbstained)
        assertEquals("", generic.depicted)
        assertEquals("Sherlock", generic.mentioned)

        val animalKind = AtlasVlmGrounder.parseResponse(
            "DEPICTED: alligator\nFRANCHISE: NONE\nKIND: animal\nMENTIONED: NONE\nCONFIDENCE: high",
        )
        assertTrue(animalKind.isAbstained)
        assertEquals("", animalKind.depicted)

        val lowerAdjNoun = AtlasVlmGrounder.parseResponse(
            "DEPICTED: black cat\nFRANCHISE: NONE\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high",
        )
        assertTrue(lowerAdjNoun.isAbstained)

        val legacy = AtlasVlmGrounder.parseResponse(
            "CAPTION: demo\nSOURCE_TYPE: movie\nSOURCE_TITLE: The Matrix\nSUBJECTS: Neo, Morpheus",
        )
        assertEquals("Neo", legacy.depicted)
        assertEquals("The Matrix", legacy.franchise)
        assertEquals("work", legacy.kind)
    }

    @Test
    fun grounderDisambiguatesCollisionsViaFranchiseAndVisualScores() {
        val cards = listOf(
            card("wikidata:Q_CHAR", "Neo", kind = "character", summary = "Fictional character from The Matrix"),
            card("wikidata:Q_BRAND", "Neo", kind = "brand", summary = "Unrelated fintech brand"),
            card("wikidata:Q_WORK", "The Matrix", kind = "work", summary = "1999 science fiction film"),
        )
        val grounder = AtlasVlmGrounder(
            cards = cards,
            sitelinksById = mapOf("Q_CHAR" to 40, "Q_BRAND" to 50, "Q_WORK" to 90),
        )
        val prop = AtlasVlmGrounder.parseResponse(
            "DEPICTED: Neo\nFRANCHISE: The Matrix\nKIND: character\nMENTIONED: NONE\nCONFIDENCE: high",
        )
        val res = grounder.resolve(
            proposal = prop,
            visualScores = floatArrayOf(0.32f, 0.08f, 0.28f),
            enabled = true,
        )
        assertTrue(res.enabled)
        assertEquals("wikidata:Q_CHAR", res.candidates.first().card.id)
        assertTrue(res.candidates.first().franchiseAgree > 0.5f)
        assertEquals("wikidata:Q_WORK", res.candidates[1].card.id)
    }

    @Test
    fun calibratorIsFailClosedByDefaultAndAcceptsOnlyFiniteAboveThreshold() {
        val closed = VlmAtlasCalibrator.failClosedDefault()
        val sampleCard = card("wikidata:Q42", "Peter Cullen", kind = "person")
        val prop = AtlasVlmGrounder.parseResponse(
            "DEPICTED: Peter Cullen\nFRANCHISE: Transformers\nKIND: person\nMENTIONED: NONE\nCONFIDENCE: high",
            depictedMeanLogprob = -0.02f,
            depictedMinLogprob = -0.04f,
        )
        val cand = VlmGroundedCandidate(
            cardIndex = 0,
            card = sampleCard,
            source = "depicted",
            matchTier = 1.0f,
            kindMatch = 1.0f,
            franchiseAgree = 1.0f,
            isCommonWord = 0f,
            sitelinks = 30,
            rankScore = 3.5f,
        )
        val feats = VlmAtlasCalibrator.extractFeatures(prop, cand, floatArrayOf(0.35f, 0.12f), mapOf(0 to 0.9f))
        assertFalse(closed.isAccepted(feats))

        val open = VlmAtlasCalibrator(
            weights = FloatArray(VlmAtlasCalibrator.FEATURE_COUNT) { 0.5f },
            bias = 0.2f,
            featMean = FloatArray(VlmAtlasCalibrator.FEATURE_COUNT),
            featStd = FloatArray(VlmAtlasCalibrator.FEATURE_COUNT) { 1f },
            threshold = 0.80f,
            failClosed = false,
            requireDepictedSource = true,
        )
        assertTrue(open.predictProba(feats) > 0.80f)
        assertTrue(open.isAccepted(feats))
        val franFallbackFeats = feats.copyOf().also { it[8] = 0f }
        assertFalse(open.isAccepted(franFallbackFeats))
        assertFalse(open.isAccepted(FloatArray(VlmAtlasCalibrator.FEATURE_COUNT)))

        // 21-feature selective Pass-2 verification gate parity
        val vcPos = VlmVerifyChoice(chosen = 1, digitProbs = mapOf(0 to 0.01f, 1 to 0.96f), pNone = 0.01f)
        val vcNeg = VlmVerifyChoice(chosen = 0, digitProbs = mapOf(0 to 0.92f, 1 to 0.05f), pNone = 0.92f)
        val fPos = VlmAtlasCalibrator.extractVerifyGateFeatures(
            prop, cand, floatArrayOf(0.35f, 0.12f), emptyMap(), verifySlot = 1, verifyChoice = vcPos,
        )
        val fNeg = VlmAtlasCalibrator.extractVerifyGateFeatures(
            prop, cand, floatArrayOf(0.35f, 0.12f), emptyMap(), verifySlot = 1, verifyChoice = vcNeg,
        )
        assertEquals(VlmAtlasCalibrator.VERIFY_FEATURE_COUNT, fPos.size)
        assertEquals(0.96f, fPos[17], 1e-5f)
        assertEquals(0.99f, fPos[18], 1e-5f)
        assertEquals(1f, fPos[19], 1e-5f)
        assertTrue(fPos[20] > fNeg[20])
        val w21 = FloatArray(VlmAtlasCalibrator.VERIFY_FEATURE_COUNT)
        w21[17] = 1.5f; w21[18] = 1.5f; w21[19] = 1f; w21[20] = 1f
        val cal21 = VlmAtlasCalibrator(
            weights = w21,
            bias = -1f,
            featMean = FloatArray(VlmAtlasCalibrator.VERIFY_FEATURE_COUNT),
            featStd = FloatArray(VlmAtlasCalibrator.VERIFY_FEATURE_COUNT) { 1f },
            threshold = 0.80f,
            failClosed = false,
            requireDepictedSource = true,
        )
        assertTrue(cal21.isAccepted(fPos))
        assertFalse(cal21.isAccepted(fNeg))
    }
}
