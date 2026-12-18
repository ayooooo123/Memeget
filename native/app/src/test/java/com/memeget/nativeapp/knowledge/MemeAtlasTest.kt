package com.memeget.nativeapp.knowledge

import com.memeget.nativeapp.Tag
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class MemeAtlasTest {
    private fun atlas(cards: String, format: String = "memeget-atlas-cards", version: Int = 1): MemeAtlas =
        MemeAtlas.loadFromStream("""{"format":"$format","version":$version,"cards":[$cards]}""".byteInputStream())

    private fun card(id: String, name: String, aliases: List<String> = emptyList(), kind: String = "format", year: Int? = null, summary: String = "Internet meme") =
        """{"id":"$id","name":"$name","aliases":[${aliases.joinToString(",") { "\"$it\"" }}],"kind":"$kind","year":${year ?: "null"},"summary":"$summary","basedOn":[],"license":"CC0","source":"wikidata"}"""

    private val sample = atlas(
        listOf(
            card("Q1", "Distracted Boyfriend", listOf("Man Looking at Other Woman", "DB"), year = 2017, summary = "Stock photo meme"),
            card("Q2", "Doge", listOf("Shibe Doge"), year = 2013),
            card("Q3", "Pepe the Frog", listOf("Pepe", "Sad Frog"), kind = "character"),
            card("Q4", "Wojak", listOf("Sad Frog", "Feels Guy")),
            card("Q5", "Shibe Doge", kind = "character"),
        ).joinToString(","),
    )

    private fun ocr(label: String, score: Float = 0f) = Tag(label, "format", score = score, source = "ocr")

    @Test
    fun wrongFormatOrVersionIsRejected() {
        assertThrows(IllegalArgumentException::class.java) { atlas(card("Q1", "Doge"), format = "other") }
        assertThrows(IllegalArgumentException::class.java) { atlas(card("Q1", "Doge"), version = 2) }
    }

    @Test
    fun nameAndAliasMatchCaseInsensitively() {
        assertEquals("Q1", sample.cardsFor(listOf(ocr("  distracted boyfriend "))).single().id)
        assertEquals("Q1", sample.cardsFor(listOf(ocr("man looking at other woman"))).single().id)
        assertEquals(2017, sample.cardFor("Distracted Boyfriend")?.year)
    }

    @Test
    fun shortAndSharedAliasesAreIgnored() {
        assertNull(sample.cardFor("db"))
        assertNull(sample.cardFor("sad frog"))
        assertEquals("Q4", sample.cardFor("feels guy")?.id)
    }

    @Test
    fun aCardsNameBeatsAnotherCardsAlias() {
        assertEquals("Q5", sample.cardFor("shibe doge")?.id)
    }

    @Test
    fun untrustedTagsFindNoCard() {
        assertTrue(sample.cardsFor(listOf(Tag("doge", score = 0.5f, source = "vision"))).isEmpty())
        assertTrue(sample.cardsFor(listOf(Tag("doge", score = 0.9f, source = "propagated"))).isEmpty())
        assertTrue(sample.cardsFor(listOf(Tag("doge", score = 0.9f, source = "cloud"))).isEmpty())
        assertTrue(sample.cardsFor(listOf(Tag("doge", source = "manual", confirmation = "rejected"))).isEmpty())
        assertTrue(sample.cardsFor(listOf(Tag("doge", "emotion", score = 0.9f, source = "open_vocab"))).isEmpty())
        assertEquals("Q2", sample.cardsFor(listOf(Tag("doge", score = 0.74f, source = "open_vocab"))).single().id)
        assertEquals("Q2", sample.cardsFor(listOf(Tag("doge", source = "entity_pack"))).single().id)
    }

    @Test
    fun cardsAreOrderedByScoreDedupedAndLimited() {
        val tags = listOf(
            ocr("doge", 0.2f),
            ocr("pepe", 0.9f),
            ocr("pepe the frog", 0.8f),
            ocr("wojak", 0.5f),
            ocr("distracted boyfriend", 0.1f),
        )
        assertEquals(listOf("Q3", "Q4", "Q2"), sample.cardsFor(tags).map { it.id })
        assertEquals(listOf("Q3"), sample.cardsFor(tags, limit = 1).map { it.id })
    }

    @Test
    fun groundingBlockListsFactsAndStaysShort() {
        val block = MemeAtlas.groundingBlock(listOf(sample.cardFor("distracted boyfriend")!!, sample.cardFor("pepe")!!))
        assertEquals(
            MemeAtlas.GROUNDING_HEADER +
                "\n- Distracted Boyfriend (format, 2017): Stock photo meme; also known as: Man Looking at Other Woman, DB" +
                "\n- Pepe the Frog (character): Internet meme; also known as: Pepe, Sad Frog",
            block,
        )
        assertEquals("", MemeAtlas.groundingBlock(emptyList()))

        val long = atlas(
            (1..6).joinToString(",") { i ->
                card("Q$i", "Meme $i", listOf("alias one $i", "alias two $i", "alias three $i", "alias four $i"), summary = "x".repeat(300))
            },
        )
        val capped = MemeAtlas.groundingBlock(long.cards)
        assertTrue(capped.length <= 600)
        assertTrue(capped.contains("- Meme 1 (format): ${"x".repeat(160)}; also known as: alias one 1, alias two 1, alias three 1"))
        assertTrue(!capped.contains("x".repeat(161)) && !capped.contains("alias four"))
    }
}
