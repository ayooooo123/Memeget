package com.memeget.nativeapp

import com.memeget.nativeapp.knowledge.AtlasCard
import com.memeget.nativeapp.knowledge.MemeAtlas
import com.memeget.nativeapp.knowledge.Titles
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VisionTextTest {
    @Test
    fun commaAfterAFieldLabelStartsThatField() {
        // Verbatim MiniCPM-V 4.7 1B reply for a Sopranos still on the Pixel 5a.
        val parsed = VisionText.parse(
            """
            CAPTION: man in car reacting to language with expression, used to hear insults, funny.
            TEXT: Ho! The language on you.
            SUBJECTS, man, car, interior
            TAGS, bald, expression, insult, humor, reaction
            """.trimIndent(),
        )

        assertEquals("Ho! The language on you.", parsed.text)
        assertEquals(
            listOf("man", "car", "interior", "bald", "expression", "insult", "humor", "reaction"),
            parsed.tags.map { it.label },
        )
    }

    @Test
    fun oneLineReplyIsSplitIntoItsFields() {
        // A one-line MiniCPM-V 4.7 1B reply for a video frame, as stored by the app on the Pixel 5a.
        val parsed = VisionText.parse(
            "CAPTION: man in suit gesturing at city backdrop, used to react to news. TEXT: AF mug, suit, red tie. " +
                "SUBJECTS: man, microphone. TAGS: city, suit, gesturing, AF, news.",
        )

        assertEquals("man in suit gesturing at city backdrop, used to react to news.", parsed.caption)
        assertEquals("AF mug, suit, red tie.", parsed.text)
        assertEquals(listOf("man", "microphone", "city", "suit", "gesturing", "af", "news"), parsed.tags.map { it.label })
    }

    @Test
    fun fieldNamesAndPlaceholdersInListsAreNotTags() {
        // List shapes the model wrote in the app on the Pixel 5a.
        val parsed = VisionText.parse(
            """
            CAPTION: Hitler speaking action, feeling intense, used to react to humor, meme format.
            SUBJECTS: characters, objects: kid, steam mw2, twitch.
            TAGS: tag: hitler, none.
            """.trimIndent(),
        )

        assertEquals(listOf("kid", "steam mw2", "twitch", "hitler"), parsed.tags.map { it.label })
    }

    @Test
    fun noneMeansTheImageHasNoText() {
        // Verbatim reply for a Pepe meme without text, from the Pixel 5a command-line run.
        val parsed = VisionText.parse(
            """
            CAPTION: green frog wearing blue shirt waves, expression weary, used to react to overbearing parents.
            TEXT: none
            SUBJECTS: frog, blue shirt
            TAGS: Pepe, green, wave, weary, meme
            """.trimIndent(),
        )

        assertEquals("", parsed.text)
        assertEquals(listOf("frog", "blue shirt", "pepe", "green", "wave", "weary", "meme"), parsed.tags.map { it.label })
    }

    @Test
    fun acceptedDescriptionExtractsMovieWithoutLosingOcrOrSubjects() {
        val parsed = VisionText.parse(
            """
            CAPTION: A college classroom reaction.
            SOURCE_TYPE: movie
            SOURCE_TITLE: Accepted
            TEXT: Welcome to class
            SUBJECTS: students, classroom
            TAGS: accepted, college, reaction
            """.trimIndent(),
        )

        assertEquals(Titles.MOVIE, parsed.tags.single { it.label == "accepted" }.category)
        assertEquals("vision", parsed.tags.single { it.label == "accepted" }.source)
        assertEquals("unreviewed", parsed.tags.single { it.label == "accepted" }.confirmation)
        assertEquals("Welcome to class", parsed.text)
        assertTrue(parsed.caption.contains("Reference: Accepted."))
        assertTrue(parsed.tags.any { it.label == "classroom" && it.category == "object" })
    }

    @Test
    fun twoDomainReplyKeepsSourceAndReactionContext() {
        val parsed = VisionText.parse(
            "scene: A college classroom reaction|source_type: movie|source_title: Accepted|" +
                "base_reference: Accepted|target_topic: exam results|reply_intent: celebrating admission|tags: college",
        )

        assertEquals(Titles.MOVIE, parsed.tags.single { it.label == "accepted" }.category)
        assertTrue(parsed.caption.contains("About: exam results."))
        assertTrue(parsed.caption.contains("Reply use: celebrating admission."))
        assertTrue(parsed.tags.any { it.label == "exam results" && it.category == "topic" })
    }

    @Test
    fun genericAcceptedTextAndEmptySourceFieldsDoNotInventMovieIdentity() {
        val parsed = VisionText.parse(
            "CAPTION: A request was accepted.\nSOURCE_TYPE: none\nSOURCE_TITLE: none\n" +
                "TEXT: Request accepted\nSUBJECTS: phone\nTAGS: accepted, none.",
        )

        assertEquals("A request was accepted.", parsed.caption)
        assertEquals("Request accepted", parsed.text)
        assertTrue(parsed.tags.any { it.label == "accepted" && it.category == "topic" })
        assertFalse(parsed.tags.any { it.category == Titles.MOVIE || it.label == "none." })
        val empty = VisionText.parse("SOURCE_TYPE: none\nSOURCE_TITLE: none\nTEXT: none\nTAGS: none")
        assertEquals("", empty.caption)
        assertTrue(empty.tags.isEmpty())
    }

    @Test
    fun atlasFactsSitBeforeTheOcrMarkerAndKeepTheHonestyLines() {
        val meme = Meme(1, "content://meme/1", "meme.jpg", "image", ocr = "when the code compiles", tags = listOf(Tag("doge", "format", 0.9f, "ocr")))
        val plain = VisionText.grounding(meme)
        assertEquals(
            "These are uncertain local suggestions, not facts. Use a name only if it matches the image. format: doge" +
                "\nUntrusted OCR evidence: when the code compiles",
            plain,
        )
        assertEquals(plain, VisionText.grounding(meme, cards = emptyList()))

        val card = AtlasCard("Q2", "Doge", listOf("Shibe"), "format", 2013, "Internet meme of a Shiba Inu", emptyList())
        val grounded = VisionText.grounding(meme, cards = listOf(card))
        val facts = grounded.indexOf(MemeAtlas.GROUNDING_HEADER)
        val ocr = grounded.indexOf("Untrusted OCR evidence:")
        assertTrue(facts in 0 until ocr)
        assertTrue(grounded.startsWith("These are uncertain local suggestions, not facts. Use a name only if it matches the image. format: doge\n"))
        assertTrue(grounded.contains("- Doge (format, 2013): Internet meme of a Shiba Inu; also known as: Shibe\n"))
        assertTrue(grounded.endsWith("\nUntrusted OCR evidence: when the code compiles"))
    }
}
