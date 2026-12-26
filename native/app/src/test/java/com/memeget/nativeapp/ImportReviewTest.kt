package com.memeget.nativeapp

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ImportReviewTest {
    @Test
    fun sharedTextKeepsDistinctTargetsInOrderAndAccountsForIgnoredLinks() {
        val links = importLinksIn(
            "See (https://EXAMPLE.com/a?post=1). https://example.com:99999/bad\n" +
                "https://example.com/a?post=2 https://example.com/a?post=1!"
        )
        assertEquals(listOf("https://example.com/a?post=1", "https://example.com/a?post=2"), links.urls)
        assertEquals(1, links.repeated)
        assertEquals(1, links.invalid)
    }

    @Test
    fun blankUnsupportedAndMalformedInputOfferNoImportTarget() {
        assertTrue(importLinksIn("  ").urls.isEmpty())
        assertTrue(importLinksIn("file:///photo.jpg and ftp://example.com").urls.isEmpty())
        assertTrue(importLinksIn("https://example.com:99999/post").urls.isEmpty())
    }

    @Test
    fun exactCopiesPointToThePreviousMatchingCardNotThePreviousFilename() {
        fun card(id: Long, hash: String, name: String = "same.png") =
            Meme(id, "file:///$id/$name", name, "image", contentHash = hash)

        val copies = reviewCopies(
            listOf(card(9, "abc"), card(2, ""), card(3, "abc", "other.png"), card(4, "xyz"), card(5, ""), card(7, "abc"))
        )
        assertEquals(
            mapOf(9L to ReviewCopy(1, 3, null), 3L to ReviewCopy(2, 3, 9L), 7L to ReviewCopy(3, 3, 3L)),
            copies,
        )
    }

    @Test
    fun restoredReviewCountsSkipsTowardPositionButNotAnswersAndExcludesMissingCards() {
        val history = listOf(1L to true, 2L to false, 3L to null, 4L to false, 5L to null)
        val tally = reviewTally(setOf(1L, 3L, 4L, 6L), history)
        assertEquals(ReviewTally(yes = 1, no = 1, skipped = 1, unavailable = 2), tally)
        assertEquals(2, tally.answered)
        assertEquals(3, tally.checked)
        assertEquals(0, reviewTally(emptySet(), history).answered)
        assertEquals(0, reviewTally(setOf(1L), listOf(1L to null)).answered)
    }
}
