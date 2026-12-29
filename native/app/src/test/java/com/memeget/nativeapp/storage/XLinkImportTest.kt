package com.memeget.nativeapp.storage

import android.app.Application
import android.content.Intent
import android.text.SpannableString
import com.memeget.nativeapp.sharedLink
import kotlinx.coroutines.runBlocking
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.Dispatcher
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.RecordedRequest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.IOException
import java.nio.file.Files
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger

class XLinkImportTest {
    @Test
    fun publicPostLinksInSharedOrPastedText() {
        val links = listOf(
            "Look at this https://x.com/a/status/1?s=46 lol",
            "https://www.x.com/a/statuses/1?s=20&t=abc",
            "https://mobile.x.com/i/status/1/photo/1",
            "https://twitter.com/i/web/status/1/video/1#clip",
            "(https://MOBILE.TWITTER.COM/a/status/1).",
            "https://X.COM/i/web/status/1#fragment",
            "See “https://x.com/a/status/1”...",
            "mobile.twitter.com/a/status/1!",
        )
        for (text in links) {
            val url = requireNotNull(LinkResolver.extractUrl(text)) { text }
            assertEquals(text, "1", LinkResolver.tweetId(url))
        }
        assertEquals("1", LinkResolver.tweetId("https://WWW.X.COM/i/web/status/1"))
        assertEquals("https://x.com/a/status/1?s=20&t=abc", LinkResolver.extractUrl("https://x.com/a/status/1?s=20&t=abc)."))
    }

    @Test
    fun onlyTheParsedHostAndPostPathIdentifyATweet() {
        for (url in listOf(
            "notx.com/a/status/1", "example.com/?u=x.com/a/status/1",
            "https://notx.com/a/status/1", "https://example.com/?u=x.com/a/status/1",
            "https://x.com/?u=https://x.com/a/status/1", "https://x.com/a/status/1bad",
        )) {
            assertNull(url, LinkResolver.tweetId(url))
        }
    }

    @Test
    fun fourPhotosDownloadAndSaveInPostOrder() {
        val names = mutableListOf<String>()
        val ids = importPost(listOf("1.jpg", "2.jpg", "3.jpg", "4.jpg")) {
            names += it.fileName
            it.file.readText().toLong()
        }
        assertEquals(listOf(1L, 2L, 3L, 4L), ids)
        assertEquals(listOf("tweet_42.jpg", "tweet_42_2.jpg", "tweet_42_3.jpg", "tweet_42_4.jpg"), names)
    }

    @Test
    fun refusedSecondItemDoesNotReplaceOrDiscardTheOtherItems() {
        var notice: String? = null
        val names = mutableListOf<String>()
        val ids = importPost(listOf("1.jpg", "2.mp4", "3.mp4"), setOf("2.mp4"), { notice = it }) {
            names += it.fileName
            it.file.readText().toLong()
        }
        assertEquals(listOf(1L, 3L), ids)
        assertEquals(listOf("tweet_42.jpg", "tweet_42_3.mp4"), names)
        assertTrue(notice.orEmpty().contains("2 of 3"))
        assertTrue(notice.orEmpty().contains("403"))
    }

    @Test
    fun expiredVideoIsNotReplacedByAnotherItem() {
        var notice: String? = null
        val names = mutableListOf<String>()
        val ids = importPost(
            listOf("1.mp4", "2.mp4", "3.mp4"),
            refusedOnce = setOf("2.mp4"),
            onPartial = { notice = it },
        ) {
            names += it.fileName
            it.file.readText().toLong()
        }
        assertEquals(listOf(1L, 3L), ids)
        assertEquals(listOf("tweet_42.mp4", "tweet_42_3.mp4"), names)
        assertTrue(notice.orEmpty().contains("2 of 3"))
    }

    @Test
    fun saveFailureReleasesTheFileBeforeTheNextDownload() {
        var notice: String? = null
        val ids = importPost(listOf("1.jpg", "2.jpg"), onPartial = { notice = it }) {
            if (it.file.readText() == "1") throw IOException("Folder unavailable")
            2L
        }
        assertEquals(listOf(2L), ids)
        assertTrue(notice.orEmpty().contains("1 of 2"))
        assertTrue(notice.orEmpty().contains("Folder unavailable"))
    }

    @Test
    fun allDownloadsRefusedReportsTheActualFailure() {
        val files = listOf("1.jpg", "2.jpg")
        val failure = assertThrows(IOException::class.java) {
            importPost(files, files.toSet()) { throw AssertionError("Refused media was saved") }
        }
        assertTrue(failure.message.orEmpty().contains("403"))
    }

    @Test
    fun ignoresDownloadsBeyondFourItems() {
        val files = (1..6).map { "$it.jpg" }
        val ids = importPost(files, expectedDownloads = files.take(4)) { it.file.readText().toLong() }
        assertEquals(listOf(1L, 2L, 3L, 4L), ids)
    }

    @Test
    fun sharedLimitStopsBeforeNextRequestEvenIfSavingFailed() {
        val files = listOf("1.jpg", "2.mp4", "3.jpg")
        var notice = ""
        val ids = importPost(files, onPartial = { notice = it }, limit = 2L, expectedDownloads = files.take(2)) {
            if (it.file.readText() == "1") throw IOException("Save failed")
            it.file.readText().toLong()
        }
        assertEquals(listOf(2L), ids)
        assertTrue(notice.contains("1 of 3"))
    }

    @Test
    fun crossingLimitDiscardsPartialFileAndStopsDownloads() {
        val files = listOf("1.jpg", "22.mp4", "3.jpg")
        var notice = ""
        val ids = importPost(files, onPartial = { notice = it }, limit = 2L, expectedDownloads = files.take(2)) {
            it.file.readText().toLong()
        }
        assertEquals(listOf(1L), ids)
        assertTrue(notice.contains("limit"))
    }

    private fun importPost(
        files: List<String>,
        refused: Set<String> = emptySet(),
        onPartial: (String) -> Unit = { throw AssertionError(it) },
        refusedOnce: Set<String> = emptySet(),
        limit: Long = Long.MAX_VALUE,
        expectedDownloads: List<String> = files,
        save: (LinkResolver.DownloadedMedia) -> Long,
    ): List<Long> = MockWebServer().use { server ->
        val downloads = ConcurrentLinkedQueue<String>()
        val hosts = ConcurrentLinkedQueue<String>()
        val postReads = AtomicInteger()
        val media = files.joinToString(",") { file ->
            val video = file.endsWith(".mp4")
            val type = if (video) "video" else "image"
            val url = if (video) "https://video.twimg.com/media/$file" else "https://pbs.twimg.com/media/$file?name=orig"
            """{"type":"$type","url":"$url"}"""
        }
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse {
                val path = request.path.orEmpty().substringBefore('?')
                val response = MockResponse()
                return when (path) {
                    "/Twitter/status/42" -> {
                        postReads.incrementAndGet()
                        response.setHeader("Content-Type", "application/json").setBody("""{"media_extended":[$media]}""")
                    }
                    else -> {
                        val file = path.removePrefix("/media/")
                        if (file !in files) return response.setResponseCode(404)
                        val first = file !in downloads
                        downloads.add(file)
                        if (file in refused || (first && file in refusedOnce)) return response.setResponseCode(403)
                        response.setHeader("Content-Type", if (file.endsWith(".mp4")) "video/mp4" else "image/jpeg")
                            .setBody(file.substringBefore('.'))
                    }
                }
            }
        }
        server.start()
        val base = server.url("/")
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            hosts.add(request.url.host)
            val local = request.url.newBuilder().scheme(base.scheme).host(base.host).port(base.port).build()
            chain.proceed(request.newBuilder().url(local).build())
        }.build()
        val cache = Files.createTempDirectory("x-import").toFile()
        try {
            runBlocking {
                LinkResolver.importItems(
                    "https://mobile.x.com/i/web/status/42#cover.jpg", cache, client,
                    onPartial = onPartial, maxPostBytes = limit,
                ) { item ->
                    assertEquals(listOf(item.file), cache.listFiles().orEmpty().toList())
                    save(item)
                }
            }
        } finally {
            try {
                assertEquals(expectedDownloads, downloads.toList())
                assertEquals(1, postReads.get())
                val allowed = setOf("api.vxtwitter.com", "pbs.twimg.com", "video.twimg.com")
                assertEquals(emptySet<String>(), hosts.toSet() - allowed)
                assertTrue(cache.listFiles().orEmpty().isEmpty())
            } finally {
                cache.deleteRecursively()
            }
        }
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class XLinkShareTest {
    @Test
    fun plainTextShareAcceptsASubjectLinkAndStyledText() {
        val share = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, "Look at this")
            putExtra(Intent.EXTRA_SUBJECT, "See https://X.COM/i/web/status/1!")
        }
        assertEquals("https://x.com/i/web/status/1", share.sharedLink())
        share.putExtra(Intent.EXTRA_TEXT, SpannableString("https://twitter.com/a/statuses/2"))
        assertEquals("https://twitter.com/a/statuses/2", share.sharedLink())
    }
}
