package com.memeget.nativeapp.storage

import com.memeget.nativeapp.storage.ubit.UbitExtractors
import com.memeget.nativeapp.storage.ubit.UbitFormatSelector
import com.memeget.nativeapp.storage.ubit.UbitHttpClient
import com.memeget.nativeapp.storage.ubit.UbitMediaInfo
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
import java.io.IOException
import java.net.SocketTimeoutException

class XExtractorTest {
    private val id = "1844000000000000000"
    private val vxUrl = "https://api.vxtwitter.com/Twitter/status/$id"

    private fun json(body: String) = MockResponse().setHeader("Content-Type", "application/json").setBody(body)

    private fun extract(
        vx: MockResponse?,
        post: String = "https://x.com/poster/status/$id",
    ): UbitMediaInfo = MockWebServer().use { server ->
        server.dispatcher = object : Dispatcher() {
            override fun dispatch(request: RecordedRequest): MockResponse = when (request.path) {
                "/Twitter/status/$id" -> vx
                else -> null
            } ?: MockResponse().setResponseCode(500)
        }
        server.start()
        val urls = mutableListOf<String>()
        val http = OkHttpClient.Builder().addInterceptor { chain ->
            val request = chain.request()
            urls.add(request.url.toString())
            if (vx == null && request.url.toString() == vxUrl) throw SocketTimeoutException()
            val local = server.url(request.url.encodedPath)
            chain.proceed(request.newBuilder().url(local).build())
        }.build()
        val cookies = mapOf("session" to "not-for-the-api")
        val client = UbitHttpClient(http, initialCookies = mapOf("vxtwitter.com" to cookies))
        try {
            UbitExtractors.extract(post, client)
        } finally {
            // Also on failure: one request to one service, and no other service learns the post id.
            assertEquals(listOf(vxUrl), urls)
            repeat(server.requestCount) {
                val request = server.takeRequest()
                val agent = request.getHeader("User-Agent").orEmpty()
                assertTrue(agent, agent.matches(Regex("""MemeGet/\S+ \(Android\)""")))
                assertNull(request.getHeader("Cookie"))
                assertNull(request.getHeader("Referer"))
                assertNull(request.getHeader("Origin"))
            }
        }
    }

    @Test
    fun singlePhotoUsesOnlyVxTwitter() {
        val item = extract(json("""{"text":"hello","user_screen_name":"poster","media_extended":[
            {"type":"image","url":"https://pbs.twimg.com/media/a.jpg"}]}"""))
        assertEquals("https://pbs.twimg.com/media/a.jpg", item.imageFallbackUrl)
        assertEquals("poster", item.author)
        assertEquals("tweet_$id", item.preferredFileStem)
        assertTrue(item.formats.isEmpty())
        assertTrue(item.moreItems.isEmpty())
    }

    @Test
    fun twitterLinkKeepsTheOriginalPhotoQuery() {
        val url = "https://pbs.twimg.com/media/b.jpg?name=orig"
        val item = extract(
            json("""{"media_extended":[{"type":"image","url":"$url"}]}"""),
            post = "https://twitter.com/poster/status/$id",
        )
        assertEquals(url, item.imageFallbackUrl)
    }

    @Test
    fun fourPhotosHaveOrderedIndependentNames() {
        val urls = (1..4).map { "https://pbs.twimg.com/media/$it.jpg" }
        val photos = urls.joinToString { """{"type":"image","url":"$it"}""" }
        val first = extract(json("""{"media_extended":[$photos]}"""))
        val items = listOf(first) + first.moreItems
        val ids = listOf(id, "${id}_2", "${id}_3", "${id}_4")
        assertEquals(urls, items.map { it.imageFallbackUrl })
        assertEquals(ids, items.map { it.id })
        assertEquals(ids.map { "tweet_$it" }, items.map { it.preferredFileStem })
        assertTrue(first.moreItems.all { it.moreItems.isEmpty() })
    }

    @Test
    fun photoBeforeVideoStaysFirst() {
        val first = extract(json("""{"media_extended":[
            {"type":"image","url":"https://pbs.twimg.com/media/a.jpg"},
            {"type":"video","url":"https://video.twimg.com/b.mp4","duration_millis":1500,
             "size":{"width":640,"height":360},"thumbnail_url":"https://pbs.twimg.com/b.jpg"}]}"""))
        assertEquals("https://pbs.twimg.com/media/a.jpg", first.imageFallbackUrl)
        assertTrue(first.formats.isEmpty())
        val clip = first.moreItems.single()
        assertNull(clip.imageFallbackUrl)
        assertEquals("https://video.twimg.com/b.mp4", clip.formats.single().url)
        assertEquals(360, clip.formats.single().height)
        assertEquals(1.5, requireNotNull(clip.duration), 0.0)
        assertEquals("https://pbs.twimg.com/b.jpg", clip.thumbnail)
    }

    @Test
    fun twoVideosHaveSeparateQualityChoices() {
        val first = extract(
            json("""{"text":"clips","media_extended":[
                {"type":"video","url":"https://video.twimg.com/a.mp4","variants":[
                    {"content_type":"application/x-mpegURL","url":"https://video.twimg.com/a.m3u8"},
                    {"content_type":"video/mp4","bitrate":100,"url":"https://video.twimg.com/a-low.mp4"},
                    {"content_type":"video/mp4","bitrate":900,"url":"https://video.twimg.com/a-high.mp4"}]},
                {"type":"video","duration_millis":3500,"variants":[
                    {"content_type":"video/mp4","bitrate":700,"url":"https://video.twimg.com/b-high.mp4"},
                    {"content_type":"video/mp4","bitrate":200,"url":"https://video.twimg.com/b-low.mp4"}]}
            ]}"""),
        )
        val second = first.moreItems.single()
        assertEquals(2, first.formats.size)
        assertEquals(2, second.formats.size)
        assertEquals("https://video.twimg.com/a-high.mp4", UbitFormatSelector.select(first.formats).primary.url)
        assertEquals("https://video.twimg.com/b-high.mp4", UbitFormatSelector.select(second.formats).primary.url)
        assertEquals(3.5, requireNotNull(second.duration), 0.0)
    }

    @Test
    fun gifIsAVideo() {
        val item = extract(json("""{"media_extended":[{"type":"gif","url":"https://video.twimg.com/loop.mp4"}]}"""))
        assertNull(item.imageFallbackUrl)
        assertEquals("https://video.twimg.com/loop.mp4", item.formats.single().url)
    }

    @Test
    fun timeoutReportsANetworkErrorAndRetryAdvice() {
        val message = assertThrows(IOException::class.java) { extract(null) }.message.orEmpty()
        assertTrue(message, message.contains("network error") && message.contains("Try again later"))
    }

    @Test
    fun textPostHasNoMedia() {
        val error = assertThrows(IOException::class.java) {
            extract(json("""{"text":"hello","media_extended":[]}"""))
        }
        assertTrue(error.message.orEmpty().contains("no image or video"))
    }

    @Test
    fun htmlOrNotFoundReportsMissingOrRestrictedPost() {
        for (vx in listOf(
            MockResponse().setHeader("Content-Type", "text/html").setBody("<html>Missing</html>"),
            MockResponse().setResponseCode(404),
        )) {
            val error = assertThrows(IOException::class.java) { extract(vx) }
            assertTrue(error.message.orEmpty().contains("does not exist or is private or restricted"))
        }
    }

    @Test
    fun emptyReplyDoesNotImplyATextPost() {
        val error = assertThrows(IOException::class.java) { extract(json("{}")) }
        assertTrue(error.message.orEmpty().contains("private or restricted"))
    }

    @Test
    fun serviceFailuresIncludeStatusAndRetryAdvice() {
        for (code in listOf(403, 500)) {
            val error = assertThrows(IOException::class.java) {
                extract(MockResponse().setResponseCode(code))
            }
            val message = error.message.orEmpty()
            assertTrue(message.contains("X links cannot be read right now"))
            assertTrue(message.contains("HTTP $code"))
            assertTrue(message.contains("Try again later"))
        }
    }
}
