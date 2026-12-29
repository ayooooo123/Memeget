package com.memeget.nativeapp.storage

import com.memeget.nativeapp.storage.ubit.UbitDownloader
import com.memeget.nativeapp.storage.ubit.UbitExtractors
import com.memeget.nativeapp.storage.ubit.UbitFormatSelector
import com.memeget.nativeapp.storage.ubit.UbitHttpClient
import com.memeget.nativeapp.storage.ubit.UbitMediaInfo
import com.memeget.nativeapp.storage.ubit.UbitStreamProto
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.TimeUnit
import java.util.regex.Pattern

private const val MAX_DOWNLOAD_BYTES = 350L * 1024 * 1024 // 350 MiB safety cap

private class DownloadBudget(private var remaining: Long = MAX_DOWNLOAD_BYTES) {
    fun requireAvailable() {
        if (remaining <= 0L) throw IOException("Media download limit reached.")
    }

    fun consume(bytes: Int) {
        remaining -= bytes
        if (remaining < 0L) throw IOException("Media download exceeded maximum limit.")
    }
}

internal object LinkResolver {

    const val BROWSER_UA =
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

    private const val X_HOST = """(?:(?:www|mobile)\.)?(?:x|twitter|vxtwitter|fxtwitter|fixupx)\.com"""
    private val xHost = Regex(X_HOST)
    private val tweetPath = Regex("""^/(?:i/web|[^/]+)/status(?:es)?/([0-9]+)(?:/|$)""", RegexOption.IGNORE_CASE)
    val URL_RE = Pattern.compile(
        """https?://[^\s"'<>]+|(?:^|[\s(\[])($X_HOST/[^\s"'<>]+)""", Pattern.CASE_INSENSITIVE
    )
    val MEDIA_EXT_RE = Pattern.compile(
        """\.(mp4|m4v|mov|webm|gif|jpe?g|png|webp|bmp)(?:[?#]|$)""",
        Pattern.CASE_INSENSITIVE
    )

    data class MediaRef(
        val url: String,
        val mimeType: String? = null,
        val fileName: String? = null,
        val ubitInfo: UbitMediaInfo? = null,
    )

    data class DownloadedMedia(
        val file: File,
        val fileName: String,
        val mimeType: String,
        val sha256: String
    )

    val defaultClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .build()
    }

    fun extractUrl(vararg candidates: String?): String? {
        for (c in candidates) {
            if (c.isNullOrBlank()) continue
            val m = URL_RE.matcher(c)
            while (m.find()) {
                sanitizeUrl(m.group(1) ?: m.group().orEmpty())?.let { return it }
            }
        }
        return null
    }

    private fun parseUrl(rawUrl: String): HttpUrl? {
        val trimmed = rawUrl.trim().trimEnd(')', ']', '}', '.', ',', '!', '?', ';', ':', '”', '’', '…')
        trimmed.toHttpUrlOrNull()?.let { return it }
        // Only accept scheme-less links when they are actually X posts.
        return "https://$trimmed".toHttpUrlOrNull()?.takeIf { tweetId(it) != null }
    }

    fun sanitizeUrl(rawUrl: String): String? = parseUrl(rawUrl)?.toString()

    fun decodeEntities(s: String): String {
        return s
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace(Regex("&#0*39;"), "'")
            .replace(Regex("&#x2F;", RegexOption.IGNORE_CASE), "/")
            .replace(Regex("&#0*47;"), "/")
    }

    fun absolutize(url: String, base: String): String {
        val trimmed = url.trim()
        if (trimmed.startsWith("http://", ignoreCase = true) || trimmed.startsWith("https://", ignoreCase = true)) {
            return trimmed
        }
        if (trimmed.startsWith("//")) {
            return "https:$trimmed"
        }
        val baseUrl = base.toHttpUrlOrNull() ?: return trimmed
        return baseUrl.resolve(trimmed)?.toString() ?: trimmed
    }

    fun metaContent(html: String, vararg names: String): String? {
        for (name in names) {
            val esc = Pattern.quote(name)
            val after = Pattern.compile(
                """<meta[^>]+(?:property|name)=["']$esc["'][^>]+content=["']([^"']+)["']""",
                Pattern.CASE_INSENSITIVE
            )
            val before = Pattern.compile(
                """<meta[^>]+content=["']([^"']+)["'][^>]+(?:property|name)=["']$esc["']""",
                Pattern.CASE_INSENSITIVE
            )
            var m = after.matcher(html)
            if (m.find()) return decodeEntities(m.group(1).orEmpty())
            m = before.matcher(html)
            if (m.find()) return decodeEntities(m.group(1).orEmpty())
        }
        return null
    }

    private fun isShortlink(url: String): Boolean {
        return Pattern.compile(
            """https?://(?:t\.co|vm\.tiktok\.com|vt\.tiktok\.com|redd\.it|dai\.ly|b23\.tv|pin\.it|xhslink\.com|fb\.watch|on\.soundcloud\.com)/""",
            Pattern.CASE_INSENSITIVE
        ).matcher(url).lookingAt()
    }

    // Peels redirect wrappers off shortlinks (falling back to GET when CDNs block HEAD) before picking a site extractor.
    private fun unwrapShortlink(url: String, client: OkHttpClient): String {
        return try {
            val noRedirect = client.newBuilder().followRedirects(false).followSslRedirects(false).build()
            var current = url
            for (hop in 0 until 6) {
                if (!isShortlink(current) && hop > 0) break
                val headReq = Request.Builder().url(current).header("User-Agent", BROWSER_UA).head().build()
                var nextLoc = noRedirect.newCall(headReq).execute().use { resp ->
                    if (resp.code in 300..399) resp.header("Location")?.let { absolutize(it, current) } else null
                }
                if (nextLoc == null) {
                    val getReq = Request.Builder().url(current).header("User-Agent", BROWSER_UA).get().build()
                    nextLoc = noRedirect.newCall(getReq).execute().use { resp ->
                        if (resp.code in 300..399) resp.header("Location")?.let { absolutize(it, current) } else null
                    }
                }
                if (nextLoc.isNullOrBlank() || nextLoc == current) break
                current = nextLoc
            }
            current
        } catch (_: Exception) {
            url
        }
    }

    private fun isTenor(url: String): Boolean {
        return Pattern.compile("""https?://(?:[\w-]+\.)*tenor\.com/""", Pattern.CASE_INSENSITIVE).matcher(url).find()
    }

    private fun isMemedepot(url: String): Boolean {
        return Pattern.compile("""https?://(?:[\w-]+\.)*memedepot\.com/""", Pattern.CASE_INSENSITIVE).matcher(url).find()
    }

    fun tweetId(url: String): String? = parseUrl(url)?.let { tweetId(it) }

    private fun tweetId(url: HttpUrl): String? {
        if (!xHost.matches(url.host)) return null
        return tweetPath.find(url.encodedPath)?.groupValues?.get(1)
    }

    private fun fetchText(url: String, client: OkHttpClient): String {
        val req = Request.Builder()
            .url(url)
            .header("User-Agent", BROWSER_UA)
            .header("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
            .build()
        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                throw IOException("Couldn't open that link (HTTP ${resp.code}).")
            }
            return resp.body?.string() ?: throw IOException("Empty response from $url")
        }
    }

    private fun embeddedMedia(html: String, base: String): MediaRef? {
        val tagPattern = Pattern.compile("""<(?:video|source)\b[^>]*\bsrc=["']([^"']+)["']""", Pattern.CASE_INSENSITIVE)
        val tagMatcher = tagPattern.matcher(html)
        if (tagMatcher.find()) {
            val src = tagMatcher.group(1).orEmpty()
            if (MEDIA_EXT_RE.matcher(src).find()) {
                return MediaRef(url = absolutize(decodeEntities(src), base))
            }
        }

        val directPattern = Pattern.compile(
            """https?://[^\s"'<>\\]+\.(?:mp4|m4v|webm|gif|jpe?g|png|webp)(?:[?#][^\s"'<>\\]*)?""",
            Pattern.CASE_INSENSITIVE
        )
        val directMatcher = directPattern.matcher(html)
        if (directMatcher.find()) {
            return MediaRef(url = decodeEntities(directMatcher.group(0).orEmpty()))
        }
        return null
    }

    private fun resolveGeneric(url: String, client: OkHttpClient): MediaRef {
        val html = fetchText(url, client)
        val video = metaContent(
            html,
            "og:video:secure_url",
            "og:video:url",
            "og:video",
            "twitter:player:stream"
        )
        if (!video.isNullOrBlank()) {
            return MediaRef(
                url = absolutize(video, url),
                mimeType = metaContent(html, "og:video:type")
            )
        }

        val image = metaContent(
            html,
            "og:image:secure_url",
            "og:image",
            "twitter:image",
            "twitter:image:src"
        )
        if (!image.isNullOrBlank()) {
            return MediaRef(
                url = absolutize(image, url),
                mimeType = metaContent(html, "og:image:type")
            )
        }

        val embedded = embeddedMedia(html, url)
        if (embedded != null) return embedded

        throw IOException("No image or video found at that link.")
    }

    private fun slugFromUrl(url: String): String {
        return try {
            val path = url.toHttpUrlOrNull()?.encodedPath ?: ""
            val parts = path.split("/").filter { it.isNotBlank() }
            if (parts.isNotEmpty()) parts.last() else "meme"
        } catch (_: Exception) {
            "meme"
        }
    }

    private fun resolveMemedepot(url: String, client: OkHttpClient): MediaRef {
        val ref = resolveGeneric(url, client)
        val slug = slugFromUrl(url)
        return ref.copy(fileName = ref.fileName ?: "memedepot_$slug")
    }

    private fun resolveImgflip(url: String, client: OkHttpClient): MediaRef {
        val path = url.toHttpUrlOrNull()?.encodedPath.orEmpty()
        val template = Regex("""^/(?:memegenerator|memetemplate)/(\d+)(?:/|$)""", RegexOption.IGNORE_CASE)
            .find(path) ?: return resolveGeneric(url, client)
        val id = template.groupValues[1]
        val page = if (path.startsWith("/memetemplate/", ignoreCase = true)) url
            else "https://imgflip.com/memetemplate/$id"
        val html = fetchText(page, client)
        // The template page marks its full-size image; generator pages only
        // contain a thumbnail among unrelated icons and trending memes.
        val tag = Regex("""<img\b[^>]*\s+id=["']mtm-img["'][^>]*>""", RegexOption.IGNORE_CASE)
            .find(html)?.value
        val src = tag?.let {
            Regex("""\s+src=["']([^"']+)["']""", RegexOption.IGNORE_CASE).find(it)?.groupValues?.get(1)
        }
        if (src.isNullOrBlank() || !MEDIA_EXT_RE.matcher(src).find()) {
            throw IOException("No template image found at that Imgflip link.")
        }
        return MediaRef(url = absolutize(decodeEntities(src), page), fileName = "imgflip_$id")
    }

    // Routes Imgflip blank templates, Memedepot, Tenor, and raw static media directly, then hands every video/social
    // platform over to uBit's 35-site extractor + HLS/DASH/MP4 muxer.
    fun resolveMediaRef(
        rawUrl: String,
        client: OkHttpClient = defaultClient,
        onProgress: ((Long, Long, String) -> Unit)? = null,
    ): MediaRef {
        onProgress?.invoke(0L, -1L, "Resolving link…")
        val original = parseUrl(rawUrl) ?: throw IOException("Invalid web link: $rawUrl")
        val parsed = if (isShortlink(original.toString())) {
            unwrapShortlink(original.toString(), client).toHttpUrlOrNull() ?: throw IOException("Invalid link redirect.")
        } else original
        val url = parsed.toString()
        return when {
            tweetId(parsed) != null -> resolveWithUbit(url, client)
            Pattern.compile("""https?://(?:www\.)?imgflip\.com/""", Pattern.CASE_INSENSITIVE).matcher(url).find() ->
                resolveImgflip(url, client)
            isTenor(url) -> resolveGeneric(url, client)
            isMemedepot(url) -> resolveMemedepot(url, client)
            MEDIA_EXT_RE.matcher(url).find() -> MediaRef(url = url)
            else -> resolveWithUbit(url, client)
        }
    }

    private fun resolveWithUbit(url: String, client: OkHttpClient): MediaRef {
        val ubitClient = UbitHttpClient(okHttp = client)
        val info = UbitExtractors.extract(url, ubitClient)
        val cookies = ubitClient.snapshotCookies()
        return mediaRef(if (cookies.isEmpty()) info else info.copy(sessionCookies = cookies))
    }

    private fun mediaRef(info: UbitMediaInfo): MediaRef {
        if (info.isDrm && info.formats.isEmpty()) {
            throw IOException("This media is protected by DRM and can't be downloaded.")
        }
        if (info.isLive || (info.formats.isNotEmpty() && info.formats.all { it.isLive })) {
            throw IOException("Live streams can't be saved as memes; share a clip or finished video link instead.")
        }
        if (info.formats.isEmpty() && !info.imageFallbackUrl.isNullOrBlank()) {
            return MediaRef(
                url = info.imageFallbackUrl,
                mimeType = info.imageFallbackMime,
                fileName = info.preferredFileStem,
                ubitInfo = info,
            )
        }
        val selected = UbitFormatSelector.select(
            info.formats.filterNot { it.isLive }.ifEmpty { info.formats },
            maxHeight = 1080,
            preferCompatible = true,
        )
        val primaryMime = when (selected.primary.ext.lowercase(Locale.ROOT)) {
            "webm" -> "video/webm"
            "m4a" -> "audio/mp4"
            "mp3" -> "audio/mpeg"
            else -> "video/mp4"
        }
        return MediaRef(
            url = selected.primary.url,
            mimeType = primaryMime,
            fileName = info.preferredFileStem,
            ubitInfo = info,
        )
    }

    fun downloadUrl(
        rawUrl: String,
        cacheDir: File,
        client: OkHttpClient = defaultClient,
        onProgress: ((downloadedBytes: Long, totalBytes: Long, stage: String) -> Unit)? = null,
    ): DownloadedMedia {
        return download(resolveMediaRef(rawUrl, client, onProgress), cacheDir, client, onProgress)
    }

    /**
     * Resolve once, then release each temporary file before starting the next item. A failure of any kind in one item
     * must not stop the others.
     */
    @Suppress("TooGenericExceptionCaught")
    suspend fun importItems(
        rawUrl: String,
        cacheDir: File,
        client: OkHttpClient = defaultClient,
        onProgress: ((Long, Long, String) -> Unit)? = null,
        onPartial: (String) -> Unit,
        maxPostBytes: Long = MAX_DOWNLOAD_BYTES,
        save: suspend (DownloadedMedia) -> Long,
    ): List<Long> {
        val first = resolveMediaRef(rawUrl, client, onProgress)
        val rest = first.ubitInfo?.moreItems.orEmpty()
        val total = 1 + rest.size
        val budget = DownloadBudget(minOf(maxPostBytes, MAX_DOWNLOAD_BYTES))
        val ids = ArrayList<Long>(total)
        var firstFailure: Exception? = null
        for (index in 0 until total) {
            currentCoroutineContext().ensureActive()
            try {
                val ref = if (index == 0) first else mediaRef(rest[index - 1])
                val downloaded = downloadWithBudget(ref, cacheDir, client, onProgress, budget)
                try {
                    ids.add(save(downloaded))
                } finally {
                    downloaded.file.delete()
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                // The save callback can fail with I/O, provider or database exceptions. Keep later items independent.
                if (firstFailure == null) firstFailure = failure
            }
        }
        firstFailure?.let { failure ->
            if (ids.isEmpty()) throw failure
            onPartial("Saved ${ids.size} of $total items. ${failure.message.orEmpty()}".trimEnd())
        }
        return ids
    }

    fun download(
        ref: MediaRef,
        cacheDir: File,
        client: OkHttpClient = defaultClient,
        onProgress: ((downloadedBytes: Long, totalBytes: Long, stage: String) -> Unit)? = null,
    ): DownloadedMedia = downloadWithBudget(ref, cacheDir, client, onProgress, DownloadBudget())

    private fun downloadWithBudget(
        ref: MediaRef,
        cacheDir: File,
        client: OkHttpClient,
        onProgress: ((Long, Long, String) -> Unit)?,
        budget: DownloadBudget,
    ): DownloadedMedia {
        budget.requireAvailable()
        cacheDir.mkdirs()
        val info = ref.ubitInfo
        val isXPost = info != null && tweetId(info.webpageUrl) != null
        // Refreshing a refused X stream by post URL would select item one again.
        val directPost = isXPost && info != null && info.formats.all { it.proto == UbitStreamProto.HTTP }
        if (info != null && info.formats.isNotEmpty() && !directPost) {
            return UbitDownloader.download(
                rawUrl = info.webpageUrl,
                cacheDir = cacheDir,
                okHttp = client,
                preExtracted = info,
                onProgress = onProgress,
            )
        }
        val slug = Math.abs(ref.url.hashCode()) % 1_000_000_000
        val req = Request.Builder()
            .url(ref.url)
            .header("User-Agent", if (isXPost) "MemeGet/1.0 (Android)" else BROWSER_UA)
            .build()

        return client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) throw IOException("Download failed (HTTP ${resp.code}).")
            val contentType = resp.header("Content-Type")?.substringBefore(';')?.trim()
            if (isXPost && contentType.equals("text/html", ignoreCase = true)) {
                throw IOException("X returned a web page instead of the requested media.")
            }
            val mimeType = contentType?.takeIf { it.startsWith("image/") || it.startsWith("video/") }
                ?: ref.mimeType ?: MediaIoUtils.mimeForName(ref.url)
            saveDownload(resp, ref, cacheDir, mimeType, slug, onProgress, budget)
        }
    }
}

private fun saveDownload(
    resp: Response,
    ref: LinkResolver.MediaRef,
    cacheDir: File,
    mimeType: String,
    slug: Int,
    onProgress: ((Long, Long, String) -> Unit)?,
    budget: DownloadBudget,
): LinkResolver.DownloadedMedia {
    val ext = MediaIoUtils.extForMime(mimeType)

    val body = resp.body ?: throw IOException("Download body is empty")
    val expectedLen = body.contentLength()
    val md = MessageDigest.getInstance("SHA-256")

    val base = (ref.fileName ?: "shared_$slug").replace(Regex("[^a-zA-Z0-9._-]"), "_")
    val finalFileName = if (base.lowercase(Locale.ROOT).endsWith(".$ext")) base else "$base.$ext"
    val tempFile = File.createTempFile("link_dl_", ".$ext", cacheDir)
    var completed = false
    try {
        val input = body.byteStream()
        val totalBytes = FileOutputStream(tempFile).use { output ->
            copyCapped(input, output, md, budget) { onProgress?.invoke(it, expectedLen, "Downloading media…") }
        }
        if (totalBytes == 0L) throw IOException("Downloaded media was empty.")
        val digestHex = md.digest().joinToString("") { "%02x".format(it) }
        val media = LinkResolver.DownloadedMedia(tempFile, finalFileName, mimeType, digestHex)
        completed = true
        return media
    } finally {
        if (!completed) tempFile.delete()
    }
}

/** Copies [input] to [output], hashing it, and stops above [MAX_DOWNLOAD_BYTES]. Returns the size. */
private fun copyCapped(
    input: InputStream,
    output: OutputStream,
    digest: MessageDigest,
    budget: DownloadBudget,
    onBytes: (Long) -> Unit,
): Long {
    var totalBytes = 0L
    val buffer = ByteArray(32768)
    var read: Int
    while (input.read(buffer).also { read = it } != -1) {
        totalBytes += read
        budget.consume(read)
        digest.update(buffer, 0, read)
        output.write(buffer, 0, read)
        onBytes(totalBytes)
    }
    return totalBytes
}
