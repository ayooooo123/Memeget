package com.memeget.nativeapp.storage

import android.app.Application
import android.content.Intent
import android.net.Uri
import android.os.Looper
import com.memeget.nativeapp.LibraryFiles
import com.memeget.nativeapp.SqliteLibraryStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class ShareRenderedFileTest {

    @Test
    fun shareRenderedFileStagesBytesPrunesStaleFilesAndLaunchesShareChooser() {
        val context = RuntimeEnvironment.getApplication()
        val store = SqliteLibraryStore(context)
        val files = LibraryFiles(context, store)

        val shareDir = File(context.cacheDir, "share").apply {
            mkdirs()
            listFiles()?.forEach { it.delete() }
        }
        val stale = File(shareDir, "remix_old_stale.png").apply {
            writeBytes(byteArrayOf(1, 2, 3))
            setLastModified(System.currentTimeMillis() - 60L * 60L * 1000L)
        }

        val rendered = File(context.cacheDir, "temp_render_output.png").apply {
            writeBytes("PNG_RENDERED_BYTES_12345".toByteArray())
        }

        val done = CountDownLatch(1)
        val deferred = CoroutineScope(Dispatchers.Default).async {
            files.shareRenderedFile(
                context = context,
                renderedFile = rendered,
                displayName = "my caption?.png",
                mimeType = "image/png",
            )
        }
        deferred.invokeOnCompletion { done.countDown() }
        val deadline = System.currentTimeMillis() + 10_000L
        while (!done.await(15, TimeUnit.MILLISECONDS)) {
            shadowOf(Looper.getMainLooper()).idle()
            if (System.currentTimeMillis() > deadline) {
                deferred.cancel()
                throw AssertionError("Timed out waiting for shareRenderedFile")
            }
        }
        runBlocking { deferred.await() }

        // Caller can delete temporary render immediately after shareRenderedFile stages a copy.
        assertTrue(rendered.delete())

        assertFalse("Stale cached share file must be pruned", stale.exists())
        val stagedFiles = shareDir.listFiles().orEmpty()
        assertEquals(1, stagedFiles.size)
        val staged = stagedFiles.first()
        assertTrue("Expected sanitized filename, got ${staged.name}", staged.name.endsWith("_my_caption_.png"))
        assertArrayEquals("PNG_RENDERED_BYTES_12345".toByteArray(), staged.readBytes())

        val launched = shadowOf(context).nextStartedActivity
        assertNotNull("Chooser activity must be started", launched)
        assertEquals(Intent.ACTION_CHOOSER, launched.action)
        assertTrue((launched.flags and Intent.FLAG_ACTIVITY_NEW_TASK) != 0)

        @Suppress("DEPRECATION")
        val target = launched.getParcelableExtra<Intent>(Intent.EXTRA_INTENT)
        assertNotNull("Chooser must wrap ACTION_SEND intent", target)
        assertEquals(Intent.ACTION_SEND, target!!.action)
        assertEquals("image/png", target.type)
        assertTrue((target.flags and Intent.FLAG_GRANT_READ_URI_PERMISSION) != 0)

        @Suppress("DEPRECATION")
        val streamUri = target.getParcelableExtra<Uri>(Intent.EXTRA_STREAM)
        assertNotNull("ACTION_SEND must carry FileProvider EXTRA_STREAM URI", streamUri)
        assertEquals("${context.packageName}.files", streamUri!!.authority)
    }
}
