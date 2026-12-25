package com.memeget.nativeapp

import android.app.Application
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.content.pm.PermissionInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

/**
 * Verifies the merged AndroidManifest renames androidx.core's legacy signature permission so a
 * retired signing key with `permission=false` in a v3 lineage cannot inherit signature permissions.
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], application = Application::class)
class ManifestPermissionRenameTest {

    @Test
    fun mergedManifestRemovesLegacyDynamicReceiverPermissionAndDeclaresRenamedV2SignaturePermission() {
        val context = RuntimeEnvironment.getApplication()
        val pkg = context.packageName
        val legacyPerm = "$pkg.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION"
        val renamedPerm = "$pkg.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION_V2"

        @Suppress("DEPRECATION")
        val pkgInfo = context.packageManager.getPackageInfo(pkg, PackageManager.GET_PERMISSIONS)

        val declared = pkgInfo.permissions?.associateBy { it.name }.orEmpty()
        val requested = pkgInfo.requestedPermissions?.toSet().orEmpty()

        assertFalse(
            "Legacy permission $legacyPerm must NOT be declared in merged manifest",
            legacyPerm in declared,
        )
        assertFalse(
            "Legacy permission $legacyPerm must NOT be requested in merged manifest",
            legacyPerm in requested,
        )

        val v2 = declared[renamedPerm]
        assertNotNull("Renamed permission $renamedPerm must be declared in merged manifest", v2)
        assertEquals(
            "Renamed permission $renamedPerm must stay protectionLevel=signature",
            PermissionInfo.PROTECTION_SIGNATURE,
            v2!!.protection,
        )
        assertTrue(
            "Renamed permission $renamedPerm must be requested in merged manifest",
            renamedPerm in requested,
        )
        assertEquals(
            "android:allowBackup must remain false",
            0,
            context.applicationInfo.flags and ApplicationInfo.FLAG_ALLOW_BACKUP,
        )
    }
}
