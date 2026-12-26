package com.memeget.nativeapp

import android.content.Context
import android.net.Uri
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Divider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.withContext

private fun EnrichmentCounts.needsFolderLink(folders: List<Folder>): Boolean =
    folders.isEmpty() || indexFailed > 0 || total == 0

@Composable
internal fun SettingsScreen(
    store: LibraryStore,
    files: LibraryFiles,
    engine: InferenceEngine,
    knowledge: LocalKnowledge,
    cloud: CloudAssistant,
    coordinator: IndexCoordinator,
    onBack: () -> Unit,
    onSearchTag: (String) -> Unit,
    /** When the automatic folder backup last wrote every linked folder. */
    lastBackupAt: StateFlow<Long>,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    val revision by store.revision.collectAsState()
    val modelProgress by engine.progress.collectAsState()
    val indexProgress by coordinator.progress.collectAsState()
    val importStatus by files.importStatus.collectAsState()

    var folders by remember { mutableStateOf<List<Folder>>(emptyList()) }
    val backupAt by lastBackupAt.collectAsState()
    var errorLogs by remember { mutableStateOf<List<String>>(emptyList()) }
    var counts by remember { mutableStateOf<EnrichmentCounts?>(null) }
    var linking by remember { mutableStateOf(false) }
    var linkMessage by rememberSaveable { mutableStateOf<String?>(null) }
    var heldBackups by remember { mutableStateOf(0) }

    // Persisted toggles
    var visionEnabled by remember { mutableStateOf(false) }
    var audioEnabled by remember { mutableStateOf(false) }
    var visualEnabled by remember { mutableStateOf(false) }
    var backgroundEnabled by remember { mutableStateOf(false) }
    var backgroundOnlyCharging by remember { mutableStateOf(false) }
    var backgroundPauseHot by remember { mutableStateOf(false) }
    var backgroundPauseLowBattery by remember { mutableStateOf(false) }

    // Dialogs state
    var showImportUrlDialog by remember { mutableStateOf(false) }
    var showClearIndexDialog by remember { mutableStateOf(false) }
    var unlinkUri by rememberSaveable { mutableStateOf<String?>(null) }

    var exportCollectionProgress by remember { mutableStateOf<WorkProgress?>(null) }
    var teachingImportUri by remember { mutableStateOf<Uri?>(null) }

    // Activity Result Launchers
    val linkFolderLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            scope.launch {
                linking = true
                linkMessage = null
                try {
                    val folder = files.link(uri)
                    linkMessage = "Linked ${folder.name}. Run pending work to index new files."
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    linkMessage = "Could not finish linking. ${e.message.orEmpty()} Choose the folder again to retry."
                } finally {
                    linking = false
                }
            }
        }
    }

    val importFileLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null && !files.startImport(uri)) {
            Toast.makeText(context, "An import is already running", Toast.LENGTH_SHORT).show()
        }
    }

    // Asks whether to merge or replace once the file is picked, as the original app does.
    val importTeachingLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) teachingImportUri = uri
    }

    val exportCollectionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/zip")
    ) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    files.exportCollection(uri) { p ->
                        exportCollectionProgress = p
                    }
                    Toast.makeText(context, "Collection exported successfully", Toast.LENGTH_SHORT).show()
                } catch (e: Exception) {
                    Toast.makeText(context, "Collection export failed: ${e.message}", Toast.LENGTH_LONG).show()
                } finally {
                    exportCollectionProgress = null
                }
            }
        }
    }

    val exportTeachingLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/json")
    ) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    files.exportTeaching(uri)
                    Toast.makeText(context, "Teachings pack exported", Toast.LENGTH_SHORT).show()
                } catch (e: Exception) {
                    Toast.makeText(context, "Teachings export failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    // Load initial settings and store data
    LaunchedEffect(revision) {
        withContext(Dispatchers.IO) {
            val f = store.folders()
            val errs = store.errors()
            val analysis = store.enrichmentCounts()
            val held = files.heldBackups()

            val vEnabled = store.setting("vision.enabled") == "1"
            val aEnabled = store.setting("audio.enabled") == "1"
            val visEnabled = store.setting("visual.enabled") == "1"
            val bgEnabled = store.setting("background.enabled") == "1"
            val bgCharge = store.setting("background.onlyCharging") == "1"
            // Unset means on for these two, as the coordinator reads them.
            val bgHot = store.setting("background.pauseHot") != "0"
            val bgBattery = store.setting("background.pauseLowBattery") != "0"

            withContext(Dispatchers.Main) {
                folders = f
                errorLogs = errs
                counts = analysis
                heldBackups = held

                visionEnabled = vEnabled
                audioEnabled = aEnabled
                visualEnabled = visEnabled
                backgroundEnabled = bgEnabled
                backgroundOnlyCharging = bgCharge
                backgroundPauseHot = bgHot
                backgroundPauseLowBattery = bgBattery
            }
        }
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(MemegetColors.Background),
    ) {
        // Top Header
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(MemegetColors.Surface)
                .padding(horizontal = 8.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            IconButton(onClick = onBack) {
                Text(
                    "←", color = MemegetColors.TextPrimary, fontSize = 20.sp, fontWeight = FontWeight.Bold,
                    modifier = Modifier.clearAndSetSemantics { contentDescription = "Back to library" },
                )
            }
            Text(
                text = "Settings",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = MemegetColors.TextPrimary,
            )
        }

        // Scrollable settings body
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            SettingsCard {
                Text(
                    text = "Search index",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.TextPrimary,
                    modifier = Modifier.semantics { heading() },
                )
                val library = counts
                Text(
                    text = when {
                        library == null -> "Checking the library…"
                        library.total == 0 -> "No memes in the library yet. Link a folder or import files below."
                        else -> "${library.indexed} of ${library.total} indexed · ${library.waiting} waiting · ${library.indexFailed} failed"
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = MemegetColors.TextSecondary,
                )
                IndexSession(indexProgress, coordinator, library, modelProgress)

                if (library != null && library.indexFailed > 0) {
                    errorLogs.firstOrNull { it.startsWith("[index] ") }?.let { error ->
                        Text(
                            text = "Last logged indexing error: ${error.removePrefix("[index] ")}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MemegetColors.Warning,
                        )
                    }
                    OutlinedButton(
                        // With no IDs the coordinator also requeues failed analyses.
                        onClick = { coordinator.start(untilDone = true) },
                        enabled = !indexProgress.running,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Retry failed indexing and run pending work")
                    }
                }
                if (library != null && library.needsFolderLink(folders)) {
                    if (folders.isNotEmpty() || library.indexFailed > 0) {
                        Text(
                            text = "Missing files? Select the original folder again to restore access, then retry.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MemegetColors.TextSecondary,
                        )
                    }
                    OutlinedButton(
                        onClick = { linkFolderLauncher.launch(null) },
                        enabled = !linking,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Link folder")
                    }
                }
                FolderLinkStatus(linking, linkMessage, announce = true)
            }

            // Standalone Native Install Banner
            SettingsCard {
                Text(
                    text = "Memeget Native Standalone",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.Volt,
                )
                Text(
                    text = "Runs on its own. Existing React Native Memeget installs, their database files and app caches are untouched.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MemegetColors.TextSecondary,
                )
            }

            // Local processing and optional network use
            SettingsCard {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("🛡", fontSize = 16.sp)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = "Core Processing Stays on Device",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        color = MemegetColors.Success,
                    )
                }
                Text(
                    text = "Core embedding, OCR, speech recognition, and search run on this device. Model downloads use the network. Optional cloud assistance sends only the content you explicitly allow.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MemegetColors.TextSecondary,
                )
            }

            ModelsSection(modelProgress, engine.primaryModel)

            // Local ML Features Opt-in Toggles
            SettingsCard {
                Text(
                    text = "On-Device ML Modules",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.TextPrimary,
                )

                ToggleRow(
                    title = "Local AI Captions (VLM)",
                    subtitle = "Describes memes on-device with MiniCPM-V 4.7 1B (about 1.8 GB download on first use).",
                    checked = visionEnabled,
                    onCheckedChange = { checked ->
                        visionEnabled = checked
                        scope.launch { store.setSetting("vision.enabled", if (checked) "1" else "0") }
                    },
                )

                ToggleRow(
                    title = "Audio Transcription (STT)",
                    subtitle = "Transcribes spoken words from video memes on-device using Whisper.",
                    checked = audioEnabled,
                    onCheckedChange = { checked ->
                        audioEnabled = checked
                        scope.launch { store.setSetting("audio.enabled", if (checked) "1" else "0") }
                    },
                )

                ToggleRow(
                    title = "Visual Appearance (DINO)",
                    subtitle = "Dense feature extraction for fine visual similarity search.",
                    checked = visualEnabled,
                    onCheckedChange = { checked ->
                        visualEnabled = checked
                        scope.launch { store.setSetting("visual.enabled", if (checked) "1" else "0") }
                    },
                )
            }

            // Background Throttling & Policy Toggles
            SettingsCard {
                Text(
                    text = "Background Processing & Throttling",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.TextPrimary,
                )

                ToggleRow(
                    title = "Enable Background Processing",
                    subtitle = "Indexes and enriches memes in the background when app is idle.",
                    checked = backgroundEnabled,
                    onCheckedChange = { checked ->
                        backgroundEnabled = checked
                        scope.launch { store.setSetting("background.enabled", if (checked) "1" else "0"); coordinator.schedule() }
                    },
                )

                AnimatedVisibility(visible = backgroundEnabled) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        ToggleRow(
                            title = "Only while charging",
                            subtitle = "Pause background indexing unless connected to power.",
                            checked = backgroundOnlyCharging,
                            onCheckedChange = { checked ->
                                backgroundOnlyCharging = checked
                                scope.launch { store.setSetting("background.onlyCharging", if (checked) "1" else "0"); coordinator.schedule() }
                            },
                        )

                        ToggleRow(
                            title = "Pause when device is warm",
                            subtitle = "Pause indexing until the device cools down.",
                            checked = backgroundPauseHot,
                            onCheckedChange = { checked ->
                                backgroundPauseHot = checked
                                scope.launch { store.setSetting("background.pauseHot", if (checked) "1" else "0"); coordinator.schedule() }
                            },
                        )

                        ToggleRow(
                            title = "Pause on low battery (<20%)",
                            subtitle = "Prevent battery drain when below 20%.",
                            checked = backgroundPauseLowBattery,
                            onCheckedChange = { checked ->
                                backgroundPauseLowBattery = checked
                                scope.launch { store.setSetting("background.pauseLowBattery", if (checked) "1" else "0"); coordinator.schedule() }
                            },
                        )
                    }
                }

                // Coordinator controls
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (backgroundEnabled) {
                        OutlinedButton(
                            onClick = { coordinator.schedule() },
                            modifier = Modifier.weight(1f),
                        ) {
                            Text("Schedule background work", style = MaterialTheme.typography.labelSmall)
                        }
                    }

                    OutlinedButton(
                        onClick = {
                            scope.launch { coordinator.retag() }
                        },
                        enabled = indexProgress.stage != "retag",
                        modifier = Modifier.weight(1f),
                    ) {
                        Text(if (indexProgress.running) "Queue re-tagging" else "Re-tag All", style = MaterialTheme.typography.labelSmall)
                    }
                }
            }

            // Linked Folders Card
            SettingsCard {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "Linked Folders (${folders.size})",
                        modifier = Modifier.weight(1f),
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                        color = MemegetColors.TextPrimary,
                    )
                    Button(
                        onClick = { linkFolderLauncher.launch(null) },
                        enabled = !linking,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MemegetColors.Volt,
                            contentColor = MemegetColors.Background,
                        ),
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                    ) {
                        Text("Link folder", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
                    }
                }

                FolderLinkStatus(linking, linkMessage)
                if (counts == null || folders.isEmpty()) {
                    Text(
                        text = if (counts == null) "Checking folders…" else "No folders linked yet. Choose the folder containing your images and videos.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MemegetColors.TextMuted,
                    )
                } else {
                    folders.forEach { folder ->
                        FolderRow(
                            folder = folder,
                            onRescan = { files.scan(folder).size },
                            onBackup = {
                                scope.launch {
                                    try {
                                        files.backup(folder)
                                        Toast.makeText(context, "Backed up to .memeget-native", Toast.LENGTH_SHORT).show()
                                    } catch (e: Exception) {
                                        Toast.makeText(context, "Backup failed: ${e.message}", Toast.LENGTH_LONG).show()
                                    }
                                }
                            },
                            onRestore = {
                                scope.launch {
                                    try {
                                        val restored = files.restore(folder)
                                        Toast.makeText(context, "Restored $restored items", Toast.LENGTH_SHORT).show()
                                    } catch (e: Exception) {
                                        Toast.makeText(context, "Restore failed: ${e.message}", Toast.LENGTH_LONG).show()
                                    }
                                }
                            },
                            onUnlink = {
                                unlinkUri = folder.uri
                            },
                        )
                    }

                    BackupStatusLine(backupAt, heldBackups)

                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(6.dp))
                            .background(MemegetColors.SurfaceVariant)
                            .padding(8.dp),
                    ) {
                        Text(
                            text = "Restore info: Restores tags, captions, and exemplars from native and legacy .memeget sidecars. SAF permissions, private drafts, and settings are not transferred.",
                            style = MaterialTheme.typography.labelSmall,
                            color = MemegetColors.TextMuted,
                        )
                    }
                }
            }

            counts?.let { EnrichmentSection(store, files, coordinator, indexProgress, it, visionEnabled, audioEnabled) }

            // Data Import & Export Card
            SettingsCard {
                Text(
                    text = "Import & Export",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.TextPrimary,
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    OutlinedButton(
                        onClick = { importFileLauncher.launch(arrayOf("image/*", "video/*", "application/zip")) },
                        enabled = !importStatus.running,
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Import Files/ZIP", style = MaterialTheme.typography.labelSmall)
                    }

                    OutlinedButton(
                        onClick = { showImportUrlDialog = true },
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Import Link", style = MaterialTheme.typography.labelSmall)
                    }
                }

                if (importStatus.id > 0) ImportStatusLine(importStatus)

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    OutlinedButton(
                        onClick = { importTeachingLauncher.launch(arrayOf("application/json")) },
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Import Teachings", style = MaterialTheme.typography.labelSmall)
                    }

                    OutlinedButton(
                        onClick = { exportTeachingLauncher.launch("memeget-teachings.json") },
                        modifier = Modifier.weight(1f),
                    ) {
                        Text("Export Teachings", style = MaterialTheme.typography.labelSmall)
                    }
                }

                OutlinedButton(
                    onClick = { exportCollectionLauncher.launch("memeget-collection.zip") },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Export Full Collection ZIP", style = MaterialTheme.typography.labelSmall)
                }

                ExportDescribedTagsButton(store)

                exportCollectionProgress?.let { progress ->
                    Text(
                        text = "Exporting collection · ${progress.done} saved",
                        style = MaterialTheme.typography.bodySmall,
                        color = MemegetColors.TextSecondary,
                    )
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().semantics { contentDescription = "Exporting collection" },
                        color = MemegetColors.Volt,
                    )
                }
            }

            TaughtConceptsSection(store, coordinator, onSearchTag)

            TeachingPacksSection(store, coordinator)

            // Optional Cloud Escalation
            SettingsCard {
                Text(
                    text = "Cloud Escalation (Optional)",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.Blue,
                )
                Text(
                    text = "Off by default. Cloud escalation requires explicit opt-in and consent. Uploads are strictly budgeted and encrypted.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MemegetColors.TextSecondary,
                )

                // Call the contract-ratified self-contained CloudSettings composable
                CloudSettings(
                    assistant = cloud,
                    onError = { err ->
                        Toast.makeText(context, err, Toast.LENGTH_LONG).show()
                    },
                )
            }

            // Diagnostics & Danger Zone Card
            SettingsCard {
                Text(
                    text = "Diagnostics & Maintenance",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = MemegetColors.TextPrimary,
                )

                if (errorLogs.isNotEmpty()) {
                    Text(
                        text = "Recent errors (latest ${minOf(5, errorLogs.size)}). Clearing this history does not retry failed items.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MemegetColors.Danger,
                    )
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(6.dp))
                            .background(MemegetColors.SurfaceVariant)
                            .padding(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        errorLogs.take(5).forEach { err ->
                            Text(
                                text = err,
                                style = MaterialTheme.typography.labelSmall,
                                color = MemegetColors.Danger,
                            )
                        }
                    }
                    Button(
                        onClick = {
                            scope.launch {
                                store.clearErrors()
                                errorLogs = emptyList()
                                Toast.makeText(context, "Errors cleared", Toast.LENGTH_SHORT).show()
                            }
                        },
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MemegetColors.SurfaceBright,
                            contentColor = MemegetColors.TextPrimary,
                        ),
                    ) {
                        Text("Clear Error Log", style = MaterialTheme.typography.labelSmall)
                    }
                }

                Button(
                    onClick = { showClearIndexDialog = true },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = MemegetColors.Danger,
                        contentColor = MemegetColors.TextPrimary,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Clear Index", fontWeight = FontWeight.Bold)
                }
            }

            AboutSection()

            Spacer(modifier = Modifier.height(20.dp))
        }
    }

    // Import URL Dialog
    if (showImportUrlDialog) {
        ImportUrlDialog(
            onDismiss = { showImportUrlDialog = false },
            onConfirm = { url ->
                showImportUrlDialog = false
                files.startLinkImport(url) { added ->
                    if (added.isNotEmpty()) coordinator.start(added)
                }
            },
        )
    }

    // Unlink Folder Confirmation
    folders.firstOrNull { it.uri == unlinkUri }?.let { folder ->
        ConfirmationDialog(
            title = "Unlink “${folder.name}”?",
            message = "Memeget will stop scanning this folder. Already indexed memes will remain searchable in your library.",
            confirmText = "Unlink",
            isDanger = true,
            onDismiss = { unlinkUri = null },
            onConfirm = {
                unlinkUri = null
                linkMessage = null
                scope.launch {
                    store.removeFolder(folder.uri)
                    folders = store.folders()
                    Toast.makeText(context, "Unlinked ${folder.name}", Toast.LENGTH_SHORT).show()
                }
            },
        )
    }

    teachingImportUri?.let { uri ->
        TeachingImportDialog(uri, files, coordinator) { teachingImportUri = null }
    }

    // Clear Index Confirmation
    if (showClearIndexDialog) {
        ConfirmationDialog(
            title = "Clear Search Index?",
            message = "Clears all indexed memes and vectors. Your linked folders, taught exemplars, and app settings are preserved. You can re-index anytime. Each folder's automatic backup pauses, so it keeps your tags until you tap Restore or Backup on that folder.",
            confirmText = "Clear Index",
            isDanger = true,
            onDismiss = { showClearIndexDialog = false },
            onConfirm = {
                showClearIndexDialog = false
                scope.launch {
                    store.clearIndex()
                    linkMessage = null
                    Toast.makeText(context, "Index cleared", Toast.LENGTH_SHORT).show()
                }
            },
        )
    }
}

/** The latest Settings import: how far it has read while running, then how it ended. */
@Composable
private fun ImportStatusLine(status: ImportStatus) {
    val mib = 1024 * 1024
    if (status.running) {
        val read = status.readBytes / mib
        val text = buildString {
            append("Importing")
            if (status.readBytes > 0) {
                append(" · ").append(read)
                if (status.totalBytes > 0) append(" of ").append(status.totalBytes / mib)
                append(" MB read · ").append(status.saved).append(" saved")
            }
            append(". You can leave this screen.")
        }
        Text(text, style = MaterialTheme.typography.bodySmall, color = MemegetColors.TextMuted)
        if (status.totalBytes > 0 && status.readBytes > 0) {
            LinearProgressIndicator(
                progress = { (status.readBytes.toFloat() / status.totalBytes).coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth().semantics { contentDescription = "Import progress" },
                color = MemegetColors.Volt,
            )
        } else {
            LinearProgressIndicator(
                modifier = Modifier.fillMaxWidth().semantics { contentDescription = "Importing files" },
                color = MemegetColors.Volt,
            )
        }
    } else {
        status.outcome?.let {
            Text(
                it,
                style = MaterialTheme.typography.bodySmall,
                color = if (status.failed) MemegetColors.Danger else MemegetColors.TextMuted,
            )
        }
    }
}

@Composable
internal fun SettingsCard(
    content: @Composable () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(MemegetColors.Surface)
            .border(1.dp, MemegetColors.Border, RoundedCornerShape(12.dp))
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        content()
    }
}

@Composable
private fun ToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .toggleable(value = checked, role = Role.Switch, onValueChange = onCheckedChange)
            .heightIn(min = 48.dp)
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.SemiBold,
                color = MemegetColors.TextPrimary,
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextSecondary,
            )
        }

        Switch(
            checked = checked,
            onCheckedChange = null,
            colors = SwitchDefaults.colors(
                checkedThumbColor = Color.Black,
                checkedTrackColor = MemegetColors.Volt,
                uncheckedThumbColor = MemegetColors.TextMuted,
                uncheckedTrackColor = MemegetColors.SurfaceVariant,
            ),
        )
    }
}

@Composable
private fun FolderLinkStatus(linking: Boolean, message: String?, announce: Boolean = false) {
    if (linking || message != null) {
        Text(
            text = if (linking) "Linking and scanning the folder… Keep Settings open." else message.orEmpty(),
            style = MaterialTheme.typography.bodySmall,
            color = MemegetColors.TextSecondary,
            modifier = if (announce) Modifier.semantics { liveRegion = LiveRegionMode.Polite } else Modifier,
        )
    }
}

@Composable
private fun FolderHeader(folder: Folder, scanning: Boolean, onUnlink: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = folder.name,
            modifier = Modifier.weight(1f),
            style = MaterialTheme.typography.titleSmall,
            fontWeight = FontWeight.Bold,
            color = MemegetColors.TextPrimary,
        )
        TextButton(onClick = onUnlink, enabled = !scanning) {
            Text(
                text = "Unlink",
                style = MaterialTheme.typography.labelSmall,
                color = MemegetColors.Danger,
                modifier = Modifier.clearAndSetSemantics { contentDescription = "Unlink ${folder.name}" },
            )
        }
    }

    Text(
        text = folder.uri,
        style = MaterialTheme.typography.labelSmall,
        color = MemegetColors.TextMuted,
        maxLines = 1,
        overflow = TextOverflow.Ellipsis,
    )
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun FolderRow(
    folder: Folder,
    onRescan: suspend () -> Int,
    onBackup: () -> Unit,
    onRestore: () -> Unit,
    onUnlink: () -> Unit,
) = key(folder.uri) {
    val scope = rememberCoroutineScope()
    var scanning by remember { mutableStateOf(false) }
    var result by rememberSaveable { mutableStateOf<String?>(null) }
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(8.dp))
            .background(MemegetColors.SurfaceVariant)
            .padding(10.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        FolderHeader(folder, scanning, onUnlink)

        if (scanning || result != null) {
            Text(
                text = if (scanning) "Scanning ${folder.name}… Keep Settings open." else result.orEmpty(),
                style = MaterialTheme.typography.bodySmall,
                color = MemegetColors.TextSecondary,
                modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
            )
        }

        FlowRow(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            OutlinedButton(
                onClick = {
                    scope.launch {
                        scanning = true
                        result = null
                        try {
                            val added = onRescan()
                            result = if (added == 0) {
                                "No new files found. If files are missing, use Link folder and select this folder again."
                            } else {
                                "Added $added to the queue. Run pending work under Search index."
                            }
                        } catch (e: CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            result = "Scan failed. ${e.message.orEmpty()} Try Rescan or select this folder again with Link folder."
                        } finally {
                            scanning = false
                        }
                    }
                },
                enabled = !scanning,
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
            ) {
                Text(
                    "Rescan", style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.clearAndSetSemantics { contentDescription = "Rescan ${folder.name}" },
                )
            }
            OutlinedButton(
                onClick = onBackup,
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
            ) {
                Text(
                    "Backup", style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.clearAndSetSemantics { contentDescription = "Back up ${folder.name}" },
                )
            }
            OutlinedButton(
                onClick = onRestore,
                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
            ) {
                Text(
                    "Restore", style = MaterialTheme.typography.labelSmall,
                    modifier = Modifier.clearAndSetSemantics { contentDescription = "Restore ${folder.name}" },
                )
            }
        }
    }
}
