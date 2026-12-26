package com.memeget.nativeapp

import android.util.Log
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.compositionLocalOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.layout.layout
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.semantics.isTraversalGroup
import androidx.compose.ui.semantics.paneTitle
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import com.memeget.nativeapp.editor.RemixStudio

internal enum class AppTab {
    Library,
    Settings,
}

// The browser stays composed behind Settings, but its zoom Back handler must not run there.
internal val LocalLibraryActive = compositionLocalOf { true }

@Composable
private fun LibraryPane(active: Boolean, content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalLibraryActive provides active) {
        Box(modifier = Modifier.fillMaxSize().placedOnlyWhen(active)) { content() }
    }
}

private fun pendingMemeId(id: Long?, meme: Meme?, incomingSearchQuery: String?): Long? =
    if (id != null && meme == null && incomingSearchQuery.isNullOrBlank()) id else null

/** Any lookup failure ends in [onMissing]: the person gets a message, and the app stays open. */
@Suppress("TooGenericExceptionCaught")
private suspend fun restoreMeme(
    store: LibraryStore,
    id: Long,
    currentId: () -> Long?,
    onMissing: () -> Unit,
    onRestored: (Meme) -> Unit,
) {
    val restored = try {
        store.meme(id)
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (failure: Exception) {
        Log.w("MemegetApp", "Could not restore meme from the library", failure)
        null
    }
    if (currentId() != id) return
    if (restored == null) onMissing() else onRestored(restored)
}

@Composable
internal fun MemegetApp(
    store: LibraryStore,
    files: LibraryFiles,
    engine: InferenceEngine,
    knowledge: LocalKnowledge,
    cloud: CloudAssistant,
    coordinator: IndexCoordinator,
    backups: FolderBackupSync,
    incomingSearchQuery: String? = null,
    onIncomingSearchConsumed: () -> Unit = {},
) {
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }

    val context = LocalContext.current
    var currentTab by rememberSaveable { mutableStateOf(AppTab.Library) }
    // Save the destination, not a library-sized result list or the media metadata.
    var mediaId by rememberSaveable { mutableStateOf<Long?>(null) }
    var editing by rememberSaveable { mutableStateOf(false) }
    var viewerSearchText by rememberSaveable { mutableStateOf("") }
    var activeMeme by remember { mutableStateOf<Meme?>(null) }
    var viewerPages by remember { mutableStateOf<List<Meme>>(emptyList()) }
    // Set by a tag tap in the viewer/Settings or by highlighting/sharing a social post from another app.
    var tagSearchRequest by rememberSaveable { mutableStateOf<String?>(null) }
    var deletedMemeIds by remember { mutableStateOf<Set<Long>>(emptySet()) }
    val focusManager = LocalFocusManager.current

    fun showMeme(meme: Meme) {
        mediaId = meme.id
        activeMeme = meme
    }
    fun closeMedia() {
        mediaId = null
        activeMeme = null
        editing = false
        viewerPages = emptyList()
        viewerSearchText = ""
    }
    fun selectTab(tab: AppTab) {
        // A search field focused on one tab must not bring its keyboard back on another.
        focusManager.clearFocus()
        currentTab = tab
    }
    LaunchedEffect(incomingSearchQuery) {
        if (!incomingSearchQuery.isNullOrBlank()) {
            closeMedia()
            selectTab(AppTab.Library)
            tagSearchRequest = incomingSearchQuery
            onIncomingSearchConsumed()
        }
    }
    // Back from Settings returns to the library instead of leaving the app.
    BackHandler(enabled = currentTab != AppTab.Library) { selectTab(AppTab.Library) }
    var searching by remember { mutableStateOf(false) }
    // Answers in the Label tab spread to look-alikes on a re-tag once the tab is left, and teachings in the viewer
    // once it closes, as the original app applies a teaching shortly after it. The app scope owns each save, so
    // leaving mid-save neither cancels the answer nor misses that re-tag.
    var labelsChanged by remember { mutableStateOf(false) }
    val viewerOpen = mediaId != null && !editing
    LaunchedEffect(labelsChanged, viewerOpen) {
        if (!viewerOpen && labelsChanged) {
            labelsChanged = false
            scope.launch { coordinator.retag() }
        }
    }
    // The editor pauses background work like a search does, so renders and previews get the CPU.
    LaunchedEffect(searching, editing) {
        coordinator.setInteractive(searching || editing)
    }
    DisposableEffect(coordinator) {
        onDispose { coordinator.setInteractive(false) }
    }

    // Resume pending indexing after an activity cycle. The session belongs to the coordinator, so a configuration
    // change or closing the app's screen stops neither it nor a model download it started.
    LaunchedEffect(Unit) {
        runCatching { knowledge.loadPersistedVerifierHead() }
        coordinator.resumePending()
    }

    MemegetTheme {
        Scaffold(
            snackbarHost = { SnackbarHost(snackbarHostState) },
            containerColor = MemegetColors.Background,
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
                    .semantics {
                        paneTitle = currentTab.name
                        isTraversalGroup = true
                    }
                    // Lets imePadding below add only the part of the keyboard the bottom bar doesn't cover.
                    .consumeWindowInsets(innerPadding),
            ) {
                // The library stays composed while Label or Settings shows, so its search, filters, loaded pages and
                // scroll position are still there on return. Hidden, it is measured but not placed: not drawn, not
                // touchable, and its Back handling is off.
                val libraryActive = currentTab == AppTab.Library
                LibraryPane(libraryActive) {
                    LibraryScreen(
                        store = store,
                        files = files,
                        engine = engine,
                        knowledge = knowledge,
                        coordinator = coordinator,
                        onOpenViewer = { meme, pages, searchText ->
                            viewerPages = pages
                            viewerSearchText = searchText
                            showMeme(meme)
                        },
                        onOpenSettings = { selectTab(AppTab.Settings) },
                        active = libraryActive,
                        tagSearchRequest = tagSearchRequest,
                        onTagSearchApplied = { tagSearchRequest = null },
                        deletedMemeIds = deletedMemeIds,
                        onInteractionChange = { searching = it },
                        onTeach = { memeId, label, category, right ->
                            cloud.recordTeaching(memeId, label, category, right, emptyList())
                            runCatching { knowledge.recordVerifierTeaching(memeId) }
                        },
                        onTaught = { labelsChanged = true },
                    )
                }
                when (currentTab) {
                    AppTab.Library -> Unit
                    AppTab.Settings -> {
                        SettingsScreen(
                            store = store,
                            files = files,
                            engine = engine,
                            knowledge = knowledge,
                            cloud = cloud,
                            coordinator = coordinator,
                            onBack = { selectTab(AppTab.Library) },
                            onSearchTag = { tag ->
                                tagSearchRequest = tag
                                selectTab(AppTab.Library)
                            },
                            lastBackupAt = backups.lastBackupAt,
                        )
                    }
                }
            }
        }

        val requestedId = mediaId
        val meme = activeMeme
        val id = pendingMemeId(requestedId, meme, incomingSearchQuery)
        if (id != null) {
            // Recreation and a newly saved remix both enter here. Back cancels the lookup.
            LaunchedEffect(id) {
                restoreMeme(
                    store = store,
                    id = id,
                    currentId = { mediaId },
                    onMissing = {
                        closeMedia()
                        scope.launch { snackbarHostState.showSnackbar("Could not open this meme from the library") }
                    },
                    onRestored = { restored ->
                        viewerPages = listOf(restored)
                        showMeme(restored)
                    },
                )
            }
            AlertDialog(
                onDismissRequest = ::closeMedia,
                title = { Text(if (editing) "Opening Remix Studio…" else "Opening meme…") },
                text = { CircularProgressIndicator(color = MemegetColors.Volt) },
                confirmButton = {
                    TextButton(onClick = ::closeMedia, modifier = Modifier.sizeIn(minWidth = 48.dp, minHeight = 48.dp)) {
                        Text("Cancel")
                    }
                },
            )
        } else if (meme != null && !editing) {
            ViewerModal(
                meme = meme,
                pages = viewerPages,
                searchText = viewerSearchText,
                files = files,
                store = store,
                cloud = cloud,
                coordinator = coordinator,
                onClose = ::closeMedia,
                onRemix = { source ->
                    // A look-alike opened inside the viewer may not be in the original result list.
                    if (viewerPages.none { it.id == source.id }) viewerPages = viewerPages + source
                    showMeme(source)
                    editing = true
                },
                onSearchTag = { tag ->
                    closeMedia()
                    tagSearchRequest = tag
                    selectTab(AppTab.Library)
                },
                onNavigateToMeme = ::showMeme,
                onMemeDeleted = { deletedId ->
                    closeMedia()
                    deletedMemeIds = deletedMemeIds + deletedId
                },
                onTaught = {
                    labelsChanged = true
                    scope.launch { runCatching { knowledge.recordVerifierTeaching(meme.id) } }
                },
            )
        } else if (meme != null) {
            // Closing the editor returns to the source rather than skipping the viewer.
            Dialog(
                onDismissRequest = { editing = false },
                properties = DialogProperties(
                    dismissOnClickOutside = false,
                    usePlatformDefaultWidth = false,
                    decorFitsSystemWindows = false,
                ),
            ) {
                Box(Modifier.fillMaxSize().semantics { paneTitle = "Remix Studio" }) {
                    RemixStudio(
                        meme = meme,
                        engine = engine,
                        files = files,
                        onClose = { editing = false },
                        onSaved = { newMemeId ->
                            closeMedia()
                            mediaId = newMemeId
                            Toast.makeText(context, "Remix saved to library", Toast.LENGTH_SHORT).show()
                        },
                    )
                }
            }
        }
    }
}

/** Measures the content but places it only when [visible]; unplaced, it is neither drawn nor hit-tested. */
internal fun Modifier.placedOnlyWhen(visible: Boolean): Modifier = layout { measurable, constraints ->
    val placeable = measurable.measure(constraints)
    layout(placeable.width, placeable.height) {
        if (visible) placeable.place(0, 0)
    }
}
