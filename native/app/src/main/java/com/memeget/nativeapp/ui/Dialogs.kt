package com.memeget.nativeapp

import androidx.activity.ComponentActivity
import androidx.activity.compose.LocalActivity
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.RadioButton
import androidx.compose.material3.RadioButtonDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import com.memeget.nativeapp.ui.MemegetIcons
import com.memeget.nativeapp.knowledge.Titles
import com.memeget.nativeapp.storage.LinkResolver

@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun TagDialog(
    initialLabel: String = "",
    targetCount: Int = 1,
    allowSpread: Boolean = true,
    onDismiss: () -> Unit,
    onConfirm: (label: String, category: String, spread: Boolean) -> Unit,
) {
    var label by remember { mutableStateOf(initialLabel) }
    var category by remember { mutableStateOf("topic") }
    var spread by remember { mutableStateOf(false) }

    // TV shows and movies are categories of their own, as the bundled titles are (Titles).
    val categories = listOf("topic", "character", "format", "emotion", Titles.TV, Titles.MOVIE)

    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text(
                text = if (targetCount > 1) "Tag $targetCount Memes" else "Add Manual Tag",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(
                    value = label,
                    onValueChange = { label = it },
                    label = { Text("Tag Label") },
                    placeholder = { Text("e.g. pepe, surprised, reaction") },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = MemegetColors.Volt,
                        focusedLabelColor = MemegetColors.Volt,
                        cursorColor = MemegetColors.Volt,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )

                Text(
                    text = "Category",
                    style = MaterialTheme.typography.labelMedium,
                    color = MemegetColors.TextSecondary,
                )

                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    categories.forEach { cat ->
                        val selected = category == cat
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(8.dp))
                                .background(
                                    if (selected) MemegetColors.VoltContainer else MemegetColors.SurfaceVariant
                                )
                                .clickable { category = cat }
                                .padding(horizontal = 10.dp, vertical = 6.dp),
                        ) {
                            Text(
                                text = categoryName(cat),
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
                                color = if (selected) MemegetColors.Volt else MemegetColors.TextSecondary,
                            )
                        }
                    }
                }

                if (allowSpread) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { spread = !spread }
                            .padding(top = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Checkbox(
                            checked = spread,
                            onCheckedChange = { spread = it },
                            colors = CheckboxDefaults.colors(
                                checkedColor = MemegetColors.Volt,
                                checkmarkColor = MemegetColors.Background,
                            ),
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "Spread tag to visually similar memes",
                            style = MaterialTheme.typography.bodySmall,
                            color = MemegetColors.TextSecondary,
                        )
                    }
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    val trimmed = label.trim()
                    if (trimmed.isNotEmpty()) {
                        onConfirm(trimmed, category, spread)
                    }
                },
                enabled = label.trim().isNotEmpty(),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MemegetColors.Volt,
                    contentColor = MemegetColors.Background,
                ),
            ) {
                Text("Apply Tag", fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = MemegetColors.TextSecondary)
            }
        },
        containerColor = MemegetColors.Surface,
    )
}

/** How a tag category reads in the app: the TV and movie categories by name, the others as they are. */
internal fun categoryName(category: String): String = when (category.trim().lowercase()) {
    Titles.TV -> "TV show"
    Titles.MOVIE -> "movie"
    else -> category
}

@Composable
internal fun TeachDialog(
    initialLabel: String = "",
    onDismiss: () -> Unit,
    onConfirm: (label: String, category: String, positive: Boolean, associations: List<String>) -> Unit,
) {
    var label by remember { mutableStateOf(initialLabel) }
    var category by remember { mutableStateOf("topic") }
    var isPositive by remember { mutableStateOf(true) }
    var associationsText by remember { mutableStateOf("") }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text(
                text = "Teach Classifier Exemplar",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(
                    value = label,
                    onValueChange = { label = it },
                    label = { Text("Label / Concept") },
                    placeholder = { Text("e.g. doge, wojak, galaxy-brain") },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = MemegetColors.Volt,
                        focusedLabelColor = MemegetColors.Volt,
                        cursorColor = MemegetColors.Volt,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )

                Text(
                    text = "Exemplar Role",
                    style = MaterialTheme.typography.labelMedium,
                    color = MemegetColors.TextSecondary,
                )

                Column {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .selectable(
                                selected = isPositive,
                                onClick = { isPositive = true },
                                role = Role.RadioButton,
                            )
                            .padding(vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(
                            selected = isPositive,
                            onClick = { isPositive = true },
                            colors = RadioButtonDefaults.colors(selectedColor = MemegetColors.Volt),
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Column {
                            Text(
                                text = "Positive Exemplar",
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.SemiBold,
                                color = MemegetColors.TextPrimary,
                            )
                            Text(
                                text = "Pulls visually similar memes into this label",
                                style = MaterialTheme.typography.bodySmall,
                                color = MemegetColors.TextSecondary,
                            )
                        }
                    }

                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .selectable(
                                selected = !isPositive,
                                onClick = { isPositive = false },
                                role = Role.RadioButton,
                            )
                            .padding(vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(
                            selected = !isPositive,
                            onClick = { isPositive = false },
                            colors = RadioButtonDefaults.colors(selectedColor = MemegetColors.Danger),
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Column {
                            Text(
                                text = "Negative Exemplar (False Match)",
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.SemiBold,
                                color = MemegetColors.Danger,
                            )
                            Text(
                                text = "Vetoes matches across ALL classifier branches",
                                style = MaterialTheme.typography.bodySmall,
                                color = MemegetColors.TextSecondary,
                            )
                        }
                    }
                }

                OutlinedTextField(
                    value = associationsText,
                    onValueChange = { associationsText = it },
                    label = { Text("Associated Terms (Optional)") },
                    placeholder = { Text("comma-separated terms") },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = MemegetColors.Volt,
                        focusedLabelColor = MemegetColors.Volt,
                        cursorColor = MemegetColors.Volt,
                    ),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    val trimmed = label.trim()
                    if (trimmed.isNotEmpty()) {
                        val associations = associationsText.split(",")
                            .map { it.trim() }
                            .filter { it.isNotEmpty() }
                        onConfirm(trimmed, category, isPositive, associations)
                    }
                },
                enabled = label.trim().isNotEmpty(),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (isPositive) MemegetColors.Volt else MemegetColors.Danger,
                    contentColor = if (isPositive) MemegetColors.Background else MemegetColors.TextPrimary,
                ),
            ) {
                Text(
                    text = if (isPositive) "Teach Positive" else "Teach Negative (Veto)",
                    fontWeight = FontWeight.Bold,
                )
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = MemegetColors.TextSecondary)
            }
        },
        containerColor = MemegetColors.Surface,
    )
}

@Composable
internal fun DeleteConfirmationDialog(
    count: Int,
    onDismiss: () -> Unit,
    onConfirmDelete: () -> Unit,
) {
    val title = if (count > 1) "Delete $count memes?" else "Delete meme?"
    val text = if (count > 1) {
        "This removes them from your library and deletes the files from their folders. This can't be undone."
    } else {
        "This removes it from your library and deletes the file from its folder. This can't be undone."
    }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = MemegetColors.TextPrimary,
            )
        },
        text = {
            Text(
                text = text,
                style = MaterialTheme.typography.bodyMedium,
                color = MemegetColors.TextPrimary,
            )
        },
        confirmButton = {
            Button(
                onClick = onConfirmDelete,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MemegetColors.Danger,
                    contentColor = MemegetColors.TextPrimary,
                ),
            ) {
                Text("Delete", fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = MemegetColors.TextSecondary)
            }
        },
        containerColor = MemegetColors.Surface,
    )
}

internal data class ImportLinks(val urls: List<String>, val repeated: Int, val invalid: Int)

/** Use intake's own matching and cleanup for each link. Equal URLs aren't evidence of equal files. */
internal fun importLinksIn(text: String): ImportLinks {
    val matches = LinkResolver.URL_RE.matcher(text)
    val urls = linkedSetOf<String>()
    var repeated = 0
    var invalid = 0
    while (matches.find()) {
        val url = LinkResolver.extractUrl(matches.group())
        if (url == null) invalid++ else if (!urls.add(url)) repeated++
    }
    return ImportLinks(urls.toList(), repeated, invalid)
}

// Settings closes the dialog on submission and leaves composition on rotation. Keep the draft in
// this activity only, not in saved instance state or preferences (links can include private tokens).
internal class ImportLinkDraft : ViewModel() {
    var text by mutableStateOf("")
    var choice by mutableStateOf<String?>(null)
    var lastRequest by mutableStateOf<String?>(null)

    fun edit(value: String) {
        text = value
        choice = null
        lastRequest = null
    }
}

@Composable
internal fun ImportUrlDialog(
    onDismiss: () -> Unit,
    onConfirm: (url: String) -> Unit,
) {
    val activity = LocalActivity.current as ComponentActivity
    val draft = remember(activity) { ViewModelProvider(activity)[ImportLinkDraft::class.java] }
    val links = remember(draft.text) { importLinksIn(draft.text) }
    val selected = links.urls.singleOrNull() ?: draft.choice
    val invalid = draft.text.isNotBlank() && links.urls.isEmpty()

    fun cancel() {
        draft.edit("")
        onDismiss()
    }

    AlertDialog(
        onDismissRequest = ::cancel,
        title = {
            Text(
                text = "Import Meme from Link",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
            )
        },
        text = {
            LazyColumn(
                modifier = Modifier.fillMaxWidth().selectableGroup(),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                item {
                    OutlinedTextField(
                        value = draft.text,
                        onValueChange = draft::edit,
                        label = { Text("Link or shared text") },
                        placeholder = { Text("https://...") },
                        trailingIcon = {
                            if (draft.text.isNotEmpty()) {
                                IconButton(onClick = { draft.edit("") }, modifier = Modifier.size(48.dp)) {
                                    Icon(MemegetIcons.Close, contentDescription = "Clear input", tint = MemegetColors.TextSecondary)
                                }
                            }
                        },
                        maxLines = 3,
                        isError = invalid,
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedBorderColor = MemegetColors.Volt,
                            focusedLabelColor = MemegetColors.Volt,
                            cursorColor = MemegetColors.Volt,
                        ),
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
                item {
                    Text(
                        text = when {
                            invalid -> "No valid web link found. Include https:// or http:// and the site name."
                            links.urls.isEmpty() -> "Paste a direct image or video link, or a post from YouTube, Shorts, TikTok, Reddit, Instagram, X, Twitch/Kick, Bluesky, Imgflip or Tenor."
                            links.urls.size > 1 -> "Choose one of ${links.urls.size} links. Only that link will be imported."
                            draft.lastRequest != null -> "Last request · Edit the link or try again."
                            else -> "Link to import"
                        },
                        color = if (invalid) MemegetColors.Danger else MemegetColors.TextPrimary,
                        style = MaterialTheme.typography.bodyMedium,
                        modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    )
                    if (links.repeated > 0 || links.invalid > 0) {
                        Text(
                            text = "Ignored web links · Repeated: ${links.repeated} · Invalid: ${links.invalid}",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MemegetColors.TextSecondary,
                        )
                    }
                }
                if (links.urls.size > 1) {
                    items(links.urls) { url ->
                        val chosen = url == selected
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(8.dp))
                                .background(if (chosen) MemegetColors.VoltContainer else MemegetColors.SurfaceVariant)
                                .selectable(selected = chosen, role = Role.RadioButton, onClick = { draft.choice = url })
                                .heightIn(min = 48.dp)
                                .padding(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            RadioButton(selected = chosen, onClick = null)
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = if (url == draft.lastRequest) "Last request\n$url" else url,
                                color = MemegetColors.TextPrimary,
                                style = MaterialTheme.typography.bodyMedium,
                            )
                        }
                    }
                } else if (selected != null) {
                    item { Text(selected, color = MemegetColors.TextPrimary, style = MaterialTheme.typography.bodyMedium) }
                }
                item {
                    Text(
                        text = "After download, Memeget keeps the existing copy if the files match exactly. Similar images can still be added. New files go to the first linked folder, or stay in the app if none is linked.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MemegetColors.TextSecondary,
                    )
                }
                if (selected != null) {
                    item {
                        Text(
                            text = "Reopen Import Link to retry or choose another link. Clear the field or cancel to forget these links.",
                            style = MaterialTheme.typography.bodySmall,
                            color = MemegetColors.TextSecondary,
                        )
                    }
                }
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    if (selected != null) {
                        // Retain only the web links, not the surrounding message. Never retry automatically.
                        draft.edit(links.urls.joinToString("\n"))
                        draft.lastRequest = selected
                        onConfirm(selected)
                    }
                },
                enabled = selected != null,
                modifier = Modifier.heightIn(min = 48.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = MemegetColors.Volt,
                    contentColor = MemegetColors.Background,
                ),
            ) {
                Text(if (selected != null && selected == draft.lastRequest) "Import Again" else "Import Link", fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = {
            TextButton(onClick = ::cancel, modifier = Modifier.heightIn(min = 48.dp)) {
                Text("Cancel", color = MemegetColors.TextSecondary)
            }
        },
        containerColor = MemegetColors.Surface,
    )
}

@Composable
internal fun ConfirmationDialog(
    title: String,
    message: String,
    confirmText: String = "Confirm",
    isDanger: Boolean = false,
    onDismiss: () -> Unit,
    onConfirm: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = if (isDanger) MemegetColors.Danger else MemegetColors.TextPrimary,
            )
        },
        text = {
            Text(
                text = message,
                style = MaterialTheme.typography.bodyMedium,
                color = MemegetColors.TextSecondary,
            )
        },
        confirmButton = {
            Button(
                onClick = onConfirm,
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (isDanger) MemegetColors.Danger else MemegetColors.Volt,
                    contentColor = if (isDanger) MemegetColors.TextPrimary else MemegetColors.Background,
                ),
            ) {
                Text(confirmText, fontWeight = FontWeight.Bold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = MemegetColors.TextSecondary)
            }
        },
        containerColor = MemegetColors.Surface,
    )
}
