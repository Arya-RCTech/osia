import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:file_picker/file_picker.dart';
import 'package:provider/provider.dart';

import '../models/organizer_models.dart';
import '../providers/organizer_provider.dart';
import '../theme/osia_theme.dart';

/// Image Organizer — privacy-preserving, dry-run vision rename/sort.
///
/// Three phases: Setup → Live scan progress → Dry-run review (apply/undo).
class OrganizerScreen extends StatelessWidget {
  const OrganizerScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final provider = context.watch<OrganizerProvider>();
    return Scaffold(
      backgroundColor: OsiaColors.background,
      appBar: AppBar(
        title: const Text('Image Organizer'),
        backgroundColor: OsiaColors.topBar,
        actions: [
          if (provider.isRunning)
            Padding(
              padding: const EdgeInsets.only(right: 12),
              child: OutlinedButton.icon(
                onPressed: provider.cancelScan,
                icon: const Icon(Icons.stop_rounded, size: 16),
                label: const Text('Cancel'),
                style: OutlinedButton.styleFrom(
                  foregroundColor: OsiaColors.statusError,
                  side: const BorderSide(color: OsiaColors.statusError),
                ),
              ),
            )
          else if (provider.phase == OrganizerPhase.review)
            Padding(
              padding: const EdgeInsets.only(right: 12),
              child: TextButton.icon(
                onPressed: provider.resetToSetup,
                icon: const Icon(Icons.tune_rounded, size: 16),
                label: const Text('New scan'),
              ),
            ),
        ],
      ),
      body: switch (provider.phase) {
        OrganizerPhase.setup => _SetupPanel(provider: provider),
        OrganizerPhase.scanning => _ScanningPanel(provider: provider),
        OrganizerPhase.review => _ReviewPanel(provider: provider),
      },
    );
  }
}

// ── Setup ────────────────────────────────────────────────────────────────────

class _SetupPanel extends StatefulWidget {
  final OrganizerProvider provider;
  const _SetupPanel({required this.provider});

  @override
  State<_SetupPanel> createState() => _SetupPanelState();
}

class _SetupPanelState extends State<_SetupPanel> {
  final _folderCtrl = TextEditingController();
  final _promptCtrl = TextEditingController();
  final _folderAddCtrl = TextEditingController();

  @override
  void initState() {
    super.initState();
    _folderCtrl.text = widget.provider.folderPath;
    _promptCtrl.text = widget.provider.pinnedPrompt;
  }

  @override
  void didUpdateWidget(covariant _SetupPanel oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_folderCtrl.text != widget.provider.folderPath) {
      _folderCtrl.text = widget.provider.folderPath;
    }
    if (_promptCtrl.text != widget.provider.pinnedPrompt) {
      _promptCtrl.text = widget.provider.pinnedPrompt;
    }
  }

  @override
  void dispose() {
    _folderCtrl.dispose();
    _promptCtrl.dispose();
    _folderAddCtrl.dispose();
    super.dispose();
  }

  Future<void> _pickFolder() async {
    final path = await FilePicker.platform.getDirectoryPath();
    if (path != null) {
      _folderCtrl.text = path;
      widget.provider.setFolderPath(path);
    }
  }

  @override
  Widget build(BuildContext context) {
    final p = widget.provider;
    return SafeArea(
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 640),
          child: ListView(
            padding: const EdgeInsets.fromLTRB(20, 16, 20, 24),
            children: [
              Text(
                'Scan a folder with local Gemma 4 vision, propose descriptive '
                'filenames and folders, then review before anything is renamed.',
                style: const TextStyle(color: OsiaColors.textSecondary, height: 1.5),
              ),
              const SizedBox(height: 20),

              // Folder picker
              _label('Folder'),
              Row(
                children: [
                  Expanded(
                    child: TextField(
                      controller: _folderCtrl,
                      onChanged: p.setFolderPath,
                      decoration: const InputDecoration(
                        hintText: '/path/to/photos',
                        prefixIcon: Icon(Icons.folder_outlined, size: 18),
                      ),
                    ),
                  ),
                  const SizedBox(width: 8),
                  OutlinedButton.icon(
                    onPressed: _pickFolder,
                    icon: const Icon(Icons.search, size: 16),
                    label: const Text('Browse'),
                  ),
                ],
              ),
              const SizedBox(height: 8),
              SwitchListTile(
                value: p.recursive,
                onChanged: p.setRecursive,
                title: const Text('Recurse into subfolders',
                    style: TextStyle(fontSize: 13.5)),
                contentPadding: EdgeInsets.zero,
              ),

              // Mode
              const SizedBox(height: 8),
              _label('Mode'),
              SegmentedButton<OrganizerMode>(
                segments: [
                  ButtonSegment(
                    value: OrganizerMode.rename,
                    label: Text(organizerModeLabel(OrganizerMode.rename)),
                  ),
                  ButtonSegment(
                    value: OrganizerMode.sortFixed,
                    label: Text(organizerModeLabel(OrganizerMode.sortFixed)),
                  ),
                  ButtonSegment(
                    value: OrganizerMode.sortAuto,
                    label: Text(organizerModeLabel(OrganizerMode.sortAuto)),
                  ),
                ],
                selected: {p.mode},
                onSelectionChanged: (s) => p.setMode(s.first),
              ),
              const SizedBox(height: 6),
              Text(
                organizerModeDescription(p.mode),
                style: const TextStyle(color: OsiaColors.textMuted, fontSize: 12),
              ),

              // Allowed folders (sort_fixed only)
              if (p.mode == OrganizerMode.sortFixed) ...[
                const SizedBox(height: 16),
                _label('Allowed folders'),
                Wrap(
                  spacing: 6,
                  runSpacing: 6,
                  children: [
                    for (final f in p.allowedFolders)
                      InputChip(
                        label: Text(f, style: const TextStyle(fontSize: 12)),
                        onDeleted: () => p.removeAllowedFolder(f),
                        backgroundColor: OsiaColors.surfaceVariant,
                        deleteIconColor: OsiaColors.textMuted,
                      ),
                  ],
                ),
                const SizedBox(height: 6),
                Row(
                  children: [
                    Expanded(
                      child: TextField(
                        controller: _folderAddCtrl,
                        onSubmitted: (v) {
                          p.addAllowedFolder(v);
                          _folderAddCtrl.clear();
                        },
                        decoration: const InputDecoration(
                          hintText: 'Add folder name + Enter',
                          isDense: true,
                        ),
                      ),
                    ),
                  ],
                ),
              ],

              // Pinned prompt
              const SizedBox(height: 16),
              _label('Pinned prompt (optional)'),
              TextField(
                controller: _promptCtrl,
                onChanged: p.setPinnedPrompt,
                maxLines: 3,
                decoration: const InputDecoration(
                  hintText:
                      'Default: concise descriptive snake_case title (3–5 words). '
                      'Long prompts (>600 chars) auto-expand the vision context.',
                ),
              ),

              // Options row
              const SizedBox(height: 12),
              SwitchListTile(
                value: p.exifPrefix,
                onChanged: p.setExifPrefix,
                title: const Text('Prefix filenames with EXIF year-month',
                    style: TextStyle(fontSize: 13.5)),
                subtitle: const Text('e.g. 2023-08_sunset_beach.jpg',
                    style: TextStyle(fontSize: 11.5, color: OsiaColors.textMuted)),
                contentPadding: EdgeInsets.zero,
              ),
              const SizedBox(height: 8),
              _label('Eco cooldown between images'),
              SegmentedButton<int>(
                segments: const [
                  ButtonSegment(value: 0, label: Text('Off')),
                  ButtonSegment(value: 500, label: Text('500 ms')),
                  ButtonSegment(value: 1500, label: Text('1.5 s')),
                ],
                selected: {p.ecoCooldownMs},
                onSelectionChanged: (s) => p.setEcoCooldownMs(s.first),
              ),

              if (p.errorMessage != null) ...[
                const SizedBox(height: 12),
                _ErrorBanner(message: p.errorMessage!),
              ],

              const SizedBox(height: 20),
              FilledButton.icon(
                onPressed: p.hasFolder ? p.startScan : null,
                icon: const Icon(Icons.photo_camera_outlined, size: 18),
                label: const Text('Start dry-run scan'),
                style: FilledButton.styleFrom(
                  padding: const EdgeInsets.symmetric(vertical: 14),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _label(String text) => Padding(
        padding: const EdgeInsets.only(bottom: 6),
        child: Text(text,
            style: const TextStyle(
                color: OsiaColors.textSecondary,
                fontSize: 12.5,
                fontWeight: FontWeight.w600)),
      );
}

// ── Live scanning ───────────────────────────────────────────────────────────

class _ScanningPanel extends StatelessWidget {
  final OrganizerProvider provider;
  const _ScanningPanel({required this.provider});

  @override
  Widget build(BuildContext context) {
    final p = provider;
    final progress = p.total > 0 ? p.processed / p.total : 0.0;
    return SafeArea(
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 640),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 16, 20, 24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    const SizedBox(
                      width: 16,
                      height: 16,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Text(
                        p.statusMessage.isEmpty ? 'Scanning…' : p.statusMessage,
                        style: const TextStyle(fontWeight: FontWeight.w600),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 14),
                ClipRRect(
                  borderRadius: BorderRadius.circular(6),
                  child: LinearProgressIndicator(
                    value: p.total > 0 ? progress : null,
                    minHeight: 8,
                    backgroundColor: OsiaColors.surfaceVariant,
                    valueColor:
                        const AlwaysStoppedAnimation(OsiaColors.accent),
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  '${p.processed} / ${p.total}  ·  skipped ${p.skippedCount}  ·  '
                  'errors ${p.errorCount}'
                  '${p.etaSec != null ? '  ·  ETA ${_fmtEta(p.etaSec!)}' : ''}',
                  style: const TextStyle(color: OsiaColors.textMuted, fontSize: 12.5),
                ),
                if (p.currentRelPath.isNotEmpty) ...[
                  const SizedBox(height: 6),
                  Text(
                    p.currentRelPath,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: OsiaText.mono(size: 11.5, color: OsiaColors.textDim),
                  ),
                ],
                const SizedBox(height: 16),
                Expanded(
                  child: p.thumbnails.isEmpty
                      ? const Center(
                          child: Text('Waiting for first results…',
                              style: TextStyle(color: OsiaColors.textDim)))
                      : GridView.builder(
                          gridDelegate:
                              const SliverGridDelegateWithMaxCrossAxisExtent(
                            maxCrossAxisExtent: 96,
                            mainAxisSpacing: 8,
                            crossAxisSpacing: 8,
                          ),
                          itemCount: p.thumbnails.length,
                          itemBuilder: (_, i) {
                            final id = p.thumbnails.keys.elementAt(i);
                            return _ThumbImage(b64: p.thumbnails[id]!, size: 96);
                          },
                        ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

// ── Dry-run review ──────────────────────────────────────────────────────────

class _ReviewPanel extends StatelessWidget {
  final OrganizerProvider provider;
  const _ReviewPanel({required this.provider});

  void _openPreview(BuildContext context, OrganizerItem item, String? thumbB64) {
    final sep = Platform.pathSeparator;
    final cleanRoot = provider.folderPath.trim().replaceAll(RegExp(r'[/\\]+$'), '');
    final relDisk = item.currentDiskRelPath.replaceAll('/', sep);
    final fullPath = '$cleanRoot$sep$relDisk';

    showDialog<void>(
      context: context,
      barrierDismissible: true,
      barrierColor: Colors.black.withValues(alpha: 0.72),
      builder: (dialogCtx) => _ImagePreviewDialog(
        fullPath: fullPath,
        thumbB64: thumbB64,
        originalRel: item.relPath,
        proposedRel: item.applied ? (item.appliedRelPath ?? item.finalProposed) : item.finalProposed,
        isApplied: item.applied,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final p = provider;
    final s = p.summary;
    final filtered = p.filteredItems;
    final allDone = p.remainingReadyCount == 0 && p.appliedCount > 0;

    return SafeArea(
      child: Column(
        children: [
          // Summary + filters
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 8),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Wrap(
                  spacing: 8,
                  runSpacing: 6,
                  crossAxisAlignment: WrapCrossAlignment.center,
                  children: [
                    _StatChip(
                        label: 'Pending ${p.remainingReadyCount}',
                        color: OsiaColors.statusReady),
                    if (p.appliedCount > 0)
                      _StatChip(
                          label: 'Applied ${p.appliedCount}',
                          color: Colors.greenAccent),
                    _StatChip(
                        label: 'Skipped ${s?.skipped ?? 0}',
                        color: OsiaColors.textMuted),
                    _StatChip(
                        label: 'Sidecars ${s?.sidecars ?? 0}',
                        color: OsiaColors.accent),
                    if (s != null && s.errors > 0)
                      _StatChip(
                          label: 'Errors ${s.errors}',
                          color: OsiaColors.statusError),
                    const SizedBox(width: 8),
                    SegmentedButton<String>(
                      segments: const [
                        ButtonSegment(value: 'all', label: Text('All')),
                        ButtonSegment(value: 'ready', label: Text('Pending')),
                        ButtonSegment(value: 'applied', label: Text('Applied')),
                        ButtonSegment(value: 'skipped', label: Text('Skipped')),
                      ],
                      selected: {p.reviewFilter},
                      onSelectionChanged: (sel) => p.setReviewFilter(sel.first),
                      style: const ButtonStyle(
                          visualDensity: VisualDensity.compact),
                    ),
                    if (p.remainingReadyCount > 0)
                      TextButton.icon(
                        onPressed: () => p.setAllReadySelected(!p.allReadySelected),
                        icon: Icon(
                          p.allReadySelected
                              ? Icons.deselect_rounded
                              : Icons.select_all_rounded,
                          size: 16,
                        ),
                        label: Text(p.allReadySelected ? 'Deselect all' : 'Select all'),
                      ),
                  ],
                ),
                if (p.actionMessage != null) ...[
                  const SizedBox(height: 8),
                  Container(
                    width: double.infinity,
                    padding:
                        const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                    decoration: BoxDecoration(
                      color: p.actionIsError
                          ? OsiaColors.statusError.withValues(alpha: 0.10)
                          : OsiaColors.statusReady.withValues(alpha: 0.12),
                      borderRadius: BorderRadius.circular(8),
                      border: Border.all(
                        color: p.actionIsError
                            ? OsiaColors.statusError.withValues(alpha: 0.45)
                            : OsiaColors.statusReady.withValues(alpha: 0.45),
                      ),
                    ),
                    child: Row(
                      children: [
                        Icon(
                          p.actionIsError
                              ? Icons.warning_amber_rounded
                              : Icons.check_circle_rounded,
                          size: 16,
                          color: p.actionIsError
                              ? OsiaColors.statusError
                              : OsiaColors.statusReady,
                        ),
                        const SizedBox(width: 8),
                        Expanded(
                          child: Text(
                            p.actionMessage!,
                            style: TextStyle(
                              fontSize: 12.5,
                              color: p.actionIsError
                                  ? OsiaColors.statusError
                                  : OsiaColors.textPrimary,
                            ),
                          ),
                        ),
                        if (!p.actionIsError)
                          TextButton(
                            onPressed: () => Navigator.of(context).pop(),
                            child: const Text('Back to chat'),
                          ),
                      ],
                    ),
                  ),
                ] else if (p.errorMessage != null) ...[
                  const SizedBox(height: 8),
                  _ErrorBanner(message: p.errorMessage!),
                ],
              ],
            ),
          ),
          const Divider(height: 1),

          // Item list
          Expanded(
            child: filtered.isEmpty
                ? const Center(
                    child: Text('No items in this filter.',
                        style: TextStyle(color: OsiaColors.textDim)))
                : ListView.separated(
                    padding: const EdgeInsets.symmetric(vertical: 8),
                    itemCount: filtered.length,
                    separatorBuilder: (_, _) =>
                        const Divider(height: 1, indent: 16, endIndent: 16),
                    itemBuilder: (_, i) {
                      final it = filtered[i];
                      final thumb = p.thumbnails[it.id];
                      return _ReviewRow(
                        key: ValueKey(it.id),
                        item: it,
                        thumbB64: thumb,
                        onToggle: (v) => p.toggleItemSelected(it, v),
                        onPreview: () => _openPreview(context, it, thumb),
                      );
                    },
                  ),
          ),

          // Bottom action bar (single Undo button + primary Apply / Done button)
          Container(
            padding: const EdgeInsets.fromLTRB(16, 10, 16, 14),
            decoration: const BoxDecoration(
              color: OsiaColors.topBar,
              border: Border(top: BorderSide(color: OsiaColors.divider)),
            ),
            child: Row(
              children: [
                Text(
                  allDone
                      ? 'All ${p.appliedCount} files renamed'
                      : '${p.selectedReadyCount} of ${p.remainingReadyCount} selected',
                  style: const TextStyle(
                      color: OsiaColors.textMuted, fontSize: 12.5),
                ),
                const Spacer(),
                if (p.canUndo) ...[
                  OutlinedButton.icon(
                    onPressed: p.isApplying ? null : p.undoLast,
                    icon: const Icon(Icons.undo_rounded, size: 16),
                    label: const Text('Undo last apply'),
                  ),
                  const SizedBox(width: 10),
                ],
                if (allDone)
                  FilledButton.icon(
                    onPressed: () => Navigator.of(context).pop(),
                    icon: const Icon(Icons.done_all_rounded, size: 18),
                    label: const Text('Done'),
                  )
                else
                  FilledButton.icon(
                    onPressed: (!p.isApplying && p.selectedReadyCount > 0)
                        ? p.applySelected
                        : null,
                    icon: p.isApplying
                        ? const SizedBox(
                            width: 15,
                            height: 15,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.check_rounded, size: 18),
                    label: Text(p.isApplying ? 'Applying…' : 'Apply selected'),
                  ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _ReviewRow extends StatefulWidget {
  final OrganizerItem item;
  final String? thumbB64;
  final ValueChanged<bool> onToggle;
  final VoidCallback onPreview;
  const _ReviewRow({
    super.key,
    required this.item,
    this.thumbB64,
    required this.onToggle,
    required this.onPreview,
  });

  @override
  State<_ReviewRow> createState() => _ReviewRowState();
}

class _ReviewRowState extends State<_ReviewRow> {
  late final TextEditingController _ctrl =
      TextEditingController(text: widget.item.finalProposed);

  @override
  void didUpdateWidget(covariant _ReviewRow oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.item.id != widget.item.id ||
        oldWidget.item.proposedRelPath != widget.item.proposedRelPath) {
      final expected = widget.item.finalProposed;
      if (_ctrl.text != expected) {
        _ctrl.text = expected;
      }
    }
  }

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final item = widget.item;
    final ready = item.isReady;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          if (item.applied)
            const Padding(
              padding: EdgeInsets.all(6),
              child: Icon(
                Icons.check_circle_rounded,
                size: 20,
                color: OsiaColors.statusReady,
              ),
            )
          else
            Checkbox(
              value: item.selected && ready,
              onChanged: ready ? (v) => widget.onToggle(v ?? false) : null,
              visualDensity: VisualDensity.compact,
            ),
          const SizedBox(width: 4),
          Tooltip(
            message: 'Click to preview image',
            child: MouseRegion(
              cursor: SystemMouseCursors.click,
              child: GestureDetector(
                onTap: widget.onPreview,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(6),
                  child: widget.thumbB64 != null
                      ? _ThumbImage(b64: widget.thumbB64!, size: 48)
                      : Container(
                          width: 48,
                          height: 48,
                          color: OsiaColors.surfaceVariant,
                          child: const Icon(Icons.image_not_supported_outlined,
                              size: 18, color: OsiaColors.textDim),
                        ),
                ),
              ),
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  item.relPath,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    color: OsiaColors.textDim,
                    fontSize: 11.5,
                    decoration: item.applied ? TextDecoration.lineThrough : null,
                  ),
                ),
                const SizedBox(height: 2),
                if (item.applied)
                  Row(
                    children: [
                      const Icon(Icons.arrow_forward_rounded,
                          size: 13, color: OsiaColors.statusReady),
                      const SizedBox(width: 4),
                      Expanded(
                        child: Text(
                          item.appliedRelPath ?? item.finalProposed,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: OsiaText.mono(
                              size: 12, color: OsiaColors.statusReady),
                        ),
                      ),
                    ],
                  )
                else if (ready)
                  TextField(
                    controller: _ctrl,
                    onChanged: (v) => item.editedProposed = v,
                    style: OsiaText.mono(size: 12),
                    decoration: const InputDecoration(
                      isDense: true,
                      contentPadding:
                          EdgeInsets.symmetric(horizontal: 8, vertical: 6),
                    ),
                  )
                else
                  Text(
                    item.status == 'error'
                        ? '⚠ ${item.caption.isEmpty ? item.rawTitle : item.caption}'
                        : '— skipped (${item.proposedRelPath == item.relPath ? 'no change' : item.status})',
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                        color: OsiaColors.textMuted, fontSize: 12),
                  ),
                if (item.applyError != null) ...[
                  const SizedBox(height: 2),
                  Text(
                    '⚠ Skipped on apply: ${item.applyError}',
                    style: const TextStyle(
                        color: OsiaColors.statusError, fontSize: 11),
                  ),
                ],
                if (item.sidecars.isNotEmpty) ...[
                  const SizedBox(height: 2),
                  Row(
                    children: [
                      const Icon(Icons.attach_file,
                          size: 12, color: OsiaColors.accent),
                      const SizedBox(width: 4),
                      Text(
                        '${item.sidecars.length} sidecar${item.sidecars.length == 1 ? '' : 's'} '
                        '${item.applied ? 'moved' : 'will follow'}',
                        style: const TextStyle(
                            color: OsiaColors.textMuted, fontSize: 11),
                      ),
                    ],
                  ),
                ],
                if (item.resumed) ...[
                  const SizedBox(height: 2),
                  const Text('resumed from previous scan',
                      style: TextStyle(
                          color: OsiaColors.textDim,
                          fontSize: 10.5,
                          fontStyle: FontStyle.italic)),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}

/// Centered image preview lightbox with Esc key and X close button.
class _ImagePreviewDialog extends StatelessWidget {
  final String fullPath;
  final String? thumbB64;
  final String originalRel;
  final String proposedRel;
  final bool isApplied;

  const _ImagePreviewDialog({
    required this.fullPath,
    required this.thumbB64,
    required this.originalRel,
    required this.proposedRel,
    required this.isApplied,
  });

  @override
  Widget build(BuildContext context) {
    final file = File(fullPath);
    final fileExists = file.existsSync();
    final screen = MediaQuery.of(context).size;
    final maxW = (screen.width * 0.72).clamp(320.0, 820.0);
    final maxH = (screen.height * 0.78).clamp(280.0, 680.0);

    return CallbackShortcuts(
      bindings: {
        const SingleActivator(LogicalKeyboardKey.escape): () =>
            Navigator.of(context).pop(),
      },
      child: Focus(
        autofocus: true,
        child: Dialog(
          backgroundColor: OsiaColors.surface,
          insetPadding: const EdgeInsets.all(24),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(12),
            side: const BorderSide(color: OsiaColors.divider),
          ),
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: maxW, maxHeight: maxH),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                // Header with filename + X button
                Padding(
                  padding: const EdgeInsets.fromLTRB(16, 10, 8, 10),
                  child: Row(
                    children: [
                      Expanded(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              originalRel,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(
                                color: OsiaColors.textMuted,
                                fontSize: 11.5,
                              ),
                            ),
                            const SizedBox(height: 2),
                            Text(
                              '→ $proposedRel',
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: OsiaText.mono(
                                size: 12.5,
                                color: isApplied
                                    ? OsiaColors.statusReady
                                    : OsiaColors.textPrimary,
                              ),
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(width: 8),
                      IconButton(
                        tooltip: 'Close (Esc)',
                        icon: const Icon(Icons.close_rounded, size: 20),
                        onPressed: () => Navigator.of(context).pop(),
                      ),
                    ],
                  ),
                ),
                const Divider(height: 1),
                // Image body
                Flexible(
                  child: Container(
                    color: Colors.black.withValues(alpha: 0.35),
                    width: double.infinity,
                    alignment: Alignment.center,
                    padding: const EdgeInsets.all(12),
                    child: InteractiveViewer(
                      minScale: 0.5,
                      maxScale: 4.0,
                      child: fileExists
                          ? Image.file(
                              file,
                              fit: BoxFit.contain,
                              errorBuilder: (_, _, _) => _fallbackThumb(),
                            )
                          : _fallbackThumb(),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _fallbackThumb() {
    if (thumbB64 != null && thumbB64!.isNotEmpty) {
      return Image.memory(base64Decode(thumbB64!), fit: BoxFit.contain);
    }
    return const Padding(
      padding: EdgeInsets.all(32),
      child: Text(
        'Image preview unavailable.',
        style: TextStyle(color: OsiaColors.textMuted),
      ),
    );
  }
}

// ── Small shared widgets ────────────────────────────────────────────────────

/// Decodes a base64 JPEG once per widget instance (cheap memoization).
class _ThumbImage extends StatelessWidget {
  final String b64;
  final double size;
  const _ThumbImage({required this.b64, required this.size});

  @override
  Widget build(BuildContext context) {
    return Image.memory(
      base64Decode(b64),
      width: size,
      height: size,
      fit: BoxFit.cover,
      gaplessPlayback: true,
      errorBuilder: (_, _, _) => Container(
        width: size,
        height: size,
        color: OsiaColors.surfaceVariant,
      ),
    );
  }
}

class _StatChip extends StatelessWidget {
  final String label;
  final Color color;
  const _StatChip({required this.label, required this.color});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: OsiaColors.surface,
        borderRadius: BorderRadius.circular(999),
        border: Border.all(color: color.withValues(alpha: 0.4)),
      ),
      child: Text(label,
          style: TextStyle(color: color, fontSize: 12, fontWeight: FontWeight.w600)),
    );
  }
}

class _ErrorBanner extends StatelessWidget {
  final String message;
  const _ErrorBanner({required this.message});

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: OsiaColors.statusError.withValues(alpha: 0.08),
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: OsiaColors.statusError.withValues(alpha: 0.4)),
      ),
      child: Text(message,
          style: const TextStyle(color: OsiaColors.statusError, fontSize: 12.5)),
    );
  }
}

String _fmtEta(double sec) {
  final m = (sec ~/ 60).toString().padLeft(2, '0');
  final s = (sec % 60).round().toString().padLeft(2, '0');
  return '$m:$s';
}
