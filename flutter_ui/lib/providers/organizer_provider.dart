import 'package:flutter/foundation.dart';

import '../models/organizer_models.dart';
import '../services/organizer_service.dart';

enum OrganizerPhase { setup, scanning, review }

/// State + actions for the Image Organizer screen.
///
/// Lifecycle: configure → startScan() → SSE events stream in → `done` flips
/// to review phase → applySelected() / undoLast(). Nothing is renamed until
/// the user explicitly applies the dry-run plan.
class OrganizerProvider extends ChangeNotifier {
  final OrganizerService _service = OrganizerService();

  // ── Configuration (setup phase) ─────────────────────────────────────────
  String folderPath = '';
  bool recursive = true;
  OrganizerMode mode = OrganizerMode.rename;
  String pinnedPrompt = '';
  List<String> allowedFolders = [];
  bool exifPrefix = true;
  int ecoCooldownMs = 0; // 0 | 500 | 1500

  // ── Runtime (scanning + review phases) ──────────────────────────────────
  OrganizerPhase phase = OrganizerPhase.setup;
  bool isRunning = false;
  String statusMessage = '';
  String currentRelPath = '';
  int processed = 0;
  int total = 0;
  int skippedCount = 0;
  int errorCount = 0;
  double? etaSec;
  final List<OrganizerItem> items = [];
  final Map<String, String> thumbnails = {}; // id → base64 JPEG
  OrganizerSummary? summary;
  String? errorMessage;
  String? actionMessage; // apply/undo feedback
  bool actionIsError = false;
  bool isApplying = false;
  bool canUndo = false;
  String reviewFilter = 'all'; // all | ready | applied | skipped

  bool get hasFolder => folderPath.trim().isNotEmpty;
  int get selectedReadyCount =>
      items.where((i) => i.selected && i.isReady).length;
  int get remainingReadyCount => items.where((i) => i.isReady).length;
  int get appliedCount => items.where((i) => i.applied).length;
  bool get allReadySelected =>
      remainingReadyCount > 0 && selectedReadyCount == remainingReadyCount;

  List<OrganizerItem> get filteredItems {
    switch (reviewFilter) {
      case 'ready':
        return items.where((i) => i.isReady).toList();
      case 'applied':
        return items.where((i) => i.applied).toList();
      case 'skipped':
        return items.where((i) => !i.isReady && !i.applied).toList();
      default:
        return items;
    }
  }

  void setReviewFilter(String f) {
    reviewFilter = f;
    notifyListeners();
  }

  void setFolderPath(String path) {
    folderPath = path;
    notifyListeners();
  }

  void setRecursive(bool value) {
    recursive = value;
    notifyListeners();
  }

  void setMode(OrganizerMode value) {
    mode = value;
    notifyListeners();
  }

  void setPinnedPrompt(String value) {
    pinnedPrompt = value;
    notifyListeners();
  }

  void setExifPrefix(bool value) {
    exifPrefix = value;
    notifyListeners();
  }

  void setEcoCooldownMs(int value) {
    ecoCooldownMs = value;
    notifyListeners();
  }

  void toggleItemSelected(OrganizerItem item, bool value) {
    item.selected = value;
    notifyListeners();
  }

  void setAllReadySelected(bool value) {
    for (final i in items) {
      if (i.isReady) i.selected = value;
    }
    notifyListeners();
  }

  void resetToSetup() {
    if (isRunning) return;
    phase = OrganizerPhase.setup;
    errorMessage = null;
    actionMessage = null;
    actionIsError = false;
    canUndo = false;
    notifyListeners();
  }

  void addAllowedFolder(String name) {
    final n = name.trim();
    if (n.isEmpty || allowedFolders.contains(n)) return;
    allowedFolders = [...allowedFolders, n];
    notifyListeners();
  }

  void removeAllowedFolder(String name) {
    allowedFolders = allowedFolders.where((f) => f != name).toList();
    notifyListeners();
  }

  /// Pre-populate from a backend NL handoff (chat → Image Organizer).
  /// Lands on the setup phase so the user confirms before any scan starts.
  void prefill(Map<String, dynamic> config) {
    final fp = config['folder_path']?.toString();
    if (fp != null && fp.isNotEmpty) folderPath = fp;
    final rec = config['recursive'];
    if (rec is bool) recursive = rec;
    final mode = config['mode']?.toString();
    if (mode == 'sort_fixed') {
      this.mode = OrganizerMode.sortFixed;
    } else if (mode == 'sort_auto') {
      this.mode = OrganizerMode.sortAuto;
    } else {
      this.mode = OrganizerMode.rename;
    }
    final pp = config['pinned_prompt']?.toString();
    if (pp != null && pp.isNotEmpty) pinnedPrompt = pp;
    final folders = config['allowed_folders'];
    if (folders is List) {
      allowedFolders = folders.map((e) => e.toString()).toList();
    }
    final exif = config['exif_prefix'];
    if (exif is bool) exifPrefix = exif;
    phase = OrganizerPhase.setup;
    errorMessage = null;
    notifyListeners();
  }

  // ── Actions ─────────────────────────────────────────────────────────────

  Future<void> startScan() async {
    if (!hasFolder) {
      errorMessage = 'Choose a folder first.';
      notifyListeners();
      return;
    }
    if (mode == OrganizerMode.sortFixed && allowedFolders.isEmpty) {
      errorMessage = 'Sort · Fixed mode needs at least one allowed folder.';
      notifyListeners();
      return;
    }
    errorMessage = null;
    actionMessage = null;
    actionIsError = false;
    canUndo = false;
    isRunning = true;
    phase = OrganizerPhase.scanning;
    items.clear();
    thumbnails.clear();
    summary = null;
    statusMessage = 'Starting scan…';
    processed = 0;
    skippedCount = 0;
    errorCount = 0;
    etaSec = null;
    currentRelPath = '';
    notifyListeners();

    try {
      await _service.startScan(
        folderPath: folderPath.trim(),
        recursive: recursive,
        mode: organizerModeApi(mode),
        pinnedPrompt: pinnedPrompt,
        allowedFolders: allowedFolders,
        exifPrefix: exifPrefix,
        ecoCooldownMs: ecoCooldownMs,
      );
      // Events stream in the background; errors surface via _handleEvent.
      _listenEvents();
    } catch (e) {
      isRunning = false;
      phase = OrganizerPhase.setup;
      errorMessage = 'Could not start scan: $e';
      notifyListeners();
    }
  }

  Future<void> _listenEvents() async {
    try {
      await _service.streamEvents(onEvent: _handleEvent);
    } catch (_) {
      // Stream dropped — leave state as-is; the `done`/`error` events drive UI.
    }
    if (isRunning) {
      // Server closed the stream without a terminal event.
      isRunning = false;
      if (phase == OrganizerPhase.scanning) phase = OrganizerPhase.review;
    }
    notifyListeners();
  }

  void _handleEvent(Map<String, dynamic> ev) {
    final type = ev['type']?.toString() ?? '';
    if (type == 'status') {
      statusMessage = ev['message']?.toString() ?? ev['status']?.toString() ?? '';
    } else if (type == 'progress') {
      processed = (ev['processed'] as num?)?.toInt() ?? processed;
      total = (ev['total'] as num?)?.toInt() ?? total;
      skippedCount = (ev['skipped'] as num?)?.toInt() ?? skippedCount;
      errorCount = (ev['errors'] as num?)?.toInt() ?? errorCount;
      final eta = ev['eta_sec'];
      etaSec = eta is num ? eta.toDouble() : null;
      currentRelPath = ev['current_rel_path']?.toString() ?? currentRelPath;
    } else if (type == 'item_result') {
      final itemJson = ev['item'];
      if (itemJson is Map<String, dynamic>) {
        final item = OrganizerItem.fromJson(itemJson);
        items.add(item);
        final thumb = ev['thumbnail_b64']?.toString();
        if (thumb != null && thumb.isNotEmpty) thumbnails[item.id] = thumb;
      }
    } else if (type == 'done') {
      if (ev['summary'] is Map<String, dynamic>) {
        summary = OrganizerSummary.fromJson(ev['summary'] as Map<String, dynamic>);
      }
      final plan = ev['plan'];
      if (plan is List) {
        // Final collision-resolved plan replaces the live tentative list,
        // preserving any selection the user already toggled.
        final oldSel = {for (final i in items) i.id: i.selected};
        final resolved = <OrganizerItem>[];
        for (final p in plan) {
          if (p is! Map<String, dynamic>) continue;
          final it = OrganizerItem.fromJson(p);
          it.selected = oldSel[it.id] ?? it.selected;
          resolved.add(it);
        }
        items
          ..clear()
          ..addAll(resolved);
      }
      statusMessage = ev['cancelled'] == true ? 'Cancelled.' : 'Scan complete.';
      isRunning = false;
      phase = OrganizerPhase.review;
    } else if (type == 'error') {
      errorMessage = ev['message']?.toString() ?? 'Unknown organizer error';
      isRunning = false;
      phase = OrganizerPhase.review;
    }
    notifyListeners();
  }

  Future<void> cancelScan() async {
    statusMessage = 'Cancelling…';
    notifyListeners();
    await _service.cancelScan();
  }

  Future<void> applySelected() async {
    if (isApplying) return;
    final selected = items.where((i) => i.selected && i.isReady).toList();
    if (selected.isEmpty) {
      actionMessage = 'Nothing selected to apply.';
      actionIsError = true;
      notifyListeners();
      return;
    }
    isApplying = true;
    actionMessage = null;
    actionIsError = false;
    notifyListeners();
    try {
      final result = await _service.applyChanges(
        folderPath: folderPath.trim(),
        items: [
          for (final i in selected)
            {'id': i.id, 'proposed_rel_path': i.finalProposed}
        ],
      );
      final applied = (result['applied_count'] as num?)?.toInt() ?? 0;
      final sidecars = (result['sidecars_moved'] as num?)?.toInt() ?? 0;
      final appliedList = result['applied_items'] as List? ?? const [];
      final skippedList = result['skipped'] as List? ?? const [];

      final byId = {for (final i in items) i.id: i};
      for (final entry in appliedList) {
        if (entry is! Map) continue;
        final it = byId[entry['id']?.toString()];
        if (it != null) {
          it.applied = true;
          it.appliedRelPath = entry['to']?.toString() ?? it.finalProposed;
          it.selected = false;
          it.applyError = null;
        }
      }
      final skipReasons = <String>{};
      for (final entry in skippedList) {
        if (entry is! Map) continue;
        final reason = entry['reason']?.toString() ?? 'skipped';
        skipReasons.add(reason);
        final it = byId[entry['id']?.toString()];
        if (it != null) {
          it.applyError = reason;
        }
      }

      if (result['undo_available'] == true || applied > 0) {
        canUndo = true;
      }

      final parts = <String>[];
      if (applied > 0) {
        parts.add(
          'Renamed $applied file${applied == 1 ? '' : 's'}'
          '${sidecars > 0 ? ' (+$sidecars sidecar${sidecars == 1 ? '' : 's'})' : ''}',
        );
      }
      if (skippedList.isNotEmpty) {
        final reasonText = skipReasons.isEmpty ? '' : ' (${skipReasons.join(', ')})';
        parts.add('${skippedList.length} skipped$reasonText');
      }
      actionMessage = parts.isEmpty ? 'No changes applied.' : '${parts.join(' · ')}.';
      actionIsError = applied == 0;
    } catch (e) {
      actionMessage = 'Apply failed: $e';
      actionIsError = true;
    } finally {
      isApplying = false;
    }
    notifyListeners();
  }

  Future<void> undoLast() async {
    if (isApplying) return;
    isApplying = true;
    notifyListeners();
    try {
      final result = await _service.undoLast(folderPath: folderPath.trim());
      if (result['error'] != null) {
        actionMessage = result['error'].toString();
        actionIsError = true;
      } else {
        final restored = (result['restored_count'] as num?)?.toInt() ?? 0;
        final restoredOps = result['restored_ops'] as List? ?? const [];
        final restoredFromSet = {
          for (final op in restoredOps)
            if (op is Map && op['from'] != null) op['from'].toString(),
        };
        for (final it in items) {
          if (it.applied && (restoredFromSet.isEmpty || restoredFromSet.contains(it.relPath))) {
            it.applied = false;
            it.appliedRelPath = null;
            it.selected = true;
            it.applyError = null;
          }
        }
        canUndo = false;
        var msg = 'Undo restored $restored file${restored == 1 ? '' : 's'}.';
        final skippedList = result['skipped'];
        if (skippedList is List && skippedList.isNotEmpty) {
          msg += ' ${skippedList.length} skipped (changed on disk since apply).';
        }
        actionMessage = msg;
        actionIsError = restored == 0;
      }
    } catch (e) {
      actionMessage = 'Undo failed: $e';
      actionIsError = true;
    } finally {
      isApplying = false;
    }
    notifyListeners();
  }

  @override
  void dispose() {
    _service.abortActiveEvents();
    super.dispose();
  }
}
