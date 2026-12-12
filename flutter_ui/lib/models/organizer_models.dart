// Data classes for the Image Organizer feature (dry-run rename/sort).

enum OrganizerMode { rename, sortFixed, sortAuto }

/// API value expected by POST /api/v1/organizer/start.
String organizerModeApi(OrganizerMode m) {
  if (m == OrganizerMode.sortFixed) return 'sort_fixed';
  if (m == OrganizerMode.sortAuto) return 'sort_auto';
  return 'rename';
}

String organizerModeLabel(OrganizerMode m) {
  if (m == OrganizerMode.sortFixed) return 'Sort · Fixed';
  if (m == OrganizerMode.sortAuto) return 'Sort · Auto';
  return 'Rename';
}

String organizerModeDescription(OrganizerMode m) {
  if (m == OrganizerMode.sortFixed) {
    return 'Pick a folder for each image from your allowed list.';
  }
  if (m == OrganizerMode.sortAuto) {
    return 'Gemma proposes up to 8 folders from the images themselves.';
  }
  return 'Rename in place with a descriptive snake_case title.';
}

/// One scanned image + its dry-run proposal (mirrors a manifest record).
class OrganizerItem {
  final String id;
  final String relPath;
  String proposedRelPath;
  final List<String> sidecars;
  final String? exifYm;
  final String folder;
  final String rawTitle;
  final String caption;
  final String status; // ok | skipped | error
  final bool resumed;

  // UI state
  bool selected;
  String editedProposed; // empty → use proposedRelPath
  bool applied;
  String? appliedRelPath;
  String? applyError;

  OrganizerItem({
    required this.id,
    required this.relPath,
    required this.proposedRelPath,
    this.sidecars = const [],
    this.exifYm,
    this.folder = '',
    this.rawTitle = '',
    this.caption = '',
    this.status = 'ok',
    this.resumed = false,
    this.selected = true,
    this.editedProposed = '',
    this.applied = false,
    this.appliedRelPath,
    this.applyError,
  });

  factory OrganizerItem.fromJson(Map<String, dynamic> j) {
    final status = j['status']?.toString() ?? 'ok';
    final rel = j['rel_path']?.toString() ?? '';
    return OrganizerItem(
      id: j['id']?.toString() ?? '',
      relPath: rel,
      proposedRelPath:
          j['proposed_rel_path']?.toString() ?? (j['rel_path']?.toString() ?? ''),
      sidecars: (j['sidecars'] as List? ?? const [])
          .map((e) => e.toString())
          .toList(),
      exifYm: j['exif_ym']?.toString(),
      folder: j['folder']?.toString() ?? '',
      rawTitle: j['raw_title']?.toString() ?? '',
      caption: j['caption']?.toString() ?? '',
      status: status,
      resumed: j['resumed'] == true,
      selected: status == 'ok',
    );
  }

  /// Ready = scanned OK, not yet applied, and the proposal actually changes something.
  bool get isReady => !applied && status == 'ok' && proposedRelPath != relPath;

  /// Current relative path on disk (uses the renamed path once applied).
  String get currentDiskRelPath => appliedRelPath ?? relPath;

  /// The filename the user will get (inline edit wins when non-empty).
  String get finalProposed =>
      editedProposed.trim().isEmpty ? proposedRelPath : editedProposed.trim();
}

/// Summary emitted with the final `done` SSE event.
class OrganizerSummary {
  final int total;
  final int ready;
  final int skipped;
  final int sidecars;
  final int processed;
  final int errors;

  OrganizerSummary({
    this.total = 0,
    this.ready = 0,
    this.skipped = 0,
    this.sidecars = 0,
    this.processed = 0,
    this.errors = 0,
  });

  factory OrganizerSummary.fromJson(Map<String, dynamic> j) => OrganizerSummary(
        total: (j['total'] as num?)?.toInt() ?? 0,
        ready: (j['ready'] as num?)?.toInt() ?? 0,
        skipped: (j['skipped'] as num?)?.toInt() ?? 0,
        sidecars: (j['sidecars'] as num?)?.toInt() ?? 0,
        processed: (j['processed'] as num?)?.toInt() ?? 0,
        errors: (j['errors'] as num?)?.toInt() ?? 0,
      );
}
