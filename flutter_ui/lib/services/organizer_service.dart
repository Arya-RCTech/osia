import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

/// HTTP + SSE client for the Image Organizer backend endpoints.
///
/// Mirrors [ApiService]'s SSE parsing (`data: ` lines) but is kept separate
/// so the organizer stream lifecycle never interferes with chat streaming.
class OrganizerService {
  final String baseUrl;
  final http.Client _client;
  StreamSubscription<String>? _eventsSub;

  OrganizerService({this.baseUrl = 'http://127.0.0.1:8000'})
      : _client = http.Client();

  /// POST /api/v1/organizer/start — validates the folder and launches the
  /// background dry-run scan. Throws on 4xx/5xx.
  Future<Map<String, dynamic>> startScan({
    required String folderPath,
    bool recursive = true,
    String mode = 'rename',
    String pinnedPrompt = '',
    List<String> allowedFolders = const [],
    bool exifPrefix = true,
    int ecoCooldownMs = 0,
    bool resume = false,
  }) async {
    final resp = await _client
        .post(
          Uri.parse('$baseUrl/api/v1/organizer/start'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({
            'folder_path': folderPath,
            'recursive': recursive,
            'mode': mode,
            'pinned_prompt': pinnedPrompt,
            'allowed_folders': allowedFolders,
            'exif_prefix': exifPrefix,
            'eco_cooldown_ms': ecoCooldownMs,
            'resume': resume,
          }),
        )
        .timeout(const Duration(seconds: 30));

    if (resp.statusCode != 200) {
      throw Exception('Organizer start failed (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  /// GET /api/v1/organizer/stream — SSE fan-out. The returned future completes
  /// when the server closes the stream (after the final `done`/`error` event)
  /// or when [abortActiveEvents] is called.
  Future<void> streamEvents({
    required void Function(Map<String, dynamic> ev) onEvent,
  }) {
    final request =
        http.Request('GET', Uri.parse('$baseUrl/api/v1/organizer/stream'));
    final completer = Completer<void>();
    _client.send(request).then((streamed) {
      _eventsSub = streamed.stream
          .transform(utf8.decoder)
          .transform(const LineSplitter())
          .listen(
        (line) {
          if (!line.startsWith('data: ')) return; // keep-alive comments
          try {
            onEvent(jsonDecode(line.substring(6)) as Map<String, dynamic>);
          } catch (_) {
            // Malformed frame — skip.
          }
        },
        onDone: () {
          _eventsSub = null;
          if (!completer.isCompleted) completer.complete();
        },
        onError: (Object e) {
          _eventsSub = null;
          if (!completer.isCompleted) completer.completeError(e);
        },
      );
    }).catchError((Object e) {
      if (!completer.isCompleted) completer.completeError(e);
    });
    return completer.future;
  }

  /// Immediately drop the active SSE subscription (screen disposal).
  void abortActiveEvents() {
    _eventsSub?.cancel();
    _eventsSub = null;
  }

  /// POST /api/v1/organizer/cancel — best-effort; the worker stops at the
  /// next image boundary and emits `done` with cancelled=true.
  Future<void> cancelScan() async {
    try {
      await _client
          .post(Uri.parse('$baseUrl/api/v1/organizer/cancel'))
          .timeout(const Duration(seconds: 2));
    } catch (_) {}
  }

  /// POST /api/v1/organizer/apply — execute the reviewed plan (atomic moves).
  Future<Map<String, dynamic>> applyChanges({
    required String folderPath,
    required List<Map<String, dynamic>> items,
  }) async {
    final resp = await _client
        .post(
          Uri.parse('$baseUrl/api/v1/organizer/apply'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'folder_path': folderPath, 'items': items}),
        )
        .timeout(const Duration(seconds: 120));

    if (resp.statusCode != 200) {
      throw Exception('Apply failed (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  /// POST /api/v1/organizer/undo — reverse the last apply transaction.
  Future<Map<String, dynamic>> undoLast({required String folderPath}) async {
    final resp = await _client
        .post(
          Uri.parse('$baseUrl/api/v1/organizer/undo'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'folder_path': folderPath}),
        )
        .timeout(const Duration(seconds: 60));

    if (resp.statusCode != 200) {
      throw Exception('Undo failed (${resp.statusCode}): ${resp.body}');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }
}
