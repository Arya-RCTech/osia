import 'dart:async';
import 'dart:io';
import 'dart:convert';
import 'package:flutter/material.dart';
import '../models/chat_message.dart';
import '../services/api_service.dart';

/// Application-wide state manager for Osia chat.
enum AppStatus { ready, thinking, error, connecting }

class StagedAttachment {
  File file;
  bool isUploading;
  String? serverUrl;
  String? serverBase64;
  int? approxTokens;
  String? extension;
  String? fileHash;
  String? docTier; // 'small', 'medium', 'large'
  bool useRagMode;
  bool isIndexing;
  bool isIndexed;

  StagedAttachment({
    required this.file,
    this.isUploading = false,
    this.serverUrl,
    this.serverBase64,
    this.approxTokens,
    this.extension,
    this.fileHash,
    this.docTier,
    this.useRagMode = false,
    this.isIndexing = false,
    this.isIndexed = false,
  });
}

class ChatProvider extends ChangeNotifier {
  final ApiService _api;

  /// Invoked when the backend emits an `organizer_handoff` SSE chunk
  /// (natural-language Image Organizer request → pre-filled OrganizerScreen).
  final void Function(Map<String, dynamic> config)? onOrganizerHandoff;

  ChatProvider({ApiService? api, this.onOrganizerHandoff})
      : _api = api ?? ApiService();

  // ── State ──────────────────────────────────────────────────────────────

  List<ChatMessage> _messages = [];
  List<ChatMessage> get messages => _messages;

  AppStatus _status = AppStatus.connecting;
  AppStatus get status => _status;

  // Available models — fetched from the backend on startup, never hardcoded.
  List<ModelInfo> _availableModels = [];
  List<ModelInfo> get availableModels => _availableModels;

  // Selected model ID — defaults to empty; set from API response on init.
  // The backend always returns defaults.chat_model first, so the first item
  // in _availableModels will be Gemma 4 31B (or whatever is in models.json).
  String _selectedModel = '';
  String get selectedModel => _selectedModel;

  // Default persona is 'default' — overridden by health check on init.
  String _selectedPersona = 'default';
  String get selectedPersona => _selectedPersona;

  List<PersonaInfo> _personas = [
    const PersonaInfo(name: 'default', label: 'Default')
  ];
  List<PersonaInfo> get personas => _personas;

  List<ThreadInfo> _threads = [];
  List<ThreadInfo> get threads => _threads;

  int? _activeThreadId;
  int? get activeThreadId => _activeThreadId;

  String _statusMessage = 'Connecting...';
  String get statusMessage => _statusMessage;

  String _currentModelShort = '';
  String get currentModelShort => _currentModelShort;

  Map<String, dynamic>? _lastTokenUsage;
  Map<String, dynamic>? get lastTokenUsage => _lastTokenUsage;

  String? _previousTurnModelId;
  String? _currentTurnModelId;

  int? get activeContextTokens {
    final u = _lastTokenUsage;
    if (u == null) return null;
    final v = (u['active_tokens'] as num?)?.toInt() ?? (u['total_tokens'] as num?)?.toInt();
    return v;
  }

  int get activeContextLimit {
    final u = _lastTokenUsage;
    final fromEvent = (u?['max_context_tokens'] as num?)?.toInt();
    if (fromEvent != null && fromEvent > 0) return fromEvent;
    final mid = (u?['model_id'] as String?) ?? _currentTurnModelId ?? _selectedModel;
    final match = _availableModels.where((m) => m.id == mid);
    if (match.isNotEmpty && match.first.maxContextTokens > 0) {
      return match.first.maxContextTokens;
    }
    return 32768;
  }

  int? _pinnedMessageId;
  int? get pinnedMessageId => _pinnedMessageId;

  String? _pinnedDocHash;
  String? get pinnedDocHash => _pinnedDocHash;

  bool _backendReady = false;
  bool get backendReady => _backendReady;

  bool get supportsThinking {
    if (_selectedModel.isEmpty || _availableModels.isEmpty) return false;
    final model = _availableModels.firstWhere(
      (m) => m.id == _selectedModel,
      orElse: () => const ModelInfo(id: '', displayName: ''),
    );
    return model.supportsThinking;
  }

  bool get isSelectedModelMultimodal {
    if (_selectedModel.isEmpty) return false;
    try {
      // Direct file read as requested to ensure we always have the latest config
      // without needing to restart the backend to refresh the API.
      final path = '${Directory.current.path}/../backend/models.json';
      final file = File(path);
      if (file.existsSync()) {
        final data = jsonDecode(file.readAsStringSync());
        final models = data['models'] as Map<String, dynamic>?;
        if (models != null && models.containsKey(_selectedModel)) {
          return models[_selectedModel]['multimodal'] == true;
        }
      }
    } catch (e) {
      // Fallback below
    }
    
    // Fallback to API cache
    final model = _availableModels.firstWhere(
      (m) => m.id == _selectedModel,
      orElse: () => const ModelInfo(id: '', displayName: ''),
    );
    return model.multimodal;
  }

  // ── Attachments ────────────────────────────────────────────────────────
  final List<StagedAttachment> _stagedAttachments = [];
  List<StagedAttachment> get stagedAttachments => _stagedAttachments;

  bool _privacyMode = true;
  bool get privacyMode => _privacyMode;
  void togglePrivacyMode() {
    _privacyMode = !_privacyMode;
    notifyListeners();
  }

  bool get isUploadingAttachment => _stagedAttachments.any((a) => a.isUploading || a.isIndexing);

  void addStagedAttachments(List<File> files) {
    final maxLimit = isSelectedModelLocal ? 2 : 3;
    for (var file in files) {
      if (_stagedAttachments.length < maxLimit) {
        final ext = file.path.split('.').last.toLowerCase();
        final isImage = ['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);
        int? initialTokens;
        try {
          initialTokens = isImage ? 560 : (file.lengthSync() ~/ 4);
        } catch (_) {}

        final attachment = StagedAttachment(
          file: file,
          isUploading: true,
          approxTokens: initialTokens,
          extension: ext,
        );
        _stagedAttachments.add(attachment);
        notifyListeners();

        // Fire off background upload
        _uploadAttachment(attachment);
      }
    }
  }

  Future<void> _uploadAttachment(StagedAttachment attachment) async {
    try {
      final ext = attachment.file.path.split('.').last.toLowerCase();
      final isImage = ['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);
      
      final result = isImage 
          ? await _api.uploadAttachment(attachment.file, _activeThreadId ?? 0)
          : await _api.uploadDocument(attachment.file, _activeThreadId ?? 0, privacyMode: _privacyMode);
          
      final index = _stagedAttachments.indexOf(attachment);
      if (index != -1 && result != null) {
        final att = _stagedAttachments[index];
        att.isUploading = false;
        att.serverUrl = result['url'];
        att.serverBase64 = result['base64'];
        if (result['approx_tokens'] != null) {
          att.approxTokens = (result['approx_tokens'] as num).toInt();
        }
        if (result['extension'] != null) {
          att.extension = result['extension'] as String;
        }

        if (!isImage) {
          if (result['file_hash'] != null) {
            att.fileHash = result['file_hash'] as String?;
          }
          if (result['doc_tier'] != null) {
            att.docTier = result['doc_tier'] as String?;
          }
          if (result['is_indexed'] is bool) {
            att.isIndexed = result['is_indexed'] as bool;
          }

          // If backend returned doc_tier, use it. Otherwise derive.
          if (att.docTier == null || att.docTier!.isEmpty) {
            final tokens = att.approxTokens ?? 0;
            if (tokens <= 2500) {
              att.docTier = 'small';
            } else if (tokens > 16000) {
              att.docTier = 'large';
            } else {
              att.docTier = 'medium';
            }
          }

          // Default useRagMode:
          // Large => true, Small => false, Medium => isSelectedModelLocal
          if (att.docTier == 'large') {
            att.useRagMode = true;
          } else if (att.docTier == 'small') {
            att.useRagMode = false;
          } else if (att.docTier == 'medium') {
            att.useRagMode = isSelectedModelLocal;
          }

          att.isIndexing = false;
        }

        notifyListeners();
      } else if (index != -1 && result == null) {
        _stagedAttachments.removeAt(index);
        notifyListeners();
      }
    } catch (e) {
      debugPrint('Upload failed: $e');
      final index = _stagedAttachments.indexOf(attachment);
      if (index != -1) {
        _stagedAttachments.removeAt(index);
        notifyListeners();
      }
    }
  }

  void toggleAttachmentRagMode(int index) {
    if (index >= 0 && index < _stagedAttachments.length) {
      final att = _stagedAttachments[index];
      // Only medium files can toggle
      if (att.docTier == 'medium') {
        att.useRagMode = !att.useRagMode;
        notifyListeners();
      }
    }
  }

  void updateStagedImageFile(int index, File newFile) async {
    if (index >= 0 && index < _stagedAttachments.length) {
      final attachment = _stagedAttachments[index];
      attachment.file = newFile;
      attachment.isUploading = true;
      notifyListeners();
      
      final result = await _api.uploadAttachment(newFile, _activeThreadId ?? 1);
      if (result != null) {
        attachment.serverUrl = result['url'];
        attachment.serverBase64 = result['base64'];
      }
      attachment.isUploading = false;
      notifyListeners();
    }
  }

  void removeStagedImage(int index) {
    if (index >= 0 && index < _stagedAttachments.length) {
      _stagedAttachments.removeAt(index);
      notifyListeners();
    }
  }

  void clearStagedImages() {
    _stagedAttachments.clear();
    notifyListeners();
  }

  /// Switch the active model by ID.
  void setModel(String modelId) {
    if (modelId != _selectedModel && modelId != 'auto') {
      _previousTurnModelId = null;
      _currentTurnModelId = modelId;
      _lastTokenUsage = null;
    }
    _selectedModel = modelId;
    _currentModelShort = _availableModels
        .firstWhere((m) => m.id == modelId,
            orElse: () => const ModelInfo(id: '', displayName: ''))
        .displayName;
    notifyListeners();
  }

  bool get isSelectedModelLocal {
    if (_selectedModel.isEmpty || _availableModels.isEmpty) return false;
    final model = _availableModels.firstWhere(
      (m) => m.id == _selectedModel,
      orElse: () => const ModelInfo(id: '', displayName: ''),
    );
    final prov = model.provider.toLowerCase();
    return prov == 'koboldcpp' || prov == 'llama_server';
  }

  List<String> _activeLocalModels = [];
  bool get isSelectedModelRunning => _activeLocalModels.contains(_selectedModel);

  final Set<String> _stoppingLocalModels = {};
  Timer? _healthPollingTimer;
  void _startHealthPolling() {
    _healthPollingTimer?.cancel();
    _healthPollingTimer = Timer.periodic(const Duration(seconds: 20), (_) async {
      try {
        final health = await _api.getHealth();
        if (health != null) {
          final dynamic activeLocal = health['active_local_models'];
          if (activeLocal != null && activeLocal is List) {
            final newActive = activeLocal
                .map((e) => e.toString())
                .where((m) => !_stoppingLocalModels.contains(m))
                .toList();
            // Only notify if there's a change to avoid unnecessary rebuilds
            if (newActive.length != _activeLocalModels.length || 
                !newActive.every((e) => _activeLocalModels.contains(e))) {
              _activeLocalModels = newActive;
              notifyListeners();
            }
          }
        }
      } catch (_) {}
    });
  }

  Future<void> stopLocalModel() async {
    if (_selectedModel.isEmpty) return;
    final modelToStop = _selectedModel;
    _stoppingLocalModels.add(modelToStop);
    _activeLocalModels.remove(modelToStop);
    notifyListeners();

    try {
      await _api.stopModel(modelToStop);
    } catch (e) {
      debugPrint('Failed to stop local model: $e');
    } finally {
      _stoppingLocalModels.remove(modelToStop);
    }
  }



  // Key that forces a full widget rebuild when incremented.
  int _refreshKey = 0;
  int get refreshKey => _refreshKey;

  // Adaptive backpressure-aware throttle timer:
  // Coalesces rapid streaming chunks and waits for the current frame to finish
  // painting before scheduling the next rebuild, preventing UI-thread starvation
  // on large streaming Markdown tables and keeping hardware gauges & Stop responsive.
  Timer? _streamRebuildTimer;
  bool _frameInFlight = false;
  bool _pendingNotifyAfterFrame = false;

  int _streamingThrottleMs() {
    if (_messages.isEmpty) return 50;
    final last = _messages.last;
    if (!last.isStreaming) return 50;
    final len = last.content.length + (last.thinkContent?.length ?? 0);
    if (len > 5000) return 200;
    if (len > 2000) return 110;
    return 50;
  }

  void _notifyThrottled() {
    if (_frameInFlight) {
      _pendingNotifyAfterFrame = true;
      return;
    }
    if (_streamRebuildTimer?.isActive ?? false) return;
    _streamRebuildTimer = Timer(Duration(milliseconds: _streamingThrottleMs()), () {
      _frameInFlight = true;
      _pendingNotifyAfterFrame = false;
      notifyListeners();
      WidgetsBinding.instance.addPostFrameCallback((_) {
        _frameInFlight = false;
        if (_pendingNotifyAfterFrame) {
          _pendingNotifyAfterFrame = false;
          _notifyThrottled();
        }
      });
    });
  }

  bool _hasPreloaded = false;

  /// Trigger heavy model loading (like fastembed, tokenizers) in the backend once.
  Future<void> triggerPreload() async {
    if (_hasPreloaded || !_backendReady) return;
    _hasPreloaded = true;
    await _api.preloadModels();
  }

  // ── Initialization ─────────────────────────────────────────────────────

  /// Initialize: wait for backend, then fetch models, personas, health, threads, history.
  /// Boots to the last-opened thread, default model = first from API (Gemma 4 31B).
  Future<void> initialize() async {
    _status = AppStatus.connecting;
    _statusMessage = 'Connecting to backend...';
    notifyListeners();

    _backendReady = await _api.waitForBackend();
    if (!_backendReady) {
      _status = AppStatus.error;
      _statusMessage = 'Backend unreachable';
      notifyListeners();
      return;
    }

    // Fetch available models from models.json via the backend.
    // Must happen before personas/health so _selectedModel is valid.
    try {
      _availableModels = await _api.listModels();
      if (_availableModels.isNotEmpty) {
        // API returns defaults.chat_model first — Gemma 4 31B per models.json.
        _selectedModel = _availableModels.first.id;
        _currentModelShort = _shortLabel(_selectedModel);
      }
    } catch (_) {}

    // Fetch personas
    try {
      _personas = await _api.listPersonas();
      // Keep 'default' as the selected persona unless health overrides it.
    } catch (_) {}

    // Fetch threads
    try {
      _threads = await _api.listThreads();
    } catch (_) {
      _threads = [];
    }

    // Fetch health for active thread (the backend knows which thread was last active)
    try {
      final health = await _api.getHealth();
      if (health != null) {
        _activeThreadId = health['active_thread_id'] as int?;
        final personaName = health['active_persona'] as String?;
        if (personaName != null) {
          final match = _personas.where((p) =>
              p.name.toLowerCase() == personaName.toLowerCase() ||
              p.label.toLowerCase() == personaName.toLowerCase());
          if (match.isNotEmpty) {
            _selectedPersona = match.first.name;
          }
        }
        final dynamic activeLocal = health['active_local_models'];
        if (activeLocal != null && activeLocal is List) {
          _activeLocalModels = activeLocal.map((e) => e.toString()).toList();
        }
      }
    } catch (_) {}

    _startHealthPolling();

    // Load chat history for the active thread
    if (_activeThreadId != null) {
      try {
        final history = await _api.getHistory(threadId: _activeThreadId!, limit: 50);
        for (var msg in history) {
          if (msg.role == MessageRole.assistant) {
            _sanitizeHistoryMessage(msg);
          }
        }
        _messages = history;
        await fetchThreadPins();
      } catch (_) {
        _messages = [];
      }
    }

    _status = AppStatus.ready;
    _statusMessage = 'Ready';
    notifyListeners();
  }

  // ── Chat ───────────────────────────────────────────────────────────────

bool _isGenerating = false;
  bool get isGenerating => _isGenerating;
  bool _lastThinkingMode = false;

  /// Splits raw model output into answer text and thought text.
  /// `inThink` is true when a thought block is still open at the end of [raw].
  static final _thinkTag = RegExp(
    r'(<think>|<\|?channel>thought\n?)|(</think>|</?channel\|?>)',
    caseSensitive: false,
  );
  static final _strayChannelTag = RegExp(
    r'</?channel\|?>|<\|?channel>(?:t(?:h(?:o(?:u(?:g(?:h(?:t)?)?)?)?)?)?)?',
    caseSensitive: false,
  );
  static ({String text, String think, bool inThink}) _splitThink(String raw) {
    final text = StringBuffer(), think = StringBuffer();
    var inThink = false, last = 0;
    for (final m in _thinkTag.allMatches(raw)) {
      final slice = raw.substring(last, m.start);
      (inThink ? think : text).write(slice);
      last = m.end;
      if (m.group(1) != null) {
        if (!inThink && think.toString().trim().isNotEmpty) {
          think.write('\n\n---\n\n');
        }
        inThink = true;
      } else if (m.group(2) != null) {
        inThink = false;
      }
    }
    (inThink ? think : text).write(raw.substring(last));
    final cleanText = text.toString().replaceAll(_strayChannelTag, '');
    final cleanThink = think.toString().replaceAll(_strayChannelTag, '');
    return (text: cleanText, think: cleanThink, inThink: inThink);
  }

  void _applyThink(ChatMessage msg, String raw) {
    final r = _splitThink(raw);
    msg.content = r.text.replaceAll(RegExp(r'\[Just now\]', caseSensitive: false), '').trimLeft();
    if (r.think.trim().isNotEmpty) msg.thinkContent = r.think.trim();
  }

  void _sanitizeHistoryMessage(ChatMessage msg) => _applyThink(msg, msg.content);

  /// Resend the last user message (cancelling any active stream first).
  Future<void> retryLastMessage() async {
    final lastUserIdx = _messages.lastIndexWhere((m) => m.isUser);
    if (lastUserIdx < 0) return;

    if (_isGenerating) {
      stopGeneration();
    }

    final lastUserMsg = _messages[lastUserIdx];
    final promptText = lastUserMsg.content;
    final prevAttachments = lastUserMsg.attachments != null
        ? List<String>.from(lastUserMsg.attachments!)
        : null;

    // Remove the last user message and any trailing assistant/system reply after it
    _messages.removeRange(lastUserIdx, _messages.length);
    notifyListeners();

    await sendMessage(
      promptText,
      thinking: _lastThinkingMode,
      existingAttachments: prevAttachments,
    );
  }

  void stopGeneration() {
    _isGenerating = false;
    _api.abortActiveStream();
    _api.cancelGeneration(); // fire-and-forget backend tool & task cancellation
    if (_messages.isNotEmpty && _messages.last.isStreaming) {
      final lastMsg = _messages.last;
      lastMsg.isStreaming = false;
      final toolCalls = lastMsg.metadata?['tool_calls'];
      if (toolCalls is List) {
        for (final tc in toolCalls) {
          if (tc is Map && tc['status'] == 'executing') {
            tc['status'] = 'denied';
          }
        }
      }
    }
    notifyListeners();
  }

  /// Send a user message and stream AI response.
  Future<void> sendMessage(
    String text, {
    bool thinking = false,
    List<String>? existingAttachments,
  }) async {
    final hasExisting = existingAttachments != null && existingAttachments.isNotEmpty;
    if (text.trim().isEmpty && _stagedAttachments.isEmpty && !hasExisting) return;
    _lastThinkingMode = thinking;

    final staged = _stagedAttachments.toList();
    _stagedAttachments.clear(); // Clear immediately so UI updates
    notifyListeners();

    List<String> imagePayloads = hasExisting ? List<String>.from(existingAttachments) : [];
    if (staged.isNotEmpty) {
      for (var attachment in staged) {
        final ext = attachment.file.path.split('.').last.toLowerCase();
        final isImage = ['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);
        final isDoc = !isImage || (attachment.serverUrl?.contains('/documents/') == true);

        if (isDoc && attachment.serverUrl != null) {
          final baseUrl = attachment.serverUrl!.split('?').first;
          final modeParam = attachment.useRagMode ? '?mode=rag' : '?mode=verbatim';
          imagePayloads.add('$baseUrl$modeParam');
        } else if (attachment.serverUrl != null) {
          imagePayloads.add(attachment.serverUrl!);
        } else {
          final bytes = await attachment.file.readAsBytes();
          imagePayloads.add(base64Encode(bytes));
        }
      }
    }

    // 1) Validate attachment limits before sending
    if (imagePayloads.isNotEmpty) {
      final userTokens = (text.length / 4).ceil(); // rough estimate
      int attachmentTokens = 0;
      for (var attachment in staged) {
        final ext = attachment.file.path.split('.').last.toLowerCase();
        final isImage = ['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);
        final isDoc = !isImage || (attachment.serverUrl?.contains('/documents/') == true);

        if (isDoc) {
          if (attachment.useRagMode) {
            attachmentTokens += 2000; // RAG retrieval budget
          } else {
            attachmentTokens += (attachment.approxTokens ?? 1500);
          }
        } else {
          attachmentTokens += (attachment.approxTokens ?? 560);
        }
      }
      
      final validation = await _api.validateAttachment(_selectedModel, attachmentTokens, userTokens);
      if (validation != null && validation['ok'] == false) {
        _messages.add(ChatMessage(
          content: '❌ ${validation['warning']}',
          role: MessageRole.system,
          timestamp: DateTime.now(),
        ));
        notifyListeners();
        return; // Halt send
      }
    }

    // Add user message immediately
    _messages.add(ChatMessage(
      content: text,
      role: MessageRole.user,
      timestamp: DateTime.now(),
      attachments: imagePayloads.isNotEmpty ? imagePayloads : null,
    ));
    _bumpActiveThreadToTop();
    _status = AppStatus.thinking;
    _statusMessage = 'Thinking...';
    _isGenerating = true;
    notifyListeners();

    // Add empty AI message
    final aiMessage = ChatMessage(
      content: '',
      role: MessageRole.assistant,
      timestamp: DateTime.now(),
      isStreaming: true,
      metadata: {}, // init empty metadata
    );
    _messages.add(aiMessage);
    
    String rawBuffer = '';

    try {
      final stream = _api.sendMessageStream(text, modelId: _selectedModel, thinking: thinking, images: imagePayloads);
      
      await for (final chunk in stream) {
        if (!_isGenerating) {
          // Cancelled by user
          break;
        }
        
        if (chunk['type'] == 'chunk') {
          final contentStr = chunk['content'] as String;
          rawBuffer += contentStr;
          
          _applyThink(aiMessage, rawBuffer);
          // Throttled: coalesce rapid chunk updates into one rebuild per 50ms.
          // Without this, a fast local model fires notifyListeners() 50+ times/sec,
          // saturating the Flutter main thread and crashing the app.
          _notifyThrottled();
        } else if (chunk['type'] == 'reset') {
          // Backend switched to a fallback model mid-stream: start the answer over.
          rawBuffer = '';
          aiMessage.content = '';
          aiMessage.thinkContent = null;
          _notifyThrottled();
        } else if (chunk['type'] == 'organizer_handoff') {
          // NL organizer request parsed by the backend — hand off to the
          // OrganizerScreen pre-populated with the extracted config.
          final config = chunk['config'];
          if (config is Map<String, dynamic> && onOrganizerHandoff != null) {
            onOrganizerHandoff!(config);
          }
        } else if (chunk['type'] == 'tool_call') {
          // A tool call ends any open thought block, so the post-tool answer isn't swallowed by it.
          if (_splitThink(rawBuffer).inThink) rawBuffer += '</think>';
          aiMessage.metadata ??= {};
          final toolCalls = (aiMessage.metadata!['tool_calls'] as List<dynamic>?) ?? <dynamic>[];
          final name = chunk['name']?.toString() ?? '';
          final status = chunk['status']?.toString() ?? '';

          // Every call is its own chain node; completion updates the latest still-running node of that tool.
          final openIdx = toolCalls.lastIndexWhere(
              (t) => t is Map && t['name'] == name && t['status'] == 'executing');
          if (status == 'executing' || openIdx < 0) {
            toolCalls.add(<String, dynamic>{'name': name, 'status': status});
          } else {
            toolCalls[openIdx] = <String, dynamic>{'name': name, 'status': status};
          }
          aiMessage.metadata!['tool_calls'] = toolCalls;
          debugPrint('🔧 [UI Tool] $name -> $status (UI calls tracked: ${toolCalls.length})');

          if (status == 'executing') {
            _statusMessage = 'Running $name...';
          } else if (status == 'completed') {
            _statusMessage = 'Thinking...';
          } else if (status == 'denied') {
            _statusMessage = 'Action denied';
          }
          _notifyThrottled();
        } else if (chunk['type'] == 'confirm') {
          if (_splitThink(rawBuffer).inThink) {
            rawBuffer += '</think>';
            _applyThink(aiMessage, rawBuffer);
          }
          aiMessage.metadata ??= {};
          final confirmations = (aiMessage.metadata!['pending_confirmations'] as List<dynamic>?) ?? <dynamic>[];
          final taskId = chunk['task_id']?.toString() ?? '';
          final existingIdx = confirmations.indexWhere((c) => c is Map && c['task_id'] == taskId);
          final existingOffset = (existingIdx >= 0 && confirmations[existingIdx] is Map)
              ? (confirmations[existingIdx]['content_offset'] as int?)
              : null;
          final confirmEntry = <String, dynamic>{
            'task_id': taskId,
            'action': chunk['action'] ?? '',
            'preview': chunk['preview'] ?? '',
            'args': chunk['args'],
            'status': 'pending', // 'pending' | 'approved' | 'denied'
            // Anchor card at the exact character offset emitted so far so post-approval
            // text streams chronologically underneath it instead of pushing the card down.
            'content_offset': existingOffset ?? aiMessage.content.length,
          };

          if (existingIdx >= 0) {
            confirmations[existingIdx] = confirmEntry;
          } else {
            confirmations.add(confirmEntry);
          }
          aiMessage.metadata!['pending_confirmations'] = confirmations;
          debugPrint('🔧 [UI Confirm] ${chunk['action']} (task: $taskId)');

          _statusMessage = 'Awaiting confirmation...';
          notifyListeners();
        } else if (chunk['type'] == 'model_selected') {
          // Model was routed by backend
          aiMessage.metadata ??= {};
          aiMessage.metadata!['model_selected'] = chunk;
          
          final modelId = chunk['model_id'] as String?;
          if (modelId != null) {
            _currentTurnModelId = modelId;
            if (_previousTurnModelId != null && _previousTurnModelId != modelId) {
              // Routed model differs from previous turn — refresh active context display
              _lastTokenUsage = null;
            }
          }

          if (_selectedModel.isEmpty || _selectedModel == 'auto') {
            _currentModelShort = _shortLabel(chunk['model_id'] as String);
          }
          _notifyThrottled();
        } else if (chunk['type'] == 'token_usage') {
          // Live active context window update (pre-turn payload or mid-turn tool loop)
          aiMessage.metadata ??= {};
          aiMessage.metadata!['token_usage'] = chunk;

          final activeTokens = (chunk['active_tokens'] as num?)?.toInt() ??
              (chunk['prompt_tokens'] as num?)?.toInt() ??
              (chunk['total_tokens'] as num?)?.toInt() ??
              0;
          final modelId = (chunk['model_id'] as String?) ?? _currentTurnModelId;
          final maxCtx = (chunk['max_context_tokens'] as num?)?.toInt();

          _lastTokenUsage = {
            'active_tokens': activeTokens,
            'total_tokens': activeTokens,
            'prompt_tokens': activeTokens,
            if (maxCtx != null && maxCtx > 0) 'max_context_tokens': maxCtx,
            'model_id': modelId,
          };
          _notifyThrottled();
        } else if (chunk['type'] == 'sources') {
          final sourcesList = chunk['sources'];
          if (sourcesList is List) {
            aiMessage.metadata ??= {};
            aiMessage.metadata!['sources'] = List<dynamic>.from(sourcesList);
            _notifyThrottled();
          }
        } else if (chunk['type'] == 'done') {
          final doneSources = chunk['sources'];
          if (doneSources is List && doneSources.isNotEmpty) {
            aiMessage.metadata ??= {};
            aiMessage.metadata!['sources'] = List<dynamic>.from(doneSources);
          }
          final threadName = chunk['thread_name'] as String?;
          if (threadName != null && _activeThreadId != null) {
            final threadIndex = _threads.indexWhere((t) => t.id == _activeThreadId);
            if (threadIndex >= 0) {
              _threads[threadIndex].name = threadName;
            }
          }

          final outputTokens = (chunk['output_tokens'] as num?)?.toInt() ?? 0;
          final promptTokens = (chunk['prompt_tokens'] as num?)?.toInt() ??
              (_lastTokenUsage?['prompt_tokens'] as num?)?.toInt() ??
              0;
          final activeTokens = (chunk['active_tokens'] as num?)?.toInt() ??
              (chunk['total_tokens'] as num?)?.toInt() ??
              (promptTokens + outputTokens);
          final maxCtx = (chunk['max_context_tokens'] as num?)?.toInt() ??
              (_lastTokenUsage?['max_context_tokens'] as num?)?.toInt();
          final modelId = (chunk['model_id'] as String?) ?? _currentTurnModelId;

          _previousTurnModelId = modelId;

          _lastTokenUsage = {
            'active_tokens': activeTokens,
            'total_tokens': activeTokens,
            'prompt_tokens': promptTokens,
            'output_tokens': outputTokens,
            if (maxCtx != null && maxCtx > 0) 'max_context_tokens': maxCtx,
            'model_id': modelId,
          };
          _notifyThrottled();
          break;
        } else if (chunk['type'] == 'error') {
          throw Exception(chunk['error']);
        }
      }
    } catch (e) {
      if (!_isGenerating) {
        // User intentionally clicked Stop — socket abort is expected; keep partial content cleanly.
        return;
      }
      if (aiMessage.content.isEmpty && (aiMessage.thinkContent == null || aiMessage.thinkContent!.isEmpty)) {
        aiMessage.content = 'Error: $e';
        aiMessage.role = MessageRole.system;
      } else {
        aiMessage.content += '\n\n[Error: $e]';
      }
      _status = AppStatus.error;
      _statusMessage = 'Error';
    } finally {
      // Cancel any pending throttle timer and do one final flush rebuild.
      _streamRebuildTimer?.cancel();
      _streamRebuildTimer = null;
      _isGenerating = false;
      aiMessage.isStreaming = false;
      _currentModelShort = _shortLabel(_selectedModel);
      _status = AppStatus.ready;
      _statusMessage = 'Ready';
      notifyListeners();
    }
  }

  /// Respond to a pending destructive tool confirmation.
  Future<void> respondToToolConfirmation(ChatMessage msg, String taskId, bool approve) async {
    final pending = msg.metadata?['pending_confirmations'];
    if (pending is List) {
      for (var item in pending) {
        if (item is Map && item['task_id'] == taskId) {
          item['status'] = approve ? 'approved' : 'denied';
          break;
        }
      }
    }
    _statusMessage = approve ? 'Approved, executing...' : 'Denied';
    notifyListeners();

    await _api.confirmTool(taskId, approve ? 'approve' : 'deny');
  }

  // ── Model / Persona ────────────────────────────────────────────────────

  void selectModel(String modelValue) {
    if (modelValue != _selectedModel && modelValue != 'auto') {
      _previousTurnModelId = null;
      _lastTokenUsage = null;
    }
    _selectedModel = modelValue;
    _currentModelShort = _shortLabel(modelValue);
    notifyListeners();
  }

  /// Derive a compact display string from a model ID.
  String _shortLabel(String modelId) {
    final part = modelId.split('/').last;
    return part.substring(0, part.length.clamp(0, 20));
  }

  Future<void> switchPersona(String personaName) async {
    _status = AppStatus.thinking;
    _statusMessage = 'Switching persona...';
    notifyListeners();

    final success = await _api.loadPersona(personaName);
    if (success) {
      _selectedPersona = personaName;
      final label = _personas
          .firstWhere((p) => p.name == personaName,
              orElse: () => PersonaInfo(name: personaName, label: personaName))
          .label;
      _messages.add(ChatMessage(
        content: '⚡ Switched to $label mode',
        role: MessageRole.system,
        timestamp: DateTime.now(),
      ));
      _status = AppStatus.ready;
      _statusMessage = 'Ready';
    } else {
      _messages.add(ChatMessage(
        content: '❌ Failed to switch persona',
        role: MessageRole.system,
        timestamp: DateTime.now(),
      ));
      _status = AppStatus.error;
      _statusMessage = 'Error';
    }
    notifyListeners();
  }

  // ── Threads ────────────────────────────────────────────────────────────

  /// Switch to a different thread. Loads its history.
  Future<void> switchThread(int threadId) async {
    if (threadId == _activeThreadId) return;

    _status = AppStatus.thinking;
    _statusMessage = 'Loading thread...';
    _messages = [];
    _previousTurnModelId = null;
    _currentTurnModelId = null;
    _lastTokenUsage = null;
    notifyListeners();

    try {
      await _api.switchThread(threadId);
      _activeThreadId = threadId;
      final history = await _api.getHistory(threadId: threadId, limit: 50);
      for (var msg in history) {
        if (msg.role == MessageRole.assistant) {
          _sanitizeHistoryMessage(msg);
        }
      }
      _messages = history;
      await fetchThreadPins();
      _status = AppStatus.ready;
      _statusMessage = 'Ready';
    } catch (e) {
      _status = AppStatus.error;
      _statusMessage = 'Failed to load thread';
    }
    notifyListeners();
  }

  Future<void> fetchThreadPins() async {
    if (_activeThreadId == null) return;
    try {
      final pins = await _api.getThreadPins(_activeThreadId!);
      if (pins != null) {
        _pinnedDocHash = pins['pinned_doc_hash'] as String?;
        _pinnedMessageId = pins['pinned_message_id'] as int?;
        notifyListeners();
      }
    } catch (_) {}
  }

  Future<String?> togglePinMessage(int messageId) async {
    if (_activeThreadId == null) return "No active thread";
    try {
      final newId = (_pinnedMessageId == messageId) ? null : messageId;
      final res = await _api.pinMessage(_activeThreadId!, newId);
      if (res != null) {
        _pinnedMessageId = res['pinned_message_id'] as int?;
        notifyListeners();
        return null;
      }
      return "Failed to pin message";
    } catch (e) {
      return e.toString().replaceAll('Exception: ', '');
    }
  }

  Future<String?> togglePinDocument(String docHashOrUrl) async {
    if (_activeThreadId == null) return "No active thread";
    try {
      final isCurrentlyPinned = (_pinnedDocHash != null && 
        (_pinnedDocHash == docHashOrUrl || docHashOrUrl.contains(_pinnedDocHash!)));
      final targetHash = isCurrentlyPinned ? null : docHashOrUrl;
      final res = await _api.pinDocument(_activeThreadId!, targetHash);
      if (res != null) {
        _pinnedDocHash = res['pinned_doc_hash'] as String?;
        notifyListeners();
        return null;
      }
      return "Failed to pin document";
    } catch (e) {
      return e.toString().replaceAll('Exception: ', '');
    }
  }

  /// Create a new thread with default name, switch to it immediately.
  Future<void> createThread([String name = 'New Chat']) async {
    final newId = await _api.createThread(name);
    if (newId != null) {
      _threads.insert(0, ThreadInfo(
        id: newId,
        name: name,
        createdAt: DateTime.now(),
      ));
      // Switch to the new thread
      _activeThreadId = newId;
      _messages = [];
      _previousTurnModelId = null;
      _currentTurnModelId = null;
      _lastTokenUsage = null;
      try {
        await _api.switchThread(newId);
      } catch (_) {}
      _status = AppStatus.ready;
      _statusMessage = 'Ready';
      notifyListeners();
    }
  }

  /// Rename a thread (local + backend).
  Future<void> renameThread(int threadId, String newName) async {
    final success = await _api.renameThread(threadId, newName);
    if (success) {
      final idx = _threads.indexWhere((t) => t.id == threadId);
      if (idx >= 0) {
        _threads[idx].name = newName;
      }
      notifyListeners();
    }
  }

  /// Delete a thread. If it was active, switch to the first remaining thread.
  Future<void> deleteThread(int threadId) async {
    if (threadId == _activeThreadId) {
      // Can't delete active — switch first
      final other = _threads.firstWhere(
        (t) => t.id != threadId,
        orElse: () => ThreadInfo(id: -1, name: ''),
      );
      if (other.id > 0) {
        await switchThread(other.id);
      } else {
        // Last thread — create a new one first
        await createThread('New Chat');
      }
    }

    final success = await _api.deleteThread(threadId);
    if (success) {
      _threads.removeWhere((t) => t.id == threadId);
      notifyListeners();
    }
  }

  /// Refresh the thread list from the backend.
  Future<void> refreshThreads() async {
    try {
      _threads = await _api.listThreads();
      notifyListeners();
    } catch (_) {}
  }

  /// Move the active thread to the top of the sidebar list on new activity.
  void _bumpActiveThreadToTop() {
    if (_activeThreadId == null) return;
    final idx = _threads.indexWhere((t) => t.id == _activeThreadId);
    if (idx >= 0) {
      final t = _threads.removeAt(idx);
      t.lastActiveAt = DateTime.now();
      _threads.insert(0, t);
    }
  }

  /// Search threads by recent message content via backend.
  Future<List<ThreadInfo>> searchThreads(String query) =>
      _api.searchThreads(query);

  /// Fetch live hardware metrics without triggering provider-wide rebuilds.
  Future<Map<String, dynamic>?> fetchSystemMetrics() =>
      _api.getSystemMetrics();

  // ── Refresh ────────────────────────────────────────────────────────────

  /// Force a full UI repaint by incrementing the key.
  void refreshUI() {
    _refreshKey++;
    notifyListeners();
  }

  // ── Cleanup ────────────────────────────────────────────────────────────

  @override
  void dispose() {
    _healthPollingTimer?.cancel();
    _streamRebuildTimer?.cancel();
    _api.dispose();
    super.dispose();
  }
}
