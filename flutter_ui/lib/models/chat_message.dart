/// Represents a single chat message in the Osia conversation.
enum MessageRole { user, assistant, system }

class ChatMessage {
  int? id;
  String content;
  String? thinkContent;
  MessageRole role;
  final DateTime timestamp;
  bool isStreaming;
  List<String>? attachments;
  Map<String, dynamic>? metadata;

  ChatMessage({
    this.id,
    required this.content,
    this.thinkContent,
    required this.role,
    required this.timestamp,
    this.isStreaming = false,
    this.attachments,
    this.metadata,
  });

  bool get isUser => role == MessageRole.user;
  bool get isAssistant => role == MessageRole.assistant;
  bool get isSystem => role == MessageRole.system;

  factory ChatMessage.fromJson(Map<String, dynamic> json) {
    final roleStr = (json['role'] as String).toLowerCase();
    MessageRole role;
    switch (roleStr) {
      case 'user':
        role = MessageRole.user;
      case 'assistant':
        role = MessageRole.assistant;
      default:
        role = MessageRole.system;
    }

    List<String>? parsedAttachments;
    if (json['attachments'] != null) {
      if (json['attachments'] is List) {
        parsedAttachments = (json['attachments'] as List).map((e) => e.toString()).toList();
      }
    }

    return ChatMessage(
      id: json['id'] as int?,
      content: json['content'] as String,
      thinkContent: json['think_content'] as String?,
      role: role,
      timestamp: json['iso_timestamp'] != null
          ? DateTime.tryParse(json['iso_timestamp'] as String) ?? DateTime.now()
          : (json['timestamp'] != null
              ? DateTime.tryParse(json['timestamp'] as String) ?? DateTime.now()
              : DateTime.now()),
      isStreaming: false,
      attachments: parsedAttachments,
      metadata: json['metadata'] as Map<String, dynamic>?,
    );
  }

  Map<String, dynamic> toJson() => {
        'content': content,
        if (thinkContent != null) 'think_content': thinkContent,
        'role': role.name,
        'iso_timestamp': timestamp.toIso8601String(),
        'timestamp': timestamp.toIso8601String(),
        if (attachments != null) 'attachments': attachments,
        if (metadata != null) 'metadata': metadata,
      };
}

/// Model info for the dropdown selector.
///
/// Can be constructed directly or from the backend API response
/// via [ModelInfo.fromJson]. The [label] and [value] getters are aliases for
/// backward compatibility with existing dropdown code.
class ModelInfo {
  final String id;
  final String displayName;
  final String provider;
  final bool supportsThinking;
  final bool isDefault;
  final bool multimodal;
  final int maxContextTokens;

  const ModelInfo({
    required this.id,
    required this.displayName,
    this.provider = 'groq',
    this.supportsThinking = false,
    this.isDefault = false,
    this.multimodal = false,
    this.maxContextTokens = 32768,
  });

  /// Alias getters so existing dropdown code using .label / .value keeps working.
  String get label => displayName;
  String get value => id;

  factory ModelInfo.fromJson(Map<String, dynamic> json) {
    return ModelInfo(
      id: json['id'] as String,
      displayName: json['display_name'] as String,
      provider: (json['provider'] as String?) ?? 'groq',
      supportsThinking: (json['supports_thinking'] as bool?) ?? false,
      isDefault: (json['is_default'] as bool?) ?? false,
      multimodal: (json['multimodal'] as bool?) ?? false,
      maxContextTokens: (json['max_context_tokens'] as num?)?.toInt() ?? 32768,
    );
  }
}

/// Persona info from the backend.
class PersonaInfo {
  final String name;
  final String label;

  const PersonaInfo({required this.name, required this.label});

  factory PersonaInfo.fromJson(Map<String, dynamic> json) {
    return PersonaInfo(
      name: json['name'] as String,
      label: json['label'] as String,
    );
  }
}

/// Thread info from the backend.
class ThreadInfo {
  final int id;
  String name; // mutable for inline rename
  final DateTime? createdAt;
  DateTime? lastActiveAt;
  final String? snippet;

  ThreadInfo({
    required this.id,
    required this.name,
    this.createdAt,
    this.lastActiveAt,
    this.snippet,
  });

  DateTime? get effectiveTime => lastActiveAt ?? createdAt;

  factory ThreadInfo.fromJson(Map<String, dynamic> json) {
    final created = json['created_at'] != null
        ? DateTime.tryParse(json['created_at'] as String)
        : null;
    final lastActive = json['last_active_at'] != null
        ? DateTime.tryParse(json['last_active_at'] as String)
        : created;
    return ThreadInfo(
      id: json['id'] as int,
      name: json['name'] as String,
      createdAt: created,
      lastActiveAt: lastActive,
      snippet: json['snippet'] as String?,
    );
  }

  Map<String, dynamic> toJson() => {
        'id': id,
        'name': name,
        'created_at': createdAt?.toIso8601String(),
        'last_active_at': lastActiveAt?.toIso8601String(),
        if (snippet != null) 'snippet': snippet,
      };
}
