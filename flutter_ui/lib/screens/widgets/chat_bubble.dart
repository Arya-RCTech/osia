import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:flutter_math_fork/flutter_math.dart';
import 'package:markdown/markdown.dart' as md;
import 'package:google_fonts/google_fonts.dart';
import 'package:provider/provider.dart';
import '../../models/chat_message.dart';
import '../../providers/chat_provider.dart';
import '../../theme/osia_theme.dart';
import 'tool_chain.dart';

/// Renders a single chat message bubble.
///
/// - **User**   → orange, right-aligned, bottom-right sharp corner
/// - **AI**     → glass surface with markdown + LaTeX rendering, left-aligned
/// - **System** → centered, subtle, italic
class ChatBubble extends StatefulWidget {
  final ChatMessage message;
  final double maxBubbleWidth;
  final bool showRetry;
  final VoidCallback? onRetry;

  const ChatBubble({
    super.key,
    required this.message,
    required this.maxBubbleWidth,
    this.showRetry = false,
    this.onRetry,
  });

  @override
  State<ChatBubble> createState() => _ChatBubbleState();
}

class _ChatBubbleState extends State<ChatBubble>
    with SingleTickerProviderStateMixin {
  late final AnimationController _animController;
  late final Animation<Offset> _slideAnim;
  late final Animation<double> _fadeAnim;

  @override
  void initState() {
    super.initState();
    _animController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 350),
    );
    _slideAnim = Tween<Offset>(
      begin: Offset(widget.message.isUser ? 0.15 : -0.15, 0),
      end: Offset.zero,
    ).animate(CurvedAnimation(
      parent: _animController,
      curve: Curves.easeOutCubic,
    ));
    _fadeAnim = CurvedAnimation(
      parent: _animController,
      curve: Curves.easeOut,
    );
    _animController.forward();
  }

  @override
  void dispose() {
    _animController.dispose();
    super.dispose();
  }

  // ── Preprocessing ──────────────────────────────────────────────────────────

  /// Replace bare LaTeX commands (outside $...$ delimiters) with Unicode.
  /// We DON'T strip $...$ here anymore — those are handed to flutter_math_fork.
  static String _preprocessBareLatex(String content) {
    // We only replace bare \command forms that appear OUTSIDE math delimiters.
    // First, temporarily mask $...$ regions so we don't touch them.
    final mathMask = <String>[];
    String masked = content.replaceAllMapped(
      RegExp(r'\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$[^\$\n]{1,300}\$'),
      (m) {
        final idx = mathMask.length;
        mathMask.add(m.group(0)!);
        return '\x00MATH$idx\x00';
      },
    );

    // Apply replacements only to non-math regions
    const replacements = {
      r'\longleftrightarrow': '⟷',
      r'\Longleftrightarrow': '⟺',
      r'\longrightarrow': '⟶',
      r'\longleftarrow': '⟵',
      r'\Longrightarrow': '⟹',
      r'\Longleftarrow': '⟸',
      r'\rightleftharpoons': '⇌',
      r'\leftrightarrow': '↔',
      r'\Leftrightarrow': '⟺',
      r'\rightarrow': '→',
      r'\leftarrow': '←',
      r'\Rightarrow': '⇒',
      r'\Leftarrow': '⇐',
      r'\updownarrow': '↕',
      r'\uparrow': '↑',
      r'\downarrow': '↓',
      r'\nearrow': '↗',
      r'\searrow': '↘',
      r'\swarrow': '↙',
      r'\nwarrow': '↖',
      r'\to': '→',
      r'\gets': '←',
      r'\approx': '≈',
      r'\infty': '∞',
      r'\times': '×',
      r'\cdot': '·',
      r'\div': '÷',
      r'\neq': '≠',
      r'\leq': '≤',
      r'\geq': '≥',
      r'\pm': '±',
      r'\mp': '∓',
    };
    for (final entry in replacements.entries) {
      masked = masked.replaceAll(entry.key, entry.value);
    }

    // Restore math regions
    for (var i = 0; i < mathMask.length; i++) {
      masked = masked.replaceAll('\x00MATH$i\x00', mathMask[i]);
    }
    return masked;
  }

  // ── Content Segment Parsing ────────────────────────────────────────────────

  /// Top-level split: fenced code blocks vs everything else.
  static List<_Segment> _parseTopSegments(String content) {
    final regex = RegExp(r'```(\w*)\n([\s\S]*?)```', multiLine: true);
    final segments = <_Segment>[];
    int lastEnd = 0;

    for (final match in regex.allMatches(content)) {
      if (match.start > lastEnd) {
        final text = content.substring(lastEnd, match.start).trim();
        if (text.isNotEmpty) segments.add(_TextSegment(text));
      }
      segments.add(_CodeSegment(
        language: match.group(1) ?? '',
        code: match.group(2) ?? '',
      ));
      lastEnd = match.end;
    }

    if (lastEnd < content.length) {
      final text = content.substring(lastEnd).trim();
      if (text.isNotEmpty) segments.add(_TextSegment(text));
    }

    if (segments.isEmpty) segments.add(_TextSegment(content));
    return segments;
  }

  /// Split a text segment into markdown runs and display-math runs ($$...$$ or \[...\]).
  /// Inline math ($...$ and \(...\)) is rendered inline inside MarkdownBody via _LatexInlineSyntax.
  static List<_InlineSegment> _parseDisplayMath(String text) {
    final regex = RegExp(
      r'(?<!\\)(?:\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\])',
      multiLine: true,
    );
    final parts = <_InlineSegment>[];
    int last = 0;

    for (final m in regex.allMatches(text)) {
      if (m.start > last) {
        parts.add(_MarkdownRun(text.substring(last, m.start)));
      }
      final mathContent = (m.group(1) ?? m.group(2) ?? '').trim();
      if (mathContent.isNotEmpty) {
        parts.add(_MathRun(mathContent, display: true));
      }
      last = m.end;
    }
    if (last < text.length) parts.add(_MarkdownRun(text.substring(last)));
    if (parts.isEmpty) parts.add(_MarkdownRun(text));
    return parts;
  }

  // ── Build ──────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    final msg = widget.message;
    if (msg.isSystem) return _buildSystemBubble(msg);

    if (msg.isUser) {
      return FadeTransition(
        opacity: _fadeAnim,
        child: SlideTransition(
          position: _slideAnim,
          child: Row(
            mainAxisAlignment: MainAxisAlignment.end,
            children: [
              ConstrainedBox(
                constraints: BoxConstraints(maxWidth: widget.maxBubbleWidth),
                child: _buildUserBubble(msg),
              ),
            ],
          ),
        ),
      );
    }

    return FadeTransition(
      opacity: _fadeAnim,
      child: SlideTransition(
        position: _slideAnim,
        child: SizedBox(
          width: double.infinity,
          child: _buildAiBubble(context, msg),
        ),
      ),
    );
  }

  Widget _buildUserBubble(ChatMessage msg) {
    return Consumer<ChatProvider>(
      builder: (context, provider, _) {
        final isPinned = msg.id != null && provider.pinnedMessageId == msg.id;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.end,
          mainAxisSize: MainAxisSize.min,
          children: [
            GestureDetector(
              onSecondaryTapDown: (details) => _showMessageMenu(context, details.globalPosition, msg),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
            decoration: BoxDecoration(
              color: OsiaColors.userBubble,
              borderRadius: const BorderRadius.only(
                topLeft: Radius.circular(18),
                topRight: Radius.circular(18),
                bottomLeft: Radius.circular(18),
                bottomRight: Radius.circular(4),
              ),
              border: isPinned ? Border.all(color: OsiaColors.accent, width: 1.5) : null,
              boxShadow: [
                BoxShadow(
                  color: Colors.black.withValues(alpha: 0.15),
                  blurRadius: 6,
                  offset: const Offset(0, 2),
                ),
              ],
            ),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.end,
              children: [
                if (isPinned)
                  Container(
                    margin: const EdgeInsets.only(bottom: 6),
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                    decoration: BoxDecoration(
                      color: Colors.black38,
                      borderRadius: BorderRadius.circular(6),
                      border: Border.all(color: OsiaColors.accent, width: 0.8),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Transform.rotate(
                          angle: 0.785398,
                          child: const Icon(Icons.push_pin, size: 12, color: OsiaColors.accent),
                        ),
                        const SizedBox(width: 4),
                        const Text(
                          'PINNED TO CONTEXT',
                          style: TextStyle(fontSize: 9, fontWeight: FontWeight.bold, color: OsiaColors.accent, letterSpacing: 0.5),
                        ),
                      ],
                    ),
                  ),
                if (msg.attachments != null && msg.attachments!.isNotEmpty)
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: msg.attachments!.map((url) {
                final isBase64 = !url.startsWith('/attachments/');
                final ext = url.split('.').last.toLowerCase();
                final isImage = isBase64 || ['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);
                final filename = url.split('/').last;

                if (!isImage) {
                  return Builder(
                    builder: (context) => GestureDetector(
                      onTap: () async {
                        // Open in text viewer
                        showDialog(
                          context: context,
                          builder: (context) => Dialog(
                            backgroundColor: OsiaColors.surface,
                            child: Container(
                              width: 800,
                              height: 600,
                              padding: const EdgeInsets.all(16),
                              child: Column(
                                crossAxisAlignment: CrossAxisAlignment.start,
                                children: [
                                  Row(
                                    mainAxisAlignment: MainAxisAlignment.spaceBetween,
                                    children: [
                                      Text(filename, style: const TextStyle(color: Colors.white, fontSize: 18, fontWeight: FontWeight.bold)),
                                      IconButton(
                                        icon: const Icon(Icons.close, color: Colors.white),
                                        onPressed: () => Navigator.of(context).pop(),
                                      ),
                                    ],
                                  ),
                                  const Divider(color: OsiaColors.divider),
                                  Expanded(
                                    child: FutureBuilder(
                                      future: () async {
                                        final resp = await http.get(Uri.parse('http://127.0.0.1:8000$url'));
                                        if (resp.statusCode == 200) {
                                          return resp.body;
                                        }
                                        throw Exception('Failed to load');
                                      }(),
                                      builder: (context, snapshot) {
                                        if (snapshot.connectionState == ConnectionState.waiting) {
                                          return const Center(child: CircularProgressIndicator());
                                        }
                                        if (snapshot.hasError) {
                                          return Center(child: Text('Failed to load document.', style: TextStyle(color: Colors.redAccent.shade100)));
                                        }
                                        return SingleChildScrollView(
                                          child: SelectableText(
                                            snapshot.data.toString(),
                                            style: const TextStyle(
                                              color: OsiaColors.textPrimary,
                                              fontFamily: 'monospace',
                                              height: 1.5,
                                            ),
                                          ),
                                        );
                                      },
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          ),
                        );
                      },
                      child: Stack(
                        children: [
                          Container(
                            width: 100,
                            height: 100,
                            decoration: BoxDecoration(
                              color: OsiaColors.surfaceVariant,
                              borderRadius: BorderRadius.circular(8),
                              border: Border.all(color: OsiaColors.divider),
                            ),
                            child: Column(
                              mainAxisAlignment: MainAxisAlignment.center,
                              children: [
                                Container(
                                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                                  decoration: BoxDecoration(
                                    color: OsiaColors.accent.withValues(alpha: 0.15),
                                    borderRadius: BorderRadius.circular(4),
                                    border: Border.all(
                                      color: OsiaColors.accent.withValues(alpha: 0.4),
                                      width: 0.5,
                                    ),
                                  ),
                                  child: Text(
                                    ext.toUpperCase(),
                                    style: const TextStyle(
                                      fontSize: 11,
                                      fontWeight: FontWeight.bold,
                                      color: OsiaColors.accent,
                                    ),
                                  ),
                                ),
                                const SizedBox(height: 8),
                                Padding(
                                  padding: const EdgeInsets.symmetric(horizontal: 4.0),
                                  child: Text(
                                    filename,
                                    style: const TextStyle(fontSize: 10, color: OsiaColors.textPrimary),
                                    maxLines: 2,
                                    overflow: TextOverflow.ellipsis,
                                    textAlign: TextAlign.center,
                                  ),
                                ),
                              ],
                            ),
                          ),
                          Consumer<ChatProvider>(
                            builder: (context, provider, _) {
                              final isDocPinned = provider.pinnedDocHash != null &&
                                  (url.contains(provider.pinnedDocHash!) || provider.pinnedDocHash == url);
                              return Positioned(
                                top: 4,
                                right: 4,
                                child: Tooltip(
                                  message: isDocPinned ? "Unpin document from context" : "Pin to context memory (Max 5,000 tokens)",
                                  child: InkWell(
                                    onTap: () async {
                                      final err = await provider.togglePinDocument(url);
                                      if (!context.mounted) return;
                                      ScaffoldMessenger.of(context).showSnackBar(
                                        SnackBar(
                                          content: Text(
                                            err != null
                                                ? '❌ $err'
                                                : (isDocPinned ? '📌 Document unpinned' : '📌 Document pinned to context memory'),
                                          ),
                                          backgroundColor: err != null ? Colors.redAccent : OsiaColors.accent,
                                          duration: const Duration(seconds: 2),
                                        ),
                                      );
                                    },
                                    borderRadius: BorderRadius.circular(12),
                                    child: Container(
                                      padding: const EdgeInsets.all(4),
                                      decoration: BoxDecoration(
                                        color: isDocPinned ? OsiaColors.accent.withValues(alpha: 0.3) : Colors.black54,
                                        shape: BoxShape.circle,
                                      ),
                                      child: Transform.rotate(
                                        angle: 0.785398, // 45 degrees
                                        child: Icon(
                                          isDocPinned ? Icons.push_pin : Icons.push_pin_outlined,
                                          size: 13,
                                          color: isDocPinned ? OsiaColors.accent : Colors.white70,
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              );
                            },
                          ),
                        ],
                      ),
                    ),
                  );
                }

                Widget imageWidget;
                if (isBase64) {
                  imageWidget = Image.memory(base64Decode(url), width: 100, height: 100, fit: BoxFit.cover);
                } else {
                  imageWidget = Image.network('http://127.0.0.1:8000$url', width: 100, height: 100, fit: BoxFit.cover);
                }

                return Builder(
                  builder: (context) => GestureDetector(
                    onTap: () {
                      showDialog(
                        context: context,
                        builder: (context) => Dialog(
                          backgroundColor: Colors.transparent,
                          insetPadding: EdgeInsets.zero,
                          child: InteractiveViewer(
                            panEnabled: true,
                            minScale: 0.5,
                            maxScale: 4,
                            child: Stack(
                              alignment: Alignment.center,
                              children: [
                                isBase64
                                  ? Image.memory(base64Decode(url))
                                  : Image.network('http://127.0.0.1:8000$url'),
                                Positioned(
                                  top: 20,
                                  right: 20,
                                  child: IconButton(
                                    icon: const Icon(Icons.close, color: Colors.white, size: 30),
                                    onPressed: () => Navigator.of(context).pop(),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ),
                      );
                    },
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: imageWidget,
                    ),
                  ),
                );
              }).toList(),
            ),
          if (msg.attachments != null && msg.attachments!.isNotEmpty)
            const SizedBox(height: 8),
          SelectableText(
            msg.content,
            style: const TextStyle(
              color: OsiaColors.textPrimary,
              fontSize: 15,
              height: 1.45,
            ),
          ),
        ],
      ),
    ),
  ),
            if (widget.showRetry && widget.onRetry != null)
              Padding(
                padding: const EdgeInsets.only(top: 4, right: 2),
                child: Tooltip(
                  message: 'Retry message',
                  child: InkWell(
                    onTap: widget.onRetry,
                    borderRadius: BorderRadius.circular(4),
                    child: Padding(
                      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Icon(
                            Icons.refresh_rounded,
                            size: 14,
                            color: OsiaColors.textMuted.withValues(alpha: 0.8),
                          ),
                          const SizedBox(width: 4),
                          Text(
                            'Retry',
                            style: TextStyle(
                              color: OsiaColors.textMuted.withValues(alpha: 0.8),
                              fontSize: 11.5,
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
          ],
        );
      },
    );
  }

  Widget _buildAiBubble(BuildContext context, ChatMessage msg) {
    final processed = _preprocessBareLatex(msg.content);
    final topSegments = _parseTopSegments(processed);

    final bool hasThinking = msg.thinkContent != null && msg.thinkContent!.isNotEmpty;

    return Consumer<ChatProvider>(
      builder: (context, provider, _) {
        final isPinned = msg.id != null && provider.pinnedMessageId == msg.id;

        final rawToolCalls = msg.metadata?['tool_calls'];
        final toolCalls = (rawToolCalls is List) ? rawToolCalls.whereType<Map>().toList() : <Map>[];

        final rawConfirmations = msg.metadata?['pending_confirmations'];
        final confirmations = (rawConfirmations is List) ? rawConfirmations.whereType<Map>().toList() : <Map>[];

        return GestureDetector(
          onSecondaryTapDown: (details) => _showMessageMenu(context, details.globalPosition, msg),
          onLongPress: () => _copyToClipboard(context, msg.content),
          child: Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(vertical: 12),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                if (isPinned)
                  Container(
                    margin: const EdgeInsets.only(bottom: 8),
                    padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                    decoration: BoxDecoration(
                      color: OsiaColors.accent.withValues(alpha: 0.15),
                      borderRadius: BorderRadius.circular(6),
                      border: Border.all(color: OsiaColors.accent.withValues(alpha: 0.4), width: 0.8),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Transform.rotate(
                          angle: 0.785398,
                          child: const Icon(Icons.push_pin, size: 12, color: OsiaColors.accent),
                        ),
                        const SizedBox(width: 4),
                        const Text(
                          'PINNED TO CONTEXT',
                          style: TextStyle(fontSize: 9, fontWeight: FontWeight.bold, color: OsiaColors.accent, letterSpacing: 0.5),
                        ),
                      ],
                    ),
                  ),
                if (toolCalls.isNotEmpty)
                  ToolChain(calls: toolCalls),
                if (hasThinking)
              Theme(
                data: Theme.of(context).copyWith(dividerColor: Colors.transparent),
                child: ExpansionTile(
                  initiallyExpanded: msg.content.isEmpty,
                  tilePadding: EdgeInsets.zero,
                  childrenPadding: const EdgeInsets.only(left: 8, bottom: 8),
                  leading: const Icon(Icons.lightbulb_outline, size: 18, color: OsiaColors.textDim),
                  title: Text(
                    'Thinking Process',
                    style: TextStyle(
                      color: OsiaColors.textDim,
                      fontSize: 13,
                      fontStyle: FontStyle.italic,
                    ),
                  ),
                  children: [
                    SelectableText(
                      msg.thinkContent!,
                      style: TextStyle(
                        color: OsiaColors.textDim,
                        fontSize: 13,
                        height: 1.4,
                      ),
                    ),
                  ],
                ),
              ),
            if (confirmations.isEmpty) ...[
              if (msg.content.isNotEmpty || msg.isStreaming)
                ...topSegments.map((seg) {
                  if (seg is _CodeSegment) {
                    return _buildCodeBlock(context, seg);
                  }
                  return _buildTextWithMath(context, (seg as _TextSegment).text);
                }),
            ] else ..._buildChronologicalContentWithConfirmations(
              context,
              provider,
              msg,
              confirmations,
            ),
            if (!msg.isUser &&
                msg.metadata != null &&
                msg.metadata!['sources'] is List &&
                (msg.metadata!['sources'] as List).isNotEmpty)
              _buildSourcesSection(
                context,
                (msg.metadata!['sources'] as List).whereType<Map>().toList(),
              ),
            const SizedBox(height: 8),
            if (msg.content.isNotEmpty)
              InkWell(
                onTap: () => _copyToClipboard(context, msg.content),
                borderRadius: BorderRadius.circular(4),
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
                  child: Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Icon(Icons.copy_rounded,
                          size: 14,
                          color: OsiaColors.textMuted.withValues(alpha: 0.8)),
                      const SizedBox(width: 6),
                      Text(
                        'Copy',
                        style: TextStyle(
                          color: OsiaColors.textMuted.withValues(alpha: 0.8),
                          fontSize: 12,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
      },
    );
  }

  Widget _buildSourcesSection(BuildContext context, List<Map> sources) {
    return Padding(
      padding: const EdgeInsets.only(top: 10),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                Icons.public_rounded,
                size: 13,
                color: OsiaColors.textMuted.withValues(alpha: 0.9),
              ),
              const SizedBox(width: 5),
              Text(
                'Sources',
                style: TextStyle(
                  fontSize: 11.5,
                  fontWeight: FontWeight.w600,
                  color: OsiaColors.textMuted.withValues(alpha: 0.9),
                  letterSpacing: 0.2,
                ),
              ),
            ],
          ),
          const SizedBox(height: 6),
          Wrap(
            spacing: 6,
            runSpacing: 6,
            children: List.generate(sources.length, (idx) {
              final src = sources[idx];
              final url = src['url']?.toString() ?? '';
              final domain = src['domain']?.toString() ?? url;
              final title = src['title']?.toString() ?? domain;
              final label = '${idx + 1}. $domain';

              return Tooltip(
                message: '$title\n$url',
                child: InkWell(
                  onTap: url.isNotEmpty ? () => _openExternalUrl(context, url) : null,
                  borderRadius: BorderRadius.circular(14),
                  child: Container(
                    padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
                    decoration: BoxDecoration(
                      color: OsiaColors.surfaceVariant,
                      borderRadius: BorderRadius.circular(14),
                      border: Border.all(
                        color: OsiaColors.accentLight.withValues(alpha: 0.35),
                        width: 0.8,
                      ),
                    ),
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Text(
                          label,
                          style: const TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.w500,
                            color: OsiaColors.accentLight,
                          ),
                        ),
                        const SizedBox(width: 4),
                        const Icon(
                          Icons.open_in_new_rounded,
                          size: 12,
                          color: OsiaColors.accentLight,
                        ),
                      ],
                    ),
                  ),
                ),
              );
            }),
          ),
        ],
      ),
    );
  }

  Future<void> _openExternalUrl(BuildContext context, String rawUrl) async {
    final uri = Uri.tryParse(rawUrl.trim());
    if (uri == null || !(uri.isScheme('http') || uri.isScheme('https'))) {
      return;
    }
    final target = uri.toString();
    try {
      if (Platform.isLinux) {
        await Process.start('xdg-open', [target], mode: ProcessStartMode.detached);
      } else if (Platform.isMacOS) {
        await Process.start('open', [target], mode: ProcessStartMode.detached);
      } else if (Platform.isWindows) {
        await Process.start('cmd', ['/c', 'start', '', target], mode: ProcessStartMode.detached);
      }
    } catch (e) {
      if (!context.mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Could not open browser: $e')),
      );
    }
  }

  /// Interleave streamed text slices and confirmation cards in exact chronological
  /// order using each confirmation's `content_offset`, so cards stay anchored where
  /// the tool was requested and post-approval tokens stream underneath them.
  List<Widget> _buildChronologicalContentWithConfirmations(
    BuildContext context,
    ChatProvider provider,
    ChatMessage msg,
    List<Map> confirmations,
  ) {
    final widgets = <Widget>[];
    final fullText = msg.content;
    int cursor = 0;

    void addTextSlice(String slice) {
      final trimmed = slice.trim();
      if (trimmed.isEmpty) return;
      final segs = _parseTopSegments(_preprocessBareLatex(trimmed));
      for (final seg in segs) {
        if (seg is _CodeSegment) {
          widgets.add(_buildCodeBlock(context, seg));
        } else {
          widgets.add(_buildTextWithMath(context, (seg as _TextSegment).text));
        }
      }
    }

    for (final conf in confirmations) {
      final rawOffset = (conf['content_offset'] as num?)?.toInt();
      final offset = rawOffset != null
          ? rawOffset.clamp(cursor, fullText.length)
          : cursor;
      if (offset > cursor) {
        addTextSlice(fullText.substring(cursor, offset));
        cursor = offset;
      }
      widgets.add(
        Padding(
          padding: EdgeInsets.only(top: widgets.isNotEmpty ? 8 : 0),
          child: _buildConfirmationCards(context, provider, msg, [conf]),
        ),
      );
    }

    if (cursor < fullText.length) {
      addTextSlice(fullText.substring(cursor));
    }

    return widgets;
  }

  Widget _buildConfirmationCards(
    BuildContext context,
    ChatProvider provider,
    ChatMessage msg,
    List<Map> confirmations,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: confirmations.map((item) {
        final action = item['action']?.toString() ?? 'Action';
        final preview = item['preview']?.toString() ?? '';
        final status = item['status']?.toString() ?? 'pending';
        final taskId = item['task_id']?.toString() ?? '';

        final isPending = status == 'pending';
        final isApproved = status == 'approved';

        return Container(
          width: double.infinity,
          margin: const EdgeInsets.only(bottom: 10),
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: OsiaColors.surface,
            borderRadius: BorderRadius.circular(10),
            border: Border.all(
              color: isPending
                  ? OsiaColors.warn.withValues(alpha: 0.4)
                  : (isApproved
                      ? OsiaColors.statusReady.withValues(alpha: 0.3)
                      : OsiaColors.statusError.withValues(alpha: 0.3)),
              width: 1,
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              // Header
              Row(
                children: [
                  const Icon(
                    Icons.warning_amber_rounded,
                    color: OsiaColors.warn,
                    size: 18,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      'Confirm Action: $action',
                      style: const TextStyle(
                        color: OsiaColors.warn,
                        fontSize: 13,
                        fontWeight: FontWeight.bold,
                        letterSpacing: 0.3,
                      ),
                    ),
                  ),
                  if (!isPending)
                    Container(
                      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
                      decoration: BoxDecoration(
                        color: (isApproved ? OsiaColors.statusReady : OsiaColors.statusError).withValues(alpha: 0.15),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(
                          color: isApproved ? OsiaColors.statusReady : Colors.redAccent,
                          width: 0.8,
                        ),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Icon(
                            isApproved ? Icons.check_circle_outline : Icons.cancel_outlined,
                            size: 13,
                            color: isApproved ? OsiaColors.statusReady : Colors.redAccent,
                          ),
                          const SizedBox(width: 4),
                          Text(
                            isApproved ? '✓ Approved' : '✗ Denied',
                            style: TextStyle(
                              fontSize: 11,
                              fontWeight: FontWeight.bold,
                              color: isApproved ? OsiaColors.statusReady : Colors.redAccent,
                            ),
                          ),
                        ],
                      ),
                    ),
                ],
              ),
              if (preview.isNotEmpty) ...[
                const SizedBox(height: 8),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(10),
                  decoration: BoxDecoration(
                    color: OsiaColors.codeBg,
                    borderRadius: BorderRadius.circular(6),
                    border: Border.all(color: OsiaColors.divider),
                  ),
                  child: SelectableText(
                    preview,
                    style: GoogleFonts.jetBrainsMono(
                      color: OsiaColors.textPrimary,
                      fontSize: 12.5,
                      height: 1.4,
                    ),
                  ),
                ),
              ],
              if (isPending) ...[
                const SizedBox(height: 10),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    OutlinedButton.icon(
                      onPressed: () => provider.respondToToolConfirmation(msg, taskId, false),
                      icon: const Icon(Icons.close, size: 16, color: Colors.redAccent),
                      label: const Text(
                        'Deny',
                        style: TextStyle(
                          color: Colors.redAccent,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      style: OutlinedButton.styleFrom(
                        side: const BorderSide(color: Colors.redAccent),
                        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
                      ),
                    ),
                    const SizedBox(width: 10),
                    ElevatedButton.icon(
                      onPressed: () => provider.respondToToolConfirmation(msg, taskId, true),
                      icon: const Icon(Icons.check, size: 16, color: Colors.white),
                      label: const Text(
                        'Approve',
                        style: TextStyle(
                          color: Colors.white,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: OsiaColors.success,
                        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
                        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
                      ),
                    ),
                  ],
                ),
              ],
            ],
          ),
        );
      }).toList(),
    );
  }

  static final _markdownExtensionSet = md.ExtensionSet(
    md.ExtensionSet.gitHubFlavored.blockSyntaxes,
    [...md.ExtensionSet.gitHubFlavored.inlineSyntaxes, _LatexInlineSyntax()],
  );

  /// Renders a text block: display math ($$...$$, \[...\]) as scrollable blocks,
  /// and inline math ($...$, \(...\)) inline inside MarkdownBody.
  Widget _buildTextWithMath(BuildContext context, String text) {
    final parts = _parseDisplayMath(text);

    Widget buildMd(String data) => Padding(
          padding: const EdgeInsets.only(bottom: 4),
          child: MarkdownBody(
            data: data,
            // Avoid mounting hundreds of SelectableText/RenderEditable widgets per
            // frame on large streaming Markdown tables; re-enabled once done.
            selectable: !widget.message.isStreaming,
            extensionSet: _markdownExtensionSet,
            builders: {'latex': _LatexElementBuilder()},
            styleSheet: _markdownStyleSheet(),
            onTapLink: (linkText, href, title) {
              if (href != null) _openExternalUrl(context, href);
            },
          ),
        );

    if (parts.length == 1 && parts.first is _MarkdownRun) {
      return buildMd(text);
    }

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: parts.map((part) {
        if (part is _MathRun) return _buildMathWidget(part);
        final mdText = (part as _MarkdownRun).text.trim();
        if (mdText.isEmpty) return const SizedBox.shrink();
        return buildMd(mdText);
      }).toList(),
    );
  }

  Widget _buildMathWidget(_MathRun run) {
    return Padding(
      padding: EdgeInsets.symmetric(vertical: run.display ? 10 : 2),
      child: SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        child: Math.tex(
          run.tex,
          mathStyle: run.display ? MathStyle.display : MathStyle.text,
          textStyle: TextStyle(
            color: OsiaColors.textPrimary,
            fontSize: run.display ? 18 : 15.5,
          ),
          onErrorFallback: (err) => SelectableText(
            run.tex,
            style: OsiaText.mono(color: OsiaColors.accentLight),
          ),
        ),
      ),
    );
  }

  Widget _buildCodeBlock(BuildContext context, _CodeSegment seg) {
    return Container(
      width: double.infinity,
      margin: const EdgeInsets.symmetric(vertical: 8),
      decoration: BoxDecoration(
        color: OsiaColors.codeBg,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: OsiaColors.divider),
      ),
      child: Stack(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 32, 12, 12),
            child: SelectableText(
              seg.code.trimRight(),
              style: OsiaText.mono(),
            ),
          ),
          Positioned(
            top: 0,
            left: 0,
            right: 0,
            child: Container(
              padding:
                  const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
              decoration: const BoxDecoration(
                color: OsiaColors.surfaceVariant,
                borderRadius: BorderRadius.only(
                  topLeft: Radius.circular(7),
                  topRight: Radius.circular(7),
                ),
                border: Border(bottom: BorderSide(color: OsiaColors.divider)),
              ),
              child: Row(
                children: [
                  if (seg.language.isNotEmpty)
                    Text(
                      seg.language,
                      style: OsiaText.mono(
                        size: 11,
                        color: OsiaColors.textSecondary,
                      ),
                    ),
                  const Spacer(),
                  GestureDetector(
                    onTap: () {
                      Clipboard.setData(ClipboardData(text: seg.code));
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('Code copied to clipboard'),
                          behavior: SnackBarBehavior.floating,
                          duration: Duration(seconds: 2),
                        ),
                      );
                    },
                    child: Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Icon(Icons.copy_rounded,
                            size: 14,
                            color: OsiaColors.textMuted
                                .withValues(alpha: 0.8)),
                        const SizedBox(width: 4),
                        Text(
                          'Copy',
                          style: TextStyle(
                            color: OsiaColors.textMuted
                                .withValues(alpha: 0.8),
                            fontSize: 11,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  MarkdownStyleSheet _markdownStyleSheet() {
    final body = OsiaText.serif(size: 17.5);
    TextStyle h(double s) => OsiaText.serif(size: s, weight: FontWeight.w600, height: 1.35);
    return MarkdownStyleSheet(
      p: body,
      h1: h(24),
      h2: h(20),
      h3: h(17.5),
      code: OsiaText.mono(size: 13.5, color: OsiaColors.accentLight, bg: OsiaColors.surfaceVariant),
      codeblockDecoration: BoxDecoration(
        color: OsiaColors.codeBg,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: OsiaColors.divider),
      ),
      codeblockPadding: const EdgeInsets.all(12),
      tableHead: body.copyWith(fontWeight: FontWeight.w600, fontSize: 16),
      tableBody: body.copyWith(fontSize: 16),
      tableBorder: TableBorder.all(color: OsiaColors.divider, borderRadius: BorderRadius.circular(6)),
      tableCellsPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      blockquoteDecoration: const BoxDecoration(
        border: Border(left: BorderSide(color: OsiaColors.textDim, width: 2)),
      ),
      blockquotePadding: const EdgeInsets.only(left: 14, top: 2, bottom: 2),
      listBullet: body.copyWith(color: OsiaColors.textMuted),
      strong: body.copyWith(fontWeight: FontWeight.w700),
      em: body.copyWith(fontStyle: FontStyle.italic),
      a: body.copyWith(color: OsiaColors.accentLight, decoration: TextDecoration.underline),
      horizontalRuleDecoration: const BoxDecoration(
        border: Border(top: BorderSide(color: OsiaColors.divider)),
      ),
    );
  }

  void _showMessageMenu(BuildContext context, Offset position, ChatMessage msg) async {
    final provider = context.read<ChatProvider>();
    final isPinned = msg.id != null && provider.pinnedMessageId == msg.id;

    final selected = await showMenu<String>(
      context: context,
      position: RelativeRect.fromLTRB(
        position.dx,
        position.dy,
        position.dx + 1,
        position.dy + 1,
      ),
      color: OsiaColors.surface,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      items: [
        PopupMenuItem<String>(
          value: 'pin',
          child: Row(
            children: [
              Transform.rotate(
                angle: 0.785398, // 45 degrees
                child: Icon(
                  isPinned ? Icons.push_pin : Icons.push_pin_outlined,
                  color: isPinned ? OsiaColors.accent : OsiaColors.textPrimary,
                  size: 18,
                ),
              ),
              const SizedBox(width: 10),
              Text(
                isPinned ? 'Unpin Message' : 'Pin Message',
                style: TextStyle(
                  color: isPinned ? OsiaColors.accent : OsiaColors.textPrimary,
                  fontWeight: isPinned ? FontWeight.bold : FontWeight.normal,
                ),
              ),
            ],
          ),
        ),
        PopupMenuItem<String>(
          value: 'copy',
          child: Row(
            children: const [
              Icon(Icons.copy, color: OsiaColors.textPrimary, size: 18),
              SizedBox(width: 10),
              Text('Copy Text', style: TextStyle(color: OsiaColors.textPrimary)),
            ],
          ),
        ),
      ],
    );

    if (selected == 'pin' && context.mounted) {
      if (msg.id == null) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Cannot pin this message (no message ID)'),
            backgroundColor: Colors.redAccent,
          ),
        );
        return;
      }
      final err = await provider.togglePinMessage(msg.id!);
      if (!context.mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            err != null
                ? '❌ $err'
                : (isPinned ? '📌 Message unpinned' : '📌 Message pinned to context memory'),
          ),
          backgroundColor: err != null ? Colors.redAccent : OsiaColors.accent,
          duration: const Duration(seconds: 2),
        ),
      );
    } else if (selected == 'copy' && context.mounted) {
      _copyToClipboard(context, msg.content);
    }
  }

  void _copyToClipboard(BuildContext context, String content) {
    Clipboard.setData(ClipboardData(text: content));
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('Copied to clipboard'),
        behavior: SnackBarBehavior.floating,
        duration: Duration(seconds: 2),
      ),
    );
  }

  Widget _buildSystemBubble(ChatMessage msg) {
    return FadeTransition(
      opacity: _fadeAnim,
      child: Center(
        child: Container(
          margin: const EdgeInsets.symmetric(vertical: 8),
          padding:
              const EdgeInsets.symmetric(horizontal: 14, vertical: 7),
          decoration: BoxDecoration(
            color: OsiaColors.systemBg,
            borderRadius: BorderRadius.circular(6),
            border: Border.all(color: OsiaColors.systemBorder),
          ),
          child: Text(
            msg.content,
            style: const TextStyle(
              color: OsiaColors.textMuted,
              fontSize: 12,
              fontStyle: FontStyle.italic,
            ),
            textAlign: TextAlign.center,
          ),
        ),
      ),
    );
  }
}

// ── Segment models ────────────────────────────────────────────────────────────

abstract class _Segment {}

class _TextSegment extends _Segment {
  final String text;
  _TextSegment(this.text);
}

class _CodeSegment extends _Segment {
  final String language;
  final String code;
  _CodeSegment({required this.language, required this.code});
}

abstract class _InlineSegment {}

class _MarkdownRun extends _InlineSegment {
  final String text;
  _MarkdownRun(this.text);
}

class _MathRun extends _InlineSegment {
  final String tex;
  final bool display;
  _MathRun(this.tex, {required this.display});
}

/// Inline Markdown syntax for $...$ and \(...\).
class _LatexInlineSyntax extends md.InlineSyntax {
  _LatexInlineSyntax()
      : super(r'(?<!\\)(?:\$(?!\s)([^\$\n]{1,300}?)(?<!\s)\$|\\\((.+?)\\\))');

  @override
  bool onMatch(md.InlineParser parser, Match match) {
    final tex = (match.group(1) ?? match.group(2) ?? '').trim();
    if (tex.isEmpty) return false;
    parser.addNode(md.Element.text('latex', tex));
    return true;
  }
}

/// Renders inline LaTeX elements cleanly inside MarkdownBody paragraphs & lists.
class _LatexElementBuilder extends MarkdownElementBuilder {
  @override
  Widget? visitElementAfter(md.Element element, TextStyle? preferredStyle) {
    final tex = element.textContent;
    return Math.tex(
      tex,
      mathStyle: MathStyle.text,
      textStyle: (preferredStyle ?? const TextStyle(fontSize: 15.5)).copyWith(
        color: OsiaColors.textPrimary,
      ),
      onErrorFallback: (_) => Text(
        tex,
        style: OsiaText.mono(size: 13.5, color: OsiaColors.accentLight),
      ),
    );
  }
}
