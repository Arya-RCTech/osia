import 'dart:io';
import 'dart:convert';
import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';
import 'package:file_picker/file_picker.dart';
import 'package:crop_image/crop_image.dart';
import 'package:path_provider/path_provider.dart';
import '../../providers/chat_provider.dart';
import '../../theme/osia_theme.dart';

/// Chat input area with multi-line text field and send button.
///
/// - Enter → send
/// - Shift+Enter → newline
/// - Disabled while [enabled] is false (during API calls)
class MessageInput extends StatefulWidget {
  final void Function(String text, bool thinking) onSend;
  final VoidCallback? onStop;
  final bool enabled;
  final bool supportsThinking;
  final bool isGenerating;

  const MessageInput({
    super.key,
    required this.onSend,
    this.onStop,
    this.enabled = true,
    this.supportsThinking = false,
    this.isGenerating = false,
  });

  @override
  State<MessageInput> createState() => _MessageInputState();
}

class _MessageInputState extends State<MessageInput> {
  static const _clipboardChannel = MethodChannel('osia/clipboard');
  final _controller = TextEditingController();
  late final FocusNode _focusNode;
  bool _hasText = false;
  bool _isThinking = false;

  @override
  void initState() {
    super.initState();
    _focusNode = FocusNode(
      onKeyEvent: (node, event) {
        if (event is KeyDownEvent) {
          final ctrl = HardwareKeyboard.instance.isControlPressed ||
              HardwareKeyboard.instance.isMetaPressed;
          if (ctrl && event.logicalKey == LogicalKeyboardKey.keyV) {
            _handlePaste();
            return KeyEventResult.handled;
          }
          if (ctrl && event.logicalKey == LogicalKeyboardKey.enter) {
            _send();
            return KeyEventResult.handled;
          }
        }
        return KeyEventResult.ignored;
      },
    );
    _controller.addListener(() {
      final hasText = _controller.text.trim().isNotEmpty;
      if (hasText != _hasText) {
        setState(() => _hasText = hasText);
        if (hasText) {
          context.read<ChatProvider>().triggerPreload();
        }
      }
    });
  }

  @override
  void dispose() {
    _controller.dispose();
    _focusNode.dispose();
    super.dispose();
  }

  void _send() {
    final text = _controller.text.trim();
    final provider = context.read<ChatProvider>();
    final hasAttach = provider.stagedAttachments.isNotEmpty;
    final hasImages = provider.stagedAttachments.any((a) =>
        ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp'].contains(a.file.path.split('.').last.toLowerCase()));
    
    // Allow send if there's text OR any attachment
    if ((text.isEmpty && !hasAttach) || !widget.enabled || provider.isUploadingAttachment) return;
    
    if (hasImages && !provider.isSelectedModelMultimodal) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Please select a vision capable model'),
          backgroundColor: Colors.redAccent,
          duration: Duration(seconds: 2),
        ),
      );
      return;
    }
    
    widget.onSend(text, _isThinking);
    _controller.clear();
    provider.clearStagedImages();
    _focusNode.requestFocus();
  }

  /// Handle Ctrl+V: if the system clipboard holds an image (Linux Wayland/X11),
  /// save it to a temp file and stage it; otherwise fall back to normal text paste.
  Future<void> _handlePaste() async {
    final provider = context.read<ChatProvider>();
    final imageFile = await _readClipboardImage();
    if (imageFile != null) {
      if (!mounted) return;
      if (!provider.isSelectedModelMultimodal) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(
            content: Text('Please select a vision capable model to paste images'),
            backgroundColor: OsiaColors.statusError,
            duration: Duration(seconds: 2),
          ),
        );
        return;
      }
      final maxAllowed = provider.isSelectedModelLocal ? 2 : 3;
      if (provider.stagedAttachments.length >= maxAllowed) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Maximum $maxAllowed attachments allowed')),
        );
        return;
      }
      provider.addStagedAttachments([imageFile]);
      return;
    }

    // Fall back to standard plain-text paste at current cursor/selection
    final clip = await Clipboard.getData(Clipboard.kTextPlain);
    final pasteText = clip?.text;
    if (pasteText == null || pasteText.isEmpty || !mounted) return;
    final val = _controller.value;
    final sel = val.selection;
    final start = sel.isValid ? sel.start : val.text.length;
    final end = sel.isValid ? sel.end : val.text.length;
    final nextText = val.text.replaceRange(start, end, pasteText);
    _controller.value = TextEditingValue(
      text: nextText,
      selection: TextSelection.collapsed(offset: start + pasteText.length),
    );
  }

  String _detectImageExt(List<int> bytes) {
    if (bytes.length >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF) {
      return 'jpg';
    }
    if (bytes.length >= 12 &&
        bytes[0] == 0x52 && bytes[1] == 0x49 && bytes[2] == 0x46 && bytes[3] == 0x46 &&
        bytes[8] == 0x57 && bytes[9] == 0x45 && bytes[10] == 0x42 && bytes[11] == 0x50) {
      return 'webp';
    }
    if (bytes.length >= 6 && bytes[0] == 0x47 && bytes[1] == 0x49 && bytes[2] == 0x46) {
      return 'gif';
    }
    if (bytes.length >= 2 && bytes[0] == 0x42 && bytes[1] == 0x4D) {
      return 'bmp';
    }
    return 'png';
  }

  Future<File?> _readClipboardImage() async {
    if (!Platform.isLinux && !Platform.isWindows) return null;
    try {
      List<int>? bytes;
      String ext = 'png';

      // 0. Native clipboard channel (GTK3 on Linux X11/Wayland, Win32 on Windows)
      try {
        final nativeBytes = await _clipboardChannel.invokeMethod<Uint8List>('getClipboardImage');
        if (nativeBytes != null && nativeBytes.isNotEmpty) {
          bytes = nativeBytes;
          ext = _detectImageExt(bytes);
        }
      } catch (_) {}

      // 1-2. Linux-only CLI fallbacks (Wayland wl-paste / X11 xclip)
      if (Platform.isLinux) {
        if (bytes == null && Platform.environment['WAYLAND_DISPLAY'] != null) {
          final typesRes = await Process.run('wl-paste', ['--list-types']);
          if (typesRes.exitCode == 0) {
            final types = typesRes.stdout.toString().split('\n').map((s) => s.trim()).toList();
            final mime = types.firstWhere(
              (t) => t == 'image/png' || t == 'image/jpeg' || t == 'image/webp',
              orElse: () => '',
            );
            if (mime.isNotEmpty) {
              final imgRes = await Process.run('wl-paste', ['--type', mime], stdoutEncoding: null);
              if (imgRes.exitCode == 0 && imgRes.stdout is List<int> && (imgRes.stdout as List<int>).isNotEmpty) {
                bytes = imgRes.stdout as List<int>;
                ext = mime == 'image/jpeg' ? 'jpg' : (mime == 'image/webp' ? 'webp' : 'png');
              }
            }
          }
        }

        if (bytes == null) {
          final typesRes = await Process.run('xclip', ['-selection', 'clipboard', '-t', 'TARGETS', '-o']);
          if (typesRes.exitCode == 0) {
            final types = typesRes.stdout.toString().split('\n').map((s) => s.trim()).toList();
            final mime = types.firstWhere(
              (t) => t == 'image/png' || t == 'image/jpeg' || t == 'image/webp',
              orElse: () => '',
            );
            if (mime.isNotEmpty) {
              final imgRes = await Process.run(
                'xclip',
                ['-selection', 'clipboard', '-t', mime, '-o'],
                stdoutEncoding: null,
              );
              if (imgRes.exitCode == 0 && imgRes.stdout is List<int> && (imgRes.stdout as List<int>).isNotEmpty) {
                bytes = imgRes.stdout as List<int>;
                ext = mime == 'image/jpeg' ? 'jpg' : (mime == 'image/webp' ? 'webp' : 'png');
              }
            }
          }
        }
      }

      if (bytes == null || bytes.isEmpty) return null;
      final tempDir = await getTemporaryDirectory();
      final outFile = File('${tempDir.path}${Platform.pathSeparator}clipboard_${DateTime.now().millisecondsSinceEpoch}.$ext');
      await outFile.writeAsBytes(bytes);
      return outFile;
    } catch (_) {
      return null;
    }
  }

  Future<void> _pickImages() async {
    final provider = context.read<ChatProvider>();
    final maxAllowed = provider.isSelectedModelLocal ? 2 : 3;
    final currentCount = provider.stagedAttachments.length;
    if (currentCount >= maxAllowed) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Maximum $maxAllowed images allowed')),
      );
      return;
    }
    
    final result = await FilePicker.platform.pickFiles(
      type: FileType.image,
      allowMultiple: true,
    );
    
    if (result != null && result.paths.isNotEmpty) {
      List<File> files = result.paths.where((p) => p != null).map((p) => File(p!)).toList();
      provider.addStagedAttachments(files);
    }
  }

  Future<void> _pickFiles() async {
    final provider = context.read<ChatProvider>();
    List<String> extList = ['txt', 'md', 'py', 'json', 'csv', 'js', 'dart', 'html', 'css', 'yaml', 'yml', 'c', 'cpp', 'java', 'go', 'rs', 'sh', 'pdf', 'docx', 'pptx', 'xlsx'];
    try {
      for (final relPath in ['config/extensions.json', '../config/extensions.json']) {
        final file = File(relPath);
        if (await file.exists()) {
          final content = await file.readAsString();
          final map = jsonDecode(content);
          extList = List<String>.from(map['allowed_extensions']);
          break;
        }
      }
    } catch (e) {
      debugPrint('Could not load extensions.json: $e');
    }

    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: extList,
      allowMultiple: true,
    );
    
    if (result != null && result.paths.isNotEmpty) {
      List<File> files = result.paths.where((p) => p != null).map((p) => File(p!)).toList();
      provider.addStagedAttachments(files);
    }
  }

  Future<void> _cropImage(int index, File file) async {
    final controller = CropController(
      aspectRatio: null,
    );

    final croppedBytes = await showDialog<Uint8List?>(
      context: context,
      builder: (context) {
        return Dialog(
          backgroundColor: OsiaColors.background,
          child: Container(
            width: 600,
            height: 600,
            padding: const EdgeInsets.all(16.0),
            child: Column(
              children: [
                Expanded(
                  child: CropImage(
                    image: Image.file(file),
                    controller: controller,
                  ),
                ),
                const SizedBox(height: 16),
                Row(
                  mainAxisAlignment: MainAxisAlignment.end,
                  children: [
                    TextButton(
                      onPressed: () => Navigator.of(context).pop(null),
                      child: const Text('Cancel', style: TextStyle(color: Colors.white70)),
                    ),
                    const SizedBox(width: 8),
                    ElevatedButton(
                      style: ElevatedButton.styleFrom(backgroundColor: OsiaColors.accent),
                      onPressed: () async {
                        final ui.Image bitmap = await controller.croppedBitmap();
                        final ByteData? data = await bitmap.toByteData(format: ui.ImageByteFormat.png);
                        if (!context.mounted) return;
                        Navigator.of(context).pop(data?.buffer.asUint8List());
                      },
                      child: const Text('Crop', style: TextStyle(color: Colors.white)),
                    ),
                  ],
                ),
              ],
            ),
          ),
        );
      },
    );

    if (croppedBytes != null && mounted) {
      final tempDir = await getTemporaryDirectory();
      final tempFile = File('${tempDir.path}/cropped_${DateTime.now().millisecondsSinceEpoch}.png');
      await tempFile.writeAsBytes(croppedBytes);
      if (!mounted) return;
      context.read<ChatProvider>().updateStagedImageFile(index, tempFile);
    }
  }

  String _formatTokenCount(int? tokens) {
    if (tokens == null || tokens <= 0) return 'calc...';
    if (tokens >= 1000) {
      return '~${(tokens / 1000).toStringAsFixed(1)}k tok';
    }
    return '~$tokens tok';
  }

  @override
  Widget build(BuildContext context) {
    final size = MediaQuery.of(context).size;
    double w = size.width;
    double h = size.height;
    if (w <= 0) w = 800;
    if (h <= 0) h = 600;
    final aspect = w / h;
    double maxWidth;
    if (aspect > 2.2) {
      maxWidth = w * 0.65 > 1400 ? 1400 : w * 0.65;
    } else if (aspect > 1.9) {
      maxWidth = w * 0.70 > 1300 ? 1300 : w * 0.70;
    } else if (aspect > 1.5) {
      maxWidth = w * 0.75 > 1200 ? 1200 : w * 0.75;
    } else if (aspect > 1.2) {
      maxWidth = w * 0.80 > 1000 ? 1000 : w * 0.80;
    } else {
      maxWidth = w * 0.90 > 900 ? 900 : w * 0.90;
    }

    final isDesktop = MediaQuery.of(context).size.width > 700;

    return Center(
      child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: maxWidth),
        child: Container(
          color: Colors.transparent,
          padding: EdgeInsets.symmetric(
            horizontal: isDesktop ? 24.0 : 16.0,
            vertical: 8.0,
          ),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
          // Attachment Preview Bar with Privacy Mode Toggle
          Consumer<ChatProvider>(
            builder: (context, provider, child) {
              if (provider.stagedAttachments.isEmpty) return const SizedBox.shrink();
              final hasDocuments = provider.stagedAttachments.any((a) {
                final ext = a.file.path.split('.').last.toLowerCase();
                return !['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);
              });

              return Container(
                margin: const EdgeInsets.only(bottom: 8),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    SizedBox(
                      height: 84,
                      child: ListView.builder(
                        scrollDirection: Axis.horizontal,
                        itemCount: provider.stagedAttachments.length,
                        itemBuilder: (context, index) {
                          final attachment = provider.stagedAttachments[index];
                          final ext = attachment.file.path.split('.').last.toLowerCase();
                          final isImage = ['jpg', 'jpeg', 'png', 'gif', 'webp'].contains(ext);

                          return Stack(
                            children: [
                              Container(
                                margin: const EdgeInsets.only(right: 10, top: 10),
                                decoration: BoxDecoration(
                                  color: isImage ? Colors.transparent : OsiaColors.surfaceVariant,
                                  borderRadius: BorderRadius.circular(8),
                                  border: Border.all(
                                    color: isImage ? OsiaColors.divider : OsiaColors.accent.withValues(alpha: 0.3),
                                  ),
                                ),
                                child: ClipRRect(
                                  borderRadius: BorderRadius.circular(8),
                                  child: isImage
                                      ? Stack(
                                          children: [
                                            Image.file(
                                              attachment.file,
                                              width: 64,
                                              height: 64,
                                              fit: BoxFit.cover,
                                            ),
                                            Positioned(
                                              bottom: 0,
                                              left: 0,
                                              right: 0,
                                              child: Container(
                                                padding: const EdgeInsets.symmetric(vertical: 1),
                                                color: Colors.black87,
                                                child: Text(
                                                  _formatTokenCount(attachment.approxTokens ?? 560),
                                                  style: const TextStyle(
                                                    fontSize: 8,
                                                    color: Colors.white,
                                                    fontWeight: FontWeight.bold,
                                                  ),
                                                  textAlign: TextAlign.center,
                                                ),
                                              ),
                                            ),
                                          ],
                                        )
                                      : Container(
                                          width: 114,
                                          height: 64,
                                          padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 4),
                                          child: Column(
                                            mainAxisAlignment: MainAxisAlignment.center,
                                            children: [
                                              Row(
                                                mainAxisAlignment: MainAxisAlignment.center,
                                                children: [
                                                  Container(
                                                    padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 1.5),
                                                    decoration: BoxDecoration(
                                                      color: OsiaColors.accent.withValues(alpha: 0.15),
                                                      borderRadius: BorderRadius.circular(4),
                                                      border: Border.all(
                                                        color: OsiaColors.accent.withValues(alpha: 0.4),
                                                        width: 0.5,
                                                      ),
                                                    ),
                                                    child: Text(
                                                      (attachment.extension ?? ext).toUpperCase(),
                                                      style: const TextStyle(
                                                        fontSize: 9.5,
                                                        fontWeight: FontWeight.bold,
                                                        color: OsiaColors.accent,
                                                      ),
                                                      overflow: TextOverflow.ellipsis,
                                                    ),
                                                  ),
                                                  const SizedBox(width: 4),
                                                  Flexible(
                                                    child: Text(
                                                      _formatTokenCount(attachment.approxTokens),
                                                      style: const TextStyle(
                                                        fontSize: 8.5,
                                                        fontWeight: FontWeight.w500,
                                                        color: OsiaColors.textPrimary,
                                                      ),
                                                      textAlign: TextAlign.center,
                                                      maxLines: 1,
                                                      overflow: TextOverflow.ellipsis,
                                                    ),
                                                  ),
                                                ],
                                              ),
                                              const SizedBox(height: 4),
                                              if (attachment.isIndexing)
                                                Container(
                                                  padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
                                                  decoration: BoxDecoration(
                                                    color: OsiaColors.accent.withValues(alpha: 0.15),
                                                    borderRadius: BorderRadius.circular(4),
                                                    border: Border.all(
                                                      color: OsiaColors.accent.withValues(alpha: 0.4),
                                                      width: 0.5,
                                                    ),
                                                  ),
                                                  child: const Row(
                                                    mainAxisSize: MainAxisSize.min,
                                                    children: [
                                                      SizedBox(
                                                        width: 8,
                                                        height: 8,
                                                        child: CircularProgressIndicator(
                                                          strokeWidth: 1.2,
                                                          valueColor: AlwaysStoppedAnimation<Color>(OsiaColors.accentLight),
                                                        ),
                                                      ),
                                                      SizedBox(width: 4),
                                                      Text(
                                                        'Indexing...',
                                                        style: TextStyle(
                                                          fontSize: 8.5,
                                                          fontWeight: FontWeight.bold,
                                                          color: OsiaColors.accentLight,
                                                        ),
                                                      ),
                                                    ],
                                                  ),
                                                )
                                              else if (attachment.docTier == 'medium')
                                                Tooltip(
                                                  message: 'Verbatim: send full document (3 turns) | RAG: index and retrieve relevant sections',
                                                  child: InkWell(
                                                    onTap: () => provider.toggleAttachmentRagMode(index),
                                                    borderRadius: BorderRadius.circular(10),
                                                    child: Container(
                                                      height: 20,
                                                      decoration: BoxDecoration(
                                                        color: OsiaColors.surface,
                                                        borderRadius: BorderRadius.circular(10),
                                                        border: Border.all(
                                                          color: OsiaColors.divider,
                                                          width: 0.5,
                                                        ),
                                                      ),
                                                      child: Row(
                                                        mainAxisSize: MainAxisSize.min,
                                                        children: [
                                                          Container(
                                                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                                            decoration: BoxDecoration(
                                                              color: !attachment.useRagMode ? OsiaColors.accent : Colors.transparent,
                                                              borderRadius: BorderRadius.circular(9),
                                                            ),
                                                            child: Text(
                                                              'Verbatim',
                                                              style: TextStyle(
                                                                fontSize: 8,
                                                                fontWeight: !attachment.useRagMode ? FontWeight.bold : FontWeight.w500,
                                                                color: !attachment.useRagMode ? Colors.white : OsiaColors.textDim,
                                                              ),
                                                            ),
                                                          ),
                                                          Container(
                                                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                                            decoration: BoxDecoration(
                                                              color: attachment.useRagMode ? OsiaColors.accent : Colors.transparent,
                                                              borderRadius: BorderRadius.circular(9),
                                                            ),
                                                            child: Text(
                                                              'RAG',
                                                              style: TextStyle(
                                                                fontSize: 8,
                                                                fontWeight: attachment.useRagMode ? FontWeight.bold : FontWeight.w500,
                                                                color: attachment.useRagMode ? Colors.white : OsiaColors.textDim,
                                                              ),
                                                            ),
                                                          ),
                                                        ],
                                                      ),
                                                    ),
                                                  ),
                                                )
                                              else if (attachment.docTier == 'large')
                                                Tooltip(
                                                  message: 'Large document: Automatically indexed for RAG retrieval',
                                                  child: Container(
                                                    padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                                                    decoration: BoxDecoration(
                                                      color: OsiaColors.accent.withValues(alpha: 0.15),
                                                      borderRadius: BorderRadius.circular(4),
                                                      border: Border.all(
                                                        color: OsiaColors.accent.withValues(alpha: 0.4),
                                                        width: 0.5,
                                                      ),
                                                    ),
                                                    child: Text(
                                                      attachment.isIndexed ? '⚡ RAG INDEXED' : '⚡ RAG',
                                                      style: const TextStyle(
                                                        fontSize: 8,
                                                        fontWeight: FontWeight.bold,
                                                        color: OsiaColors.accentLight,
                                                        letterSpacing: 0.2,
                                                      ),
                                                    ),
                                                  ),
                                                )
                                              else
                                                const Text(
                                                  'Verbatim',
                                                  style: TextStyle(
                                                    fontSize: 8.5,
                                                    fontWeight: FontWeight.w500,
                                                    color: OsiaColors.textDim,
                                                  ),
                                                ),
                                            ],
                                          ),
                                        ),
                                ),
                              ),
                              if (attachment.isUploading)
                                Positioned.fill(
                                  child: Container(
                                    margin: const EdgeInsets.only(right: 10, top: 10),
                                    decoration: BoxDecoration(
                                      color: Colors.black54,
                                      borderRadius: BorderRadius.circular(8),
                                    ),
                                    child: const Center(
                                      child: SizedBox(
                                        width: 24,
                                        height: 24,
                                        child: CircularProgressIndicator(
                                          strokeWidth: 2,
                                          valueColor: AlwaysStoppedAnimation<Color>(Colors.white),
                                        ),
                                      ),
                                    ),
                                  ),
                                ),
                              Positioned(
                                right: 2,
                                top: 2,
                                child: InkWell(
                                  onTap: () => provider.removeStagedImage(index),
                                  child: Container(
                                    padding: const EdgeInsets.all(4),
                                    decoration: const BoxDecoration(
                                      color: Colors.black87,
                                      shape: BoxShape.circle,
                                    ),
                                    child: const Icon(Icons.close, size: 14, color: Colors.white),
                                  ),
                                ),
                              ),
                              if (!attachment.isUploading && isImage)
                                Positioned(
                                  left: 2,
                                  bottom: 2,
                                  child: InkWell(
                                    onTap: () => _cropImage(index, attachment.file),
                                    child: Container(
                                      padding: const EdgeInsets.all(4),
                                      decoration: const BoxDecoration(
                                        color: Colors.black87,
                                        shape: BoxShape.circle,
                                      ),
                                      child: const Icon(Icons.crop, size: 14, color: Colors.white),
                                    ),
                                  ),
                                ),
                            ],
                          );
                        },
                      ),
                    ),
                    if (hasDocuments)
                      Padding(
                        padding: const EdgeInsets.only(top: 6.0, left: 2.0),
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: [
                            Icon(
                              provider.privacyMode ? Icons.shield : Icons.cloud_outlined,
                              size: 14,
                              color: provider.privacyMode ? OsiaColors.accent : OsiaColors.textDim,
                            ),
                            const SizedBox(width: 6),
                            Text(
                              provider.privacyMode ? "Local Privacy: ON" : "Local Privacy: OFF",
                              style: TextStyle(
                                fontSize: 11,
                                fontWeight: FontWeight.w600,
                                color: provider.privacyMode ? OsiaColors.accent : OsiaColors.textDim,
                              ),
                            ),
                            const SizedBox(width: 8),
                            SizedBox(
                              height: 20,
                              width: 32,
                              child: FittedBox(
                                fit: BoxFit.contain,
                                child: Switch(
                                  value: provider.privacyMode,
                                  activeThumbColor: OsiaColors.accent,
                                  onChanged: (val) => provider.togglePrivacyMode(),
                                ),
                              ),
                            ),
                            const SizedBox(width: 6),
                            InkWell(
                              onTap: () {
                                showDialog(
                                  context: context,
                                  builder: (context) => AlertDialog(
                                    backgroundColor: OsiaColors.surface,
                                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                                    title: Row(
                                      children: const [
                                        Icon(Icons.privacy_tip_outlined, color: OsiaColors.accent, size: 20),
                                        SizedBox(width: 8),
                                        Text('Document Privacy Mode', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.bold)),
                                      ],
                                    ),
                                    content: const Text(
                                      'Default is ON (Local-First):\n\n'
                                      '• When ON: Document parsing is strictly executed locally on your device using Docling, pdfplumber, and PyMuPDF. No document bytes leave your computer.\n\n'
                                      '• When OFF: If a complex document or scanned PDF encounters difficulty locally, it can securely use cloud parsing (LlamaParse) if configured in your .env.',
                                      style: TextStyle(color: OsiaColors.textPrimary, fontSize: 13, height: 1.5),
                                    ),
                                    actions: [
                                      TextButton(
                                        onPressed: () => Navigator.of(context).pop(),
                                        child: const Text('Got it', style: TextStyle(color: OsiaColors.accent)),
                                      ),
                                    ],
                                  ),
                                );
                              },
                              borderRadius: BorderRadius.circular(12),
                              child: Padding(
                                padding: const EdgeInsets.all(2.0),
                                child: Icon(
                                  Icons.info_outline,
                                  size: 15,
                                  color: OsiaColors.textDim,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                  ],
                ),
              );
            },
          ),
          Row(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              // Attachment Clip Button
              Padding(
                padding: const EdgeInsets.only(right: 8.0, bottom: 4.0),
                child: PopupMenuButton<String>(
                  icon: const Icon(Icons.attach_file, color: OsiaColors.textDim),
                  color: OsiaColors.surfaceVariant,
                  shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
                  offset: const Offset(0, -100),
                  onSelected: (value) {
                    if (value == 'photo') {
                      _pickImages();
                    } else if (value == 'file') {
                      _pickFiles();
                    }
                  },
                  itemBuilder: (context) => [
                    PopupMenuItem(
                      value: 'photo',
                      child: Row(
                        children: const [
                          Icon(Icons.photo_library, color: OsiaColors.accent, size: 20),
                          SizedBox(width: 10),
                          Text('Upload Photo', style: TextStyle(color: OsiaColors.textPrimary)),
                        ],
                      ),
                    ),
                    PopupMenuItem(
                      value: 'file',
                      child: Row(
                        children: const [
                          Icon(Icons.insert_drive_file, color: OsiaColors.accent, size: 20),
                          SizedBox(width: 10),
                          Text('Upload File', style: TextStyle(color: OsiaColors.textPrimary)),
                        ],
                      ),
                    ),
                  ],
                ),
              ),
              Expanded(
                child: CallbackShortcuts(
                  bindings: {
                    const SingleActivator(LogicalKeyboardKey.enter, control: true): _send,
                    const SingleActivator(LogicalKeyboardKey.keyV, control: true): _handlePaste,
                  },
                  child: TextField(
                    controller: _controller,
                    focusNode: _focusNode,
                    enabled: widget.enabled,
                    maxLines: 6,
                    minLines: 1,
                    autofocus: true,
                    style: const TextStyle(
                      color: OsiaColors.textPrimary,
                      fontSize: 14,
                    ),
                    decoration: InputDecoration(
                      hintText: 'Message Osia',
                      hintMaxLines: 1,
                      hintStyle: TextStyle(
                        color: OsiaColors.textDim,
                      ),
                      filled: true,
                      fillColor: OsiaColors.surface,
                      contentPadding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 12,
                      ),
                      border: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide: const BorderSide(color: OsiaColors.divider),
                      ),
                      enabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide: const BorderSide(color: OsiaColors.divider),
                      ),
                      focusedBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide:
                            const BorderSide(color: OsiaColors.accent),
                      ),
                      disabledBorder: OutlineInputBorder(
                        borderRadius: BorderRadius.circular(12),
                        borderSide: BorderSide(
                          color: OsiaColors.divider.withValues(alpha: 0.5),
                        ),
                      ),
                    ),
                    cursorColor: OsiaColors.accent,
                    textInputAction: TextInputAction.newline,
                    contextMenuBuilder: (context, editableTextState) {
                      final items = List<ContextMenuButtonItem>.from(
                        editableTextState.contextMenuButtonItems,
                      );
                      final pasteIdx = items.indexWhere(
                        (item) => item.type == ContextMenuButtonType.paste,
                      );
                      final customPaste = ContextMenuButtonItem(
                        type: ContextMenuButtonType.paste,
                        onPressed: () {
                          editableTextState.hideToolbar();
                          _handlePaste();
                        },
                      );
                      if (pasteIdx >= 0) {
                        items[pasteIdx] = customPaste;
                      } else {
                        items.add(customPaste);
                      }
                      return AdaptiveTextSelectionToolbar.buttonItems(
                        anchors: editableTextState.contextMenuAnchors,
                        buttonItems: items,
                      );
                    },
                  ),
                ),
              ),
          const SizedBox(width: 10),
          if (widget.supportsThinking)
            Padding(
              padding: const EdgeInsets.only(right: 10, bottom: 4),
              child: FilterChip(
                label: const Text('Think'),
                selected: _isThinking,
                showCheckmark: false,
                visualDensity: VisualDensity.compact,
                onSelected: widget.enabled ? (val) {
                  setState(() => _isThinking = val);
                } : null,
                selectedColor: OsiaColors.accent.withValues(alpha: 0.2),
                checkmarkColor: OsiaColors.accent,
                labelStyle: TextStyle(
                  color: _isThinking ? OsiaColors.accent : OsiaColors.textDim,
                  fontSize: 12,
                ),
                backgroundColor: Colors.transparent,
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12),
                  side: BorderSide(
                    color: _isThinking ? OsiaColors.accent : OsiaColors.divider,
                  ),
                ),
              ),
            ),
          Consumer<ChatProvider>(
            builder: (context, provider, child) {
              final isUploading = provider.isUploadingAttachment;
              final hasContent = _hasText || provider.stagedAttachments.isNotEmpty;
              final canSend = (hasContent && widget.enabled && !isUploading);
              final isActive = widget.isGenerating || canSend;

              return AnimatedOpacity(
                duration: const Duration(milliseconds: 200),
                opacity: isActive ? 1.0 : 0.4,
                child: Material(
                  color: Colors.transparent,
                  child: InkWell(
                    customBorder: const CircleBorder(),
                    onTap: widget.isGenerating 
                        ? widget.onStop 
                        : (canSend ? _send : null),
                    child: Container(
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        gradient: isActive
                            ? LinearGradient(
                                colors: widget.isGenerating 
                                    ? [Colors.redAccent, Colors.red]
                                    : [OsiaColors.accent, OsiaColors.accentLight],
                                begin: Alignment.topLeft,
                                end: Alignment.bottomRight,
                              )
                            : null,
                        color: isActive
                            ? null
                            : OsiaColors.surfaceVariant,
                      ),
                      child: Icon(
                        widget.isGenerating ? Icons.stop_rounded : Icons.send_rounded,
                        size: 20,
                        color: Colors.white,
                      ),
                    ),
                  ),
                ),
              );
            },
          ),
        ],
      ),
            ],
          ),
        ),
      ),
    );
  }
}
