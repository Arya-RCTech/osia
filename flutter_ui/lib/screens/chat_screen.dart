import 'dart:math';
import 'dart:io';
import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:desktop_drop/desktop_drop.dart';
import '../providers/chat_provider.dart';
import '../theme/osia_theme.dart';
import 'widgets/chat_bubble.dart';
import 'widgets/message_input.dart';
import 'widgets/thread_sidebar.dart';
import 'widgets/top_bar.dart';

/// Main chat screen — responsive layout with top bar, bubble list, and input.
class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final ScrollController _scrollController = ScrollController();
  bool _sidebarOpen = false;
  int? _lastScrolledThreadId;
  int _lastScrolledMsgCount = 0;
  double _sidebarScale = 1.0; // current width is minimum; extendable up to +25%
  static const _scaleMin = 1.0, _scaleMax = 1.25;
  bool _resizing = false;
  bool _ctrlDown = false;
  final ValueNotifier<double> _distFromBottom = ValueNotifier(0);

  @override
  void initState() {
    super.initState();
    _scrollController.addListener(_onScroll);
    HardwareKeyboard.instance.addHandler(_onKey);
  }

  void _onScroll() {
    if (!_scrollController.hasClients) return;
    final p = _scrollController.position;
    _distFromBottom.value = p.maxScrollExtent - p.pixels;
  }

  bool _onKey(KeyEvent e) {
    final down = HardwareKeyboard.instance.isControlPressed;
    if (down != _ctrlDown && mounted) setState(() => _ctrlDown = down);
    if (e is KeyDownEvent && down) {
      if (e.logicalKey == LogicalKeyboardKey.digit0) { OsiaZoom.reset(); return true; }
      if (e.logicalKey == LogicalKeyboardKey.equal || e.logicalKey == LogicalKeyboardKey.add) { OsiaZoom.nudge(OsiaZoom.step); return true; }
      if (e.logicalKey == LogicalKeyboardKey.minus) { OsiaZoom.nudge(-OsiaZoom.step); return true; }
    }
    return false;
  }

  @override
  void dispose() {
    HardwareKeyboard.instance.removeHandler(_onKey);
    _scrollController.dispose();
    _distFromBottom.dispose();
    super.dispose();
  }

  void _scrollToBottom({bool instant = false}) {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        final target = _scrollController.position.maxScrollExtent;
        if (instant) {
          if ((target - _scrollController.position.pixels).abs() > 1.0) {
            _scrollController.jumpTo(target);
          }
        } else {
          _scrollController.animateTo(
            target,
            duration: const Duration(milliseconds: 300),
            curve: Curves.easeOut,
          );
        }
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final provider = context.watch<ChatProvider>();
    final width = MediaQuery.of(context).size.width;
    final overlay = width < 800; // narrow window: sidebar is a drawer over the chat
    final drawerW = width < 340 ? width * 0.85 : 300.0 * _sidebarScale;
    final sidebarW = 280.0 * _sidebarScale;

    // Only auto-scroll on thread change, new message added, or while streaming near the bottom.
    final threadChanged = provider.activeThreadId != _lastScrolledThreadId;
    final msgCountChanged = provider.messages.length != _lastScrolledMsgCount;
    final nearBottom = !_scrollController.hasClients ||
        (_scrollController.position.maxScrollExtent - _scrollController.position.pixels) < 120;
    if (provider.messages.isNotEmpty &&
        (threadChanged || msgCountChanged || (provider.isGenerating && nearBottom))) {
      _lastScrolledThreadId = provider.activeThreadId;
      _lastScrolledMsgCount = provider.messages.length;
      _scrollToBottom(instant: provider.isGenerating && !threadChanged && !msgCountChanged);
    } else if (provider.messages.isEmpty) {
      _lastScrolledThreadId = provider.activeThreadId;
      _lastScrolledMsgCount = 0;
    }

    // Main content area (always present)
    final mainContent = Column(
      children: [
        // ── Top bar ──
        Row(
          children: [
            if (!_sidebarOpen)
              Padding(
                padding: const EdgeInsets.only(left: 8),
                child: IconButton(
                  icon: const Icon(Icons.menu_rounded, size: 20),
                  color: OsiaColors.textMuted,
                  onPressed: () => setState(() => _sidebarOpen = true),
                  tooltip: 'Open threads',
                ),
              ),
            const Expanded(child: TopBar()),
          ],
        ),
        // ── Chat area ──
        Expanded(
          child: _buildChatArea(context, provider),
        ),
        // ── Input ──
        MessageInput(
          enabled: !provider.isGenerating,
          isGenerating: provider.isGenerating,
          supportsThinking: provider.supportsThinking,
          onSend: (text, thinking) {
            provider.sendMessage(text, thinking: thinking);
            _scrollToBottom();
          },
          onStop: () {
            provider.stopGeneration();
          },
        ),
      ],
    );

    return Listener(
      onPointerSignal: (e) {
        if (e is PointerScrollEvent && HardwareKeyboard.instance.isControlPressed) {
          OsiaZoom.nudge(e.scrollDelta.dy < 0 ? OsiaZoom.step : -OsiaZoom.step);
        }
      },
      child: DropTarget(
      onDragDone: (details) {
        const imgExt = ['.jpg', '.jpeg', '.png', '.webp'];
        var files = details.files.map((x) => File(x.path)).toList();
        final hasImg = files.any((f) => imgExt.any(f.path.toLowerCase().endsWith));
        if (hasImg && !provider.isSelectedModelMultimodal) {
          ScaffoldMessenger.of(context).showSnackBar(
            const SnackBar(content: Text('Images skipped: select a vision capable model')),
          );
          files = files.where((f) => !imgExt.any(f.path.toLowerCase().endsWith)).toList();
        }
        final room = (provider.isSelectedModelLocal ? 2 : 3) - provider.stagedAttachments.length;
        if (files.length > room) {
          ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(content: Text('Attachment limit reached (${provider.isSelectedModelLocal ? 2 : 3})')),
          );
        }
        if (room > 0 && files.isNotEmpty) provider.addStagedAttachments(files.take(room).toList());
      },
      child: Scaffold(
        backgroundColor: OsiaColors.background,
        body: Stack(
          children: [
            Row(
              children: [
                if (!overlay)
                  AnimatedContainer(
                    duration: Duration(milliseconds: _resizing ? 0 : 260),
                    curve: Curves.easeOutCubic,
                    width: _sidebarOpen ? sidebarW : 0,
                    clipBehavior: Clip.hardEdge,
                    decoration: const BoxDecoration(),
                    child: OverflowBox(
                      alignment: Alignment.centerLeft,
                      minWidth: sidebarW,
                      maxWidth: sidebarW,
                      child: ThreadSidebar(width: sidebarW, overlay: false, onClose: _closeSidebar),
                    ),
                  ),
                Expanded(child: mainContent),
              ],
            ),
            if (overlay) ...[
              // Scrim
              IgnorePointer(
                ignoring: !_sidebarOpen,
                child: GestureDetector(
                  onTap: _closeSidebar,
                  child: AnimatedOpacity(
                    duration: const Duration(milliseconds: 220),
                    opacity: _sidebarOpen ? 1 : 0,
                    child: Container(color: Colors.black54),
                  ),
                ),
              ),
              // Drawer
              AnimatedPositioned(
                duration: Duration(milliseconds: _resizing ? 0 : 260),
                curve: Curves.easeOutCubic,
                top: 0,
                bottom: 0,
                left: _sidebarOpen ? 0 : -drawerW,
                width: drawerW,
                child: ThreadSidebar(width: drawerW, overlay: true, onClose: _closeSidebar),
              ),
            ],
            if (_sidebarOpen && (!overlay || width >= 340))
              Positioned(
                top: 0,
                bottom: 0,
                left: (overlay ? drawerW : sidebarW) - 5,
                width: 10,
                child: _SidebarResizeHandle(
                  dragging: _resizing,
                  onDragStart: () => setState(() => _resizing = true),
                  onDragUpdate: (dx) {
                    final baseW = overlay ? 300.0 : 280.0;
                    setState(() => _sidebarScale =
                        (_sidebarScale + dx / baseW).clamp(_scaleMin, _scaleMax));
                  },
                  onDragEnd: () => setState(() => _resizing = false),
                ),
              ),
          ],
        ),
      ),
      ),
    );
  }

  void _closeSidebar() => setState(() => _sidebarOpen = false);

  Widget _buildChatArea(BuildContext context, ChatProvider provider) {
    // If still connecting, show a loader
    if (provider.status == AppStatus.connecting && provider.messages.isEmpty) {
      return const Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            CircularProgressIndicator(
              color: OsiaColors.accent,
              strokeWidth: 2,
            ),
            SizedBox(height: 16),
            Text(
              'Connecting to Osia backend...',
              style: TextStyle(
                color: OsiaColors.textMuted,
                fontSize: 14,
              ),
            ),
          ],
        ),
      );
    }

    // Empty state
    if (provider.messages.isEmpty) {
      return Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(18),
              child: Image.asset(
                'assets/osia_logo.png',
                width: 68,
                height: 68,
                fit: BoxFit.cover,
              ),
            ),
            const SizedBox(height: 16),
            const Text(
              'Start a conversation',
              style: TextStyle(
                color: OsiaColors.textMuted,
                fontSize: 16,
                fontWeight: FontWeight.w500,
              ),
            ),
            const SizedBox(height: 6),
            Text(
              'Type a message below to begin',
              style: TextStyle(
                color: OsiaColors.textDim,
                fontSize: 13,
              ),
            ),
          ],
        ),
      );
    }

    return Stack(children: [
      Positioned.fill(child: _buildMessageList(context, provider)),
      Positioned(
        bottom: 12,
        left: 0,
        right: 0,
        child: Center(child: _ScrollDownButton(dist: _distFromBottom, onTap: _scrollToBottom)),
      ),
    ]);
  }

  Widget _buildMessageList(BuildContext context, ChatProvider provider) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final chatMaxWidth =
            _computeMaxChatWidth(constraints.maxWidth, constraints.maxHeight);
        final chatPadding = _computeChatPadding(constraints.maxWidth);

        return Align(
          alignment: Alignment.topCenter,
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: chatMaxWidth),
            child: ListView.builder(
              controller: _scrollController,
              physics: _ctrlDown ? const NeverScrollableScrollPhysics() : null,
              padding: EdgeInsets.symmetric(
                horizontal: chatPadding,
                vertical: 16,
              ),
              itemCount: provider.messages.length,
              itemBuilder: (context, index) {
                final msg = provider.messages[index];
                final lastUserIndex = provider.messages.lastIndexWhere((m) => m.isUser);
                final availableWidth =
                    chatMaxWidth - chatPadding * 2;
                final maxBubbleWidth = msg.isUser
                    ? availableWidth * 0.70
                    : availableWidth;

                return Padding(
                  padding: const EdgeInsets.only(bottom: 12),
                  child: RepaintBoundary(
                    child: ChatBubble(
                      key: ValueKey('${provider.refreshKey}_$index'),
                      message: msg,
                      maxBubbleWidth: maxBubbleWidth,
                      showRetry: msg.isUser && index == lastUserIndex,
                      onRetry: () {
                        provider.retryLastMessage();
                        _scrollToBottom();
                      },
                    ),
                  ),
                );
              },
            ),
          ),
        );
      },
    );
  }

  // ── Responsive helpers (ported from the Flet logic) ────────────────────

  double _computeMaxChatWidth(double w, double h) {
    if (w <= 0) w = 800;
    if (h <= 0) h = 600;
    final aspect = w / h;

    if (aspect > 2.2) return min(w * 0.65, 1400);
    if (aspect > 1.9) return min(w * 0.70, 1300);
    if (aspect > 1.5) return min(w * 0.75, 1200);
    if (aspect > 1.2) return min(w * 0.80, 1000);
    return min(w * 0.90, 900);
  }

  double _computeChatPadding(double w) {
    if (w < 480) return 8;
    if (w < 768) return 12;
    return 20;
  }
}

/// Draggable vertical seam centered on the sidebar's right border.
class _SidebarResizeHandle extends StatefulWidget {
  final bool dragging;
  final VoidCallback onDragStart;
  final ValueChanged<double> onDragUpdate;
  final VoidCallback onDragEnd;

  const _SidebarResizeHandle({
    required this.dragging,
    required this.onDragStart,
    required this.onDragUpdate,
    required this.onDragEnd,
  });

  @override
  State<_SidebarResizeHandle> createState() => _SidebarResizeHandleState();
}

class _SidebarResizeHandleState extends State<_SidebarResizeHandle> {
  bool _hovering = false;

  @override
  Widget build(BuildContext context) {
    final active = _hovering || widget.dragging;
    return MouseRegion(
      cursor: SystemMouseCursors.resizeColumn,
      onEnter: (_) => setState(() => _hovering = true),
      onExit: (_) => setState(() => _hovering = false),
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onHorizontalDragStart: (_) => widget.onDragStart(),
        onHorizontalDragUpdate: (d) => widget.onDragUpdate(d.delta.dx),
        onHorizontalDragEnd: (_) => widget.onDragEnd(),
        onHorizontalDragCancel: widget.onDragEnd,
        child: Center(
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 140),
            width: active ? 2.5 : 0,
            color: OsiaColors.accent.withValues(alpha: widget.dragging ? 0.85 : 0.55),
          ),
        ),
      ),
    );
  }
}

/// Centered "jump to bottom" arrow. Hidden at the bottom; fades in and brightens the further up you are.
class _ScrollDownButton extends StatelessWidget {
  final ValueNotifier<double> dist;
  final VoidCallback onTap;
  const _ScrollDownButton({required this.dist, required this.onTap});

  @override
  Widget build(BuildContext context) => ValueListenableBuilder<double>(
        valueListenable: dist,
        builder: (_, d, _) {
          final t = ((d - 80) / 1500).clamp(0.0, 1.0); // 0 near bottom → 1 far up
          final visible = d > 80;
          return IgnorePointer(
            ignoring: !visible,
            child: AnimatedOpacity(
              duration: const Duration(milliseconds: 150),
              opacity: visible ? 0.35 + 0.65 * t : 0,
              child: Material(
                color: Color.lerp(OsiaColors.surfaceVariant, OsiaColors.accent, t * 0.9),
                shape: CircleBorder(side: BorderSide(color: OsiaColors.accent.withValues(alpha: 0.25 + 0.5 * t))),
                elevation: 4,
                shadowColor: OsiaColors.accent.withValues(alpha: 0.25 * t),
                child: InkWell(
                  customBorder: const CircleBorder(),
                  onTap: onTap,
                  child: Padding(
                    padding: const EdgeInsets.all(8),
                    child: Icon(Icons.arrow_downward_rounded,
                        size: 20, color: Color.lerp(OsiaColors.textSecondary, const Color(0xFF1A1305), t)),
                  ),
                ),
              ),
            ),
          );
        },
      );
}
