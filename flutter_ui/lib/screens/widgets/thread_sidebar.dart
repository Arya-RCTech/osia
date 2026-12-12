import 'dart:async';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:provider/provider.dart';
import '../../providers/chat_provider.dart';
import '../../models/chat_message.dart';
import '../../theme/osia_theme.dart';
import '../organizer_screen.dart';
import '../settings_screen.dart';
import 'hardware_monitor_card.dart';

/// Thread sidebar: empty dashboard area, new-chat button, message-content search,
/// and a recency-grouped list.
class ThreadSidebar extends StatefulWidget {
  final double width;
  final bool overlay;
  final VoidCallback onClose;
  const ThreadSidebar({super.key, required this.width, required this.overlay, required this.onClose});

  @override
  State<ThreadSidebar> createState() => _ThreadSidebarState();
}

class _ThreadSidebarState extends State<ThreadSidebar> {
  String _query = '';
  Timer? _searchDebounce;
  List<ThreadInfo>? _searchResults;
  bool _searching = false;

  @override
  void dispose() {
    _searchDebounce?.cancel();
    super.dispose();
  }

  void _onSearchChanged(String raw, ChatProvider provider) {
    final q = raw.trim();
    setState(() => _query = q);
    _searchDebounce?.cancel();
    if (q.isEmpty) {
      setState(() {
        _searchResults = null;
        _searching = false;
      });
      return;
    }
    setState(() => _searching = true);
    _searchDebounce = Timer(const Duration(milliseconds: 250), () async {
      final results = await provider.searchThreads(q);
      if (!mounted || _query != q) return;
      setState(() {
        _searchResults = results;
        _searching = false;
      });
    });
  }

  String _bucketFor(ThreadInfo t) {
    final c = t.effectiveTime?.toLocal();
    if (c == null) return 'Older';
    final now = DateTime.now();
    final today = DateTime(now.year, now.month, now.day);
    final days = today.difference(DateTime(c.year, c.month, c.day)).inDays;
    if (days <= 0) return 'Today';
    if (days == 1) return 'Yesterday';
    if (days <= 7) return 'Last 7 days';
    return 'Older';
  }

  List<MapEntry<String, List<ThreadInfo>>> _group(List<ThreadInfo> threads) {
    final buckets = <String, List<ThreadInfo>>{
      'Today': [],
      'Yesterday': [],
      'Last 7 days': [],
      'Older': [],
    };
    for (final t in threads) {
      final b = _bucketFor(t);
      buckets[b]!.add(t);
    }
    return buckets.entries.where((e) => e.value.isNotEmpty).toList();
  }

  void _after() {
    if (widget.overlay) widget.onClose();
  }

  @override
  Widget build(BuildContext context) {
    final provider = context.watch<ChatProvider>();
    final isSearching = _query.isNotEmpty;
    final groups = isSearching ? const <MapEntry<String, List<ThreadInfo>>>[] : _group(provider.threads);
    final searchList = _searchResults ?? const <ThreadInfo>[];
    var i = 0;

    return Container(
      width: widget.width,
      decoration: const BoxDecoration(
        color: OsiaColors.sidebarBg,
        border: Border(right: BorderSide(color: OsiaColors.divider)),
      ),
      child: SafeArea(
        child: Column(children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 10, 8, 0),
            child: Row(children: [
              ClipRRect(
                borderRadius: BorderRadius.circular(6),
                child: Image.asset('assets/osia_logo.png', width: 24, height: 24, fit: BoxFit.cover),
              ),
              const SizedBox(width: 9),
              Text('OSIA',
                  style: OsiaText.serif(size: 17, weight: FontWeight.w700, color: OsiaColors.textPrimary)
                      .copyWith(letterSpacing: 2.2)),
              const Spacer(),
              IconButton(
                icon: const Icon(Icons.keyboard_double_arrow_left_rounded, size: 20),
                color: OsiaColors.textMuted,
                tooltip: 'Close sidebar',
                onPressed: widget.onClose,
              ),
            ]),
          ),
          // Live hardware monitor (CPU, GPU, RAM, VRAM, hotspot temp, mean TTFT).
          const HardwareMonitorCard(),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12),
            child: _NewChatButton(onTap: () {
              provider.createThread();
              _after();
            }),
          ),
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 10, 12, 6),
            child: TextField(
              onChanged: (v) => _onSearchChanged(v, provider),
              style: const TextStyle(fontSize: 13, color: OsiaColors.textPrimary),
              cursorColor: OsiaColors.accent,
              decoration: InputDecoration(
                hintText: 'Search recent messages...',
                prefixIcon: const Icon(Icons.search_rounded, size: 17, color: OsiaColors.textMuted),
                suffixIcon: _searching
                    ? const Padding(
                        padding: EdgeInsets.all(10),
                        child: SizedBox(
                            width: 14, height: 14, child: CircularProgressIndicator(strokeWidth: 1.6, color: OsiaColors.accent)),
                      )
                    : null,
                isDense: true,
                filled: true,
                fillColor: OsiaColors.surface,
                contentPadding: const EdgeInsets.symmetric(vertical: 9),
                border: OutlineInputBorder(borderRadius: BorderRadius.circular(8), borderSide: const BorderSide(color: OsiaColors.divider)),
                enabledBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(8), borderSide: const BorderSide(color: OsiaColors.divider)),
                focusedBorder: OutlineInputBorder(borderRadius: BorderRadius.circular(8), borderSide: const BorderSide(color: OsiaColors.accent)),
              ),
            ),
          ),
          const SizedBox(height: 4),
          Expanded(
            child: isSearching
                ? (searchList.isEmpty && !_searching
                    ? const Center(child: Text('No matching messages', style: TextStyle(color: OsiaColors.textMuted, fontSize: 13)))
                    : ListView.builder(
                        padding: const EdgeInsets.only(top: 4, bottom: 8),
                        itemCount: searchList.length,
                        itemBuilder: (_, idx) {
                          final t = searchList[idx];
                          return _ThreadTile(
                            key: ValueKey('search_${t.id}'),
                            thread: t,
                            isActive: t.id == provider.activeThreadId,
                            onTap: () {
                              provider.switchThread(t.id);
                              _after();
                            },
                            onRename: (n) => provider.renameThread(t.id, n),
                            onDelete: () => provider.deleteThread(t.id),
                          );
                        },
                      ))
                : (groups.isEmpty
                    ? const Center(child: Text('No chats yet', style: TextStyle(color: OsiaColors.textMuted, fontSize: 13)))
                    : ListView(padding: const EdgeInsets.only(bottom: 8), children: [
                        for (final g in groups) ...[
                          Padding(
                            padding: const EdgeInsets.fromLTRB(18, 12, 16, 4),
                            child: Text(g.key.toUpperCase(),
                                style: const TextStyle(
                                    color: OsiaColors.textMuted, fontSize: 10, fontWeight: FontWeight.w700, letterSpacing: 1.1)),
                          ),
                          for (final t in g.value)
                            _FadeIn(
                              index: i++,
                              child: _ThreadTile(
                                key: ValueKey(t.id),
                                thread: t,
                                isActive: t.id == provider.activeThreadId,
                                onTap: () {
                                  provider.switchThread(t.id);
                                  _after();
                                },
                                onRename: (n) => provider.renameThread(t.id, n),
                                onDelete: () => provider.deleteThread(t.id),
                              ),
                            ),
                        ],
                      ])),
          ),
          Container(
            width: double.infinity,
            padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 6),
            decoration: const BoxDecoration(border: Border(top: BorderSide(color: OsiaColors.divider))),
            child: Row(
              children: [
                Text('${provider.threads.length} chats', style: const TextStyle(color: OsiaColors.textMuted, fontSize: 11)),
                const Spacer(),
                IconButton(
                  icon: const Icon(Icons.photo_library_outlined, size: 17),
                  color: OsiaColors.textMuted,
                  tooltip: 'Image Organizer',
                  visualDensity: VisualDensity.compact,
                  splashRadius: 16,
                  onPressed: () {
                    if (widget.overlay) widget.onClose();
                    Navigator.of(context).push(
                      MaterialPageRoute<void>(builder: (_) => const OrganizerScreen()),
                    );
                  },
                ),
                IconButton(
                  icon: const Icon(Icons.settings_outlined, size: 17),
                  color: OsiaColors.textMuted,
                  tooltip: 'Settings',
                  visualDensity: VisualDensity.compact,
                  splashRadius: 16,
                  onPressed: () {
                    if (widget.overlay) widget.onClose();
                    Navigator.of(context).push(
                      MaterialPageRoute<void>(builder: (_) => const SettingsScreen()),
                    );
                  },
                ),
              ],
            ),
          ),
        ]),
      ),
    );
  }
}

/// Staggered fade/slide-in for list items.
class _FadeIn extends StatelessWidget {
  final int index;
  final Widget child;
  const _FadeIn({required this.index, required this.child});

  @override
  Widget build(BuildContext context) => TweenAnimationBuilder<double>(
        tween: Tween(begin: 0, end: 1),
        duration: Duration(milliseconds: 200 + (index * 25).clamp(0, 350)),
        curve: Curves.easeOutCubic,
        builder: (_, t, c) => Opacity(opacity: t, child: Transform.translate(offset: Offset(-10 * (1 - t), 0), child: c)),
        child: child,
      );
}

class _NewChatButton extends StatefulWidget {
  final VoidCallback onTap;
  const _NewChatButton({required this.onTap});

  @override
  State<_NewChatButton> createState() => _NewChatButtonState();
}

class _NewChatButtonState extends State<_NewChatButton> {
  bool _hover = false;

  @override
  Widget build(BuildContext context) => MouseRegion(
        onEnter: (_) => setState(() => _hover = true),
        onExit: (_) => setState(() => _hover = false),
        child: GestureDetector(
          onTap: widget.onTap,
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 150),
            padding: const EdgeInsets.symmetric(vertical: 10),
            decoration: BoxDecoration(
              color: _hover ? OsiaColors.accent.withValues(alpha: 0.18) : OsiaColors.surface,
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: _hover ? OsiaColors.accent : OsiaColors.divider),
            ),
            child: const Row(mainAxisAlignment: MainAxisAlignment.center, children: [
              Icon(Icons.add_rounded, size: 18, color: OsiaColors.accent),
              SizedBox(width: 6),
              Text('New chat', style: TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w600)),
            ]),
          ),
        ),
      );
}

class _ThreadTile extends StatefulWidget {
  final ThreadInfo thread;
  final bool isActive;
  final VoidCallback onTap, onDelete;
  final void Function(String) onRename;
  const _ThreadTile({
    super.key,
    required this.thread,
    required this.isActive,
    required this.onTap,
    required this.onRename,
    required this.onDelete,
  });

  @override
  State<_ThreadTile> createState() => _ThreadTileState();
}

class _ThreadTileState extends State<_ThreadTile> {
  bool _hover = false, _renaming = false;
  final _menuKey = GlobalKey<PopupMenuButtonState<String>>();
  late final _ctrl = TextEditingController(text: widget.thread.name);
  final _focus = FocusNode();

  @override
  void initState() {
    super.initState();
    _focus.addListener(() {
      if (!_focus.hasFocus && _renaming) _submit();
    });
  }

  @override
  void dispose() {
    _ctrl.dispose();
    _focus.dispose();
    super.dispose();
  }

  void _startRename() {
    setState(() {
      _renaming = true;
      _ctrl.text = widget.thread.name;
    });
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _focus.requestFocus();
      _ctrl.selection = TextSelection(baseOffset: 0, extentOffset: _ctrl.text.length);
    });
  }

  void _submit() {
    final n = _ctrl.text.trim();
    setState(() => _renaming = false);
    if (n.isNotEmpty && n != widget.thread.name) widget.onRename(n);
  }

  void _confirmDelete() => showDialog(
        context: context,
        builder: (ctx) => AlertDialog(
          backgroundColor: OsiaColors.surfaceVariant,
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
          title: const Text('Delete chat?', style: TextStyle(color: OsiaColors.textPrimary, fontSize: 16)),
          content: Text('This permanently deletes "${widget.thread.name}" and all its messages.',
              style: const TextStyle(color: OsiaColors.textSecondary, fontSize: 13)),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel', style: TextStyle(color: OsiaColors.textMuted))),
            TextButton(
              onPressed: () {
                Navigator.pop(ctx);
                widget.onDelete();
              },
              child: const Text('Delete', style: TextStyle(color: OsiaColors.statusError)),
            ),
          ],
        ),
      );

  PopupMenuItem<String> _item(String v, IconData icon, String label, [Color c = OsiaColors.textSecondary]) => PopupMenuItem(
        value: v,
        height: 36,
        child: Row(children: [Icon(icon, size: 15, color: c), const SizedBox(width: 8), Text(label, style: TextStyle(color: c, fontSize: 12.5))]),
      );

  @override
  Widget build(BuildContext context) {
    final active = widget.isActive;
    final snippet = widget.thread.snippet;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 1),
      child: MouseRegion(
        onEnter: (_) => setState(() => _hover = true),
        onExit: (_) => setState(() => _hover = false),
        child: GestureDetector(
          onSecondaryTapUp: (_) => _menuKey.currentState?.showButtonMenu(),
          onLongPress: () => _menuKey.currentState?.showButtonMenu(),
          onTap: _renaming ? null : widget.onTap,
          behavior: HitTestBehavior.opaque,
          child: AnimatedContainer(
            duration: const Duration(milliseconds: 160),
            curve: Curves.easeOut,
            padding: const EdgeInsets.fromLTRB(10, 6, 4, 6),
            constraints: const BoxConstraints(minHeight: 38),
            decoration: BoxDecoration(
              color: active ? OsiaColors.sidebarActive : (_hover ? OsiaColors.sidebarHover : Colors.transparent),
              borderRadius: BorderRadius.circular(8),
            ),
            child: Row(children: [
              AnimatedContainer(
                duration: const Duration(milliseconds: 200),
                width: 3,
                height: active ? 18 : 0,
                margin: const EdgeInsets.only(right: 9),
                decoration: BoxDecoration(color: OsiaColors.accent, borderRadius: BorderRadius.circular(2)),
              ),
              Expanded(
                child: _renaming
                    ? Focus(
                        onKeyEvent: (_, e) {
                          if (e is KeyDownEvent && e.logicalKey == LogicalKeyboardKey.escape) {
                            setState(() => _renaming = false);
                            return KeyEventResult.handled;
                          }
                          return KeyEventResult.ignored;
                        },
                        child: TextField(
                          controller: _ctrl,
                          focusNode: _focus,
                          onSubmitted: (_) => _submit(),
                          cursorColor: OsiaColors.accent,
                          style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 13),
                          decoration: const InputDecoration(isDense: true, border: InputBorder.none, contentPadding: EdgeInsets.zero),
                        ),
                      )
                    : Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(widget.thread.name,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: TextStyle(
                                fontSize: 13,
                                color: active ? OsiaColors.textPrimary : OsiaColors.textSecondary,
                                fontWeight: active ? FontWeight.w600 : FontWeight.w400,
                              )),
                          if (snippet != null && snippet.isNotEmpty) ...[
                            const SizedBox(height: 2),
                            Text(
                              snippet,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: const TextStyle(fontSize: 11, color: OsiaColors.textMuted),
                            ),
                          ],
                        ],
                      ),
              ),
              AnimatedOpacity(
                duration: const Duration(milliseconds: 120),
                opacity: (_hover || active) && !_renaming ? 1 : 0,
                child: SizedBox(
                  width: 28,
                  height: 28,
                  child: PopupMenuButton<String>(
                    key: _menuKey,
                    padding: EdgeInsets.zero,
                    icon: const Icon(Icons.more_horiz_rounded, size: 17, color: OsiaColors.textMuted),
                    color: OsiaColors.surfaceVariant,
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(8)),
                    onSelected: (v) => v == 'rename' ? _startRename() : _confirmDelete(),
                    itemBuilder: (_) => [
                      _item('rename', Icons.edit_outlined, 'Rename'),
                      _item('delete', Icons.delete_outline_rounded, 'Delete', OsiaColors.statusError),
                    ],
                  ),
                ),
              ),
            ]),
          ),
        ),
      ),
    );
  }
}
