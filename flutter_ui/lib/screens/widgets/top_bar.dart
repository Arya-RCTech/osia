import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../../providers/chat_provider.dart';
import '../../theme/osia_theme.dart';

/// Minimal glassy top bar: status · [persona] [model] [unload] · routed model + ctx.
class TopBar extends StatelessWidget {
  const TopBar({super.key});

  @override
  Widget build(BuildContext context) {
    final provider = context.watch<ChatProvider>();
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: 10,
        runSpacing: 8,
        children: [
          _buildStatusIndicator(provider),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              _buildPersonaDropdown(provider),
              _buildModelDropdown(provider),
              if (provider.isSelectedModelRunning) _buildStopButton(context, provider),
            ],
          ),
          if (provider.currentModelShort.isNotEmpty)
            Row(mainAxisSize: MainAxisSize.min, children: [
              Text(provider.currentModelShort,
                  style: const TextStyle(color: OsiaColors.textMuted, fontSize: 12)),
              if (provider.lastTokenUsage != null) ...[
                const SizedBox(width: 8),
                _Glass(
                  radius: 8,
                  padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                  child: Text('${provider.lastTokenUsage!['total_tokens']} ctx',
                      style: OsiaText.mono(size: 10.5, color: OsiaColors.textSecondary)),
                ),
              ],
            ]),
        ],
      ),
    );
  }

  Widget _buildStatusIndicator(ChatProvider provider) {
    final dotColor = switch (provider.status) {
      AppStatus.ready => OsiaColors.statusReady,
      AppStatus.thinking || AppStatus.connecting => OsiaColors.statusThinking,
      AppStatus.error => OsiaColors.statusError,
    };
    return Row(mainAxisSize: MainAxisSize.min, children: [
      _PulsingDot(color: dotColor, pulse: provider.status == AppStatus.thinking),
      const SizedBox(width: 7),
      Text(provider.statusMessage, style: const TextStyle(color: OsiaColors.textMuted, fontSize: 12.5)),
    ]);
  }

  Widget _buildPersonaDropdown(ChatProvider provider) => _GlassDropdown(
        tooltip: 'Personality',
        icon: Icons.person_outline_rounded,
        value: provider.selectedPersona,
        items: provider.personas.map((p) => DropdownMenuItem(value: p.name, child: Text(p.label))).toList(),
        onChanged: (v) {
          if (v != null) provider.switchPersona(v);
        },
        maxWidth: 130,
      );

  Widget _buildModelDropdown(ChatProvider provider) {
    final models = provider.availableModels;
    if (models.isEmpty) {
      return const _GlassDropdown(
        tooltip: 'Model',
        icon: Icons.memory_rounded,
        value: '__loading__',
        items: [DropdownMenuItem(value: '__loading__', child: Text('Loading...'))],
        onChanged: null,
        maxWidth: 220,
      );
    }
    final valid = models.any((m) => m.id == provider.selectedModel) ? provider.selectedModel : models.first.id;
    return _GlassDropdown(
      tooltip: 'Model',
      icon: Icons.memory_rounded,
      value: valid,
      items: models.map((m) => DropdownMenuItem(value: m.id, child: Text(m.label))).toList(),
      onChanged: (v) {
        if (v != null) provider.setModel(v);
      },
      maxWidth: 230,
    );
  }

  Widget _buildStopButton(BuildContext context, ChatProvider provider) {
    return Container(
      width: 36,
      height: 36,
      decoration: BoxDecoration(
        border: Border.all(color: OsiaColors.statusError.withValues(alpha: 0.5)),
        borderRadius: BorderRadius.circular(8),
      ),
      child: IconButton(
        icon: const Icon(Icons.stop_rounded),
        color: OsiaColors.statusError,
        iconSize: 20,
        padding: EdgeInsets.zero,
        constraints: const BoxConstraints(),
        splashRadius: 18,
        tooltip: 'Unload ${provider.currentModelShort}',
        onPressed: () async {
          final confirm = await showDialog<bool>(
            context: context,
            builder: (ctx) => AlertDialog(
              backgroundColor: OsiaColors.surface,
              title: const Text('Unload Model?', style: TextStyle(color: OsiaColors.textPrimary)),
              content: Text(
                'Are you sure you want to unload ${provider.currentModelShort} from memory? This will free up RAM/VRAM.',
                style: const TextStyle(color: OsiaColors.textSecondary),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.pop(ctx, false),
                  child: const Text('Cancel', style: TextStyle(color: OsiaColors.textMuted)),
                ),
                TextButton(
                  onPressed: () => Navigator.pop(ctx, true),
                  style: TextButton.styleFrom(foregroundColor: Colors.red),
                  child: const Text('Unload'),
                ),
              ],
            ),
          );
          
          if (confirm == true) {
            await provider.stopLocalModel();
          }
        },
      ),
    );
  }
}

/// Translucent rounded "glass" container.
class _Glass extends StatelessWidget {
  final Widget child;
  final double radius;
  final EdgeInsetsGeometry padding;
  const _Glass({required this.child, this.radius = 10, this.padding = EdgeInsets.zero});

  @override
  Widget build(BuildContext context) => Container(
        padding: padding,
        decoration: BoxDecoration(
          color: Colors.white.withValues(alpha: 0.045),
          borderRadius: BorderRadius.circular(radius),
          border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
        ),
        child: child,
      );
}

class _GlassDropdown extends StatelessWidget {
  final String tooltip, value;
  final IconData icon;
  final List<DropdownMenuItem<String>> items;
  final ValueChanged<String?>? onChanged;
  final double maxWidth;
  const _GlassDropdown({
    required this.tooltip,
    required this.icon,
    required this.value,
    required this.items,
    required this.onChanged,
    required this.maxWidth,
  });

  @override
  Widget build(BuildContext context) => Tooltip(
        message: tooltip,
        child: _Glass(
          radius: 10,
          padding: const EdgeInsets.fromLTRB(10, 2, 6, 2),
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: maxWidth),
            child: DropdownButtonHideUnderline(
              child: DropdownButton<String>(
                value: value,
                items: items,
                onChanged: onChanged,
                isDense: true,
                isExpanded: false,
                dropdownColor: OsiaColors.surfaceVariant,
                borderRadius: BorderRadius.circular(10),
                style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 13),
                icon: const Icon(Icons.expand_more_rounded, size: 16, color: OsiaColors.textMuted),
                selectedItemBuilder: (_) => [
                  for (final it in items)
                    Row(mainAxisSize: MainAxisSize.min, children: [
                      Icon(icon, size: 14, color: OsiaColors.textMuted),
                      const SizedBox(width: 6),
                      Flexible(child: DefaultTextStyle.merge(overflow: TextOverflow.ellipsis, child: it.child)),
                    ]),
                ],
              ),
            ),
          ),
        ),
      );
}

// ── Pulsing Status Dot ──────────────────────────────────────────────────────

class _PulsingDot extends StatefulWidget {
  final Color color;
  final bool pulse;

  const _PulsingDot({required this.color, required this.pulse});

  @override
  State<_PulsingDot> createState() => _PulsingDotState();
}

class _PulsingDotState extends State<_PulsingDot>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1000),
    );
    if (widget.pulse) _controller.repeat(reverse: true);
  }

  @override
  void didUpdateWidget(_PulsingDot oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.pulse && !_controller.isAnimating) {
      _controller.repeat(reverse: true);
    } else if (!widget.pulse && _controller.isAnimating) {
      _controller.stop();
      _controller.value = 0;
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: _controller,
      builder: (_, _) {
        final opacity = widget.pulse ? 0.5 + 0.5 * _controller.value : 1.0;
        return Container(
          width: 10,
          height: 10,
          decoration: BoxDecoration(
            color: widget.color.withValues(alpha: opacity),
            shape: BoxShape.circle,
            boxShadow: [
              BoxShadow(
                color: widget.color.withValues(alpha: 0.3),
                blurRadius: 4,
              ),
            ],
          ),
        );
      },
    );
  }
}
