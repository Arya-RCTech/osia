import 'package:flutter/material.dart';
import '../../theme/osia_theme.dart';

/// Linear chain of tool calls: ● tool ┈┈▸ ● tool ┈┈▸ ● tool.
/// Each call is its own node, so repeated calls of one tool show as separate nodes.
class ToolChain extends StatelessWidget {
  final List<Map> calls;
  const ToolChain({super.key, required this.calls});

  @override
  Widget build(BuildContext context) {
    final children = <Widget>[];
    for (var i = 0; i < calls.length; i++) {
      if (i > 0) children.add(const _DottedArrow());
      children.add(_Node(
        key: ValueKey('tool_$i'),
        name: calls[i]['name']?.toString() ?? 'tool',
        status: calls[i]['status']?.toString() ?? 'executing',
      ));
    }
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Wrap(crossAxisAlignment: WrapCrossAlignment.center, runSpacing: 6, children: children),
    );
  }
}

class _Node extends StatelessWidget {
  final String name, status;
  const _Node({super.key, required this.name, required this.status});

  @override
  Widget build(BuildContext context) {
    final done = status == 'completed', denied = status == 'denied';
    final color = done ? OsiaColors.statusReady : (denied ? OsiaColors.statusError : OsiaColors.accentLight);
    return TweenAnimationBuilder<double>(
      tween: Tween(begin: 0, end: 1),
      duration: const Duration(milliseconds: 250),
      curve: Curves.easeOutCubic,
      builder: (_, t, child) => Opacity(opacity: t, child: Transform.scale(scale: 0.9 + 0.1 * t, child: child)),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 4),
        decoration: BoxDecoration(
          color: OsiaColors.surfaceVariant,
          borderRadius: BorderRadius.circular(14),
          border: Border.all(color: color.withValues(alpha: 0.4), width: 0.8),
        ),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          done || denied
              ? Icon(done ? Icons.check_rounded : Icons.close_rounded, size: 13, color: color)
              : SizedBox(width: 11, height: 11, child: CircularProgressIndicator(strokeWidth: 1.6, color: color)),
          const SizedBox(width: 6),
          Text(name, style: OsiaText.mono(size: 11.5)),
        ]),
      ),
    );
  }
}

class _DottedArrow extends StatelessWidget {
  const _DottedArrow();

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.symmetric(horizontal: 4),
        child: Row(mainAxisSize: MainAxisSize.min, children: [
          for (var i = 0; i < 3; i++)
            Container(
              width: 2.5,
              height: 2.5,
              margin: const EdgeInsets.symmetric(horizontal: 1.5),
              decoration: const BoxDecoration(color: OsiaColors.textDim, shape: BoxShape.circle),
            ),
          const Icon(Icons.chevron_right_rounded, size: 14, color: OsiaColors.textDim),
        ]),
      );
}
