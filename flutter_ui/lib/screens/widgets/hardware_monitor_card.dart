import 'dart:async';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../../providers/chat_provider.dart';
import '../../theme/osia_theme.dart';

/// Sleek, self-polling hardware telemetry card for the sidebar.
/// Displays live CPU %, GPU %, RAM, VRAM, GPU hotspot temp, and mean TTFT
/// fetched from `/api/v1/system/metrics` without rebuilding the chat list.
class HardwareMonitorCard extends StatefulWidget {
  const HardwareMonitorCard({super.key});

  @override
  State<HardwareMonitorCard> createState() => _HardwareMonitorCardState();
}

class _HardwareMonitorCardState extends State<HardwareMonitorCard> {
  Timer? _timer;
  Map<String, dynamic>? _metrics;
  bool _inFlight = false;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _poll();
      _timer = Timer.periodic(const Duration(seconds: 2), (_) => _poll());
    });
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }

  Future<void> _poll() async {
    if (!mounted || _inFlight) return;
    _inFlight = true;
    try {
      final data = await context.read<ChatProvider>().fetchSystemMetrics();
      if (mounted && data != null) {
        setState(() => _metrics = data);
      }
    } finally {
      _inFlight = false;
    }
  }

  double? _num(String key) {
    final v = _metrics?[key];
    return v is num ? v.toDouble() : null;
  }

  Color _loadColor(double? pct) {
    if (pct == null) return OsiaColors.textDim;
    if (pct >= 90) return OsiaColors.statusError;
    if (pct >= 75) return OsiaColors.accent;
    return OsiaColors.statusReady;
  }

  Color _tempColor(double? c) {
    if (c == null) return OsiaColors.textMuted;
    if (c >= 90) return OsiaColors.statusError;
    if (c >= 75) return OsiaColors.accent;
    return OsiaColors.textPrimary;
  }

  String _fmtPct(double? v) => v == null ? '—' : '${v.round()}%';

  String _fmtMem(double? used, double? total) {
    if (used == null || total == null) return '—';
    return '${used.toStringAsFixed(1)}/${total.toStringAsFixed(0)}G';
  }

  String _fmtTemp(double? c) => c == null ? '—' : '${c.round()}°C';

  String _fmtTtft(double? ms) {
    if (ms == null) return '—';
    if (ms < 1000) return '${ms.round()}ms';
    return '${(ms / 1000.0).toStringAsFixed(2)}s';
  }

  @override
  Widget build(BuildContext context) {
    final cpu = _num('cpu_percent');
    final gpu = _num('gpu_util_percent');
    final ramUsed = _num('ram_used_gb');
    final ramTotal = _num('ram_total_gb');
    final ramPct = _num('ram_percent');
    final vramUsed = _num('gpu_vram_used_gb');
    final vramTotal = _num('gpu_vram_total_gb');
    final vramPct = _num('gpu_vram_percent');
    final hotspot = _num('gpu_hotspot_temp_c');
    final meanTtft = _num('mean_ttft_ms');
    final lastTtft = _num('last_ttft_ms');
    final samples = (_metrics?['ttft_samples'] as num?)?.toInt() ?? 0;

    final ttftTooltip = samples > 0
        ? 'Mean TTFT over $samples turn${samples == 1 ? '' : 's'} (last: ${_fmtTtft(lastTtft)})'
        : 'Mean Time To First Token (no turns recorded yet)';

    return Container(
      margin: const EdgeInsets.fromLTRB(12, 10, 12, 10),
      padding: const EdgeInsets.fromLTRB(11, 9, 11, 9),
      decoration: BoxDecoration(
        color: Colors.white.withValues(alpha: 0.03),
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: OsiaColors.divider.withValues(alpha: 0.9)),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Row(
            children: [
              Expanded(
                child: _MetricBar(
                  label: 'CPU',
                  value: _fmtPct(cpu),
                  fraction: (cpu ?? 0) / 100.0,
                  color: _loadColor(cpu),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _MetricBar(
                  label: 'GPU',
                  value: _fmtPct(gpu),
                  fraction: (gpu ?? 0) / 100.0,
                  color: _loadColor(gpu),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              Expanded(
                child: _MetricBar(
                  label: 'RAM',
                  value: _fmtMem(ramUsed, ramTotal),
                  fraction: (ramPct ?? 0) / 100.0,
                  color: _loadColor(ramPct),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _MetricBar(
                  label: 'VRAM',
                  value: _fmtMem(vramUsed, vramTotal),
                  fraction: (vramPct ?? 0) / 100.0,
                  color: _loadColor(vramPct),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Container(
            height: 1,
            color: OsiaColors.divider.withValues(alpha: 0.6),
          ),
          const SizedBox(height: 7),
          Row(
            children: [
              Expanded(
                child: Tooltip(
                  message: 'GPU hotspot / junction temperature',
                  child: _MiniStat(
                    icon: Icons.thermostat_rounded,
                    label: 'HOTSPOT',
                    value: _fmtTemp(hotspot),
                    valueColor: _tempColor(hotspot),
                  ),
                ),
              ),
              const SizedBox(width: 10),
              Expanded(
                child: Tooltip(
                  message: ttftTooltip,
                  child: _MiniStat(
                    icon: Icons.bolt_rounded,
                    label: 'TTFT',
                    value: _fmtTtft(meanTtft),
                    valueColor: meanTtft != null ? OsiaColors.accentLight : OsiaColors.textMuted,
                  ),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _MetricBar extends StatelessWidget {
  final String label;
  final String value;
  final double fraction;
  final Color color;

  const _MetricBar({
    required this.label,
    required this.value,
    required this.fraction,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    final clamped = fraction.clamp(0.0, 1.0);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: [
            Text(
              label,
              style: const TextStyle(
                color: OsiaColors.textMuted,
                fontSize: 9.5,
                fontWeight: FontWeight.w700,
                letterSpacing: 0.7,
              ),
            ),
            Flexible(
              child: Text(
                value,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: OsiaText.mono(size: 10.5, color: OsiaColors.textPrimary),
              ),
            ),
          ],
        ),
        const SizedBox(height: 4),
        ClipRRect(
          borderRadius: BorderRadius.circular(2),
          child: Container(
            height: 3,
            width: double.infinity,
            color: OsiaColors.surfaceVariant,
            alignment: Alignment.centerLeft,
            child: AnimatedFractionallySizedBox(
              duration: const Duration(milliseconds: 300),
              curve: Curves.easeOutCubic,
              widthFactor: clamped,
              child: Container(color: color),
            ),
          ),
        ),
      ],
    );
  }
}

class _MiniStat extends StatelessWidget {
  final IconData icon;
  final String label;
  final String value;
  final Color valueColor;

  const _MiniStat({
    required this.icon,
    required this.label,
    required this.value,
    required this.valueColor,
  });

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Icon(icon, size: 12, color: OsiaColors.textMuted),
        const SizedBox(width: 4),
        Text(
          label,
          style: const TextStyle(
            color: OsiaColors.textMuted,
            fontSize: 9,
            fontWeight: FontWeight.w700,
            letterSpacing: 0.6,
          ),
        ),
        const Spacer(),
        Text(
          value,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: OsiaText.mono(size: 10.5, color: valueColor),
        ),
      ],
    );
  }
}
