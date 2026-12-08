import 'dart:convert';
import 'package:flutter/material.dart';
import '../services/settings_service.dart';
import '../theme/osia_theme.dart';

enum _SettingsPage { root, apiKeys, localModels, profile }

/// Sleek, minimal Settings screen with drill-down sub-pages for multi-item categories.
class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  final _service = SettingsService();
  _SettingsPage _page = _SettingsPage.root;

  bool _loading = true;
  String? _error;

  Map<String, dynamic> _settings = {};
  Map<String, dynamic> _capabilities = {};
  List<Map<String, dynamic>> _localModels = [];
  Map<String, dynamic> _slotCache = {};
  Map<String, dynamic> _userProfile = {};
  String _vaultLabel = '';
  List<Map<String, dynamic>> _secrets = [];

  @override
  void initState() {
    super.initState();
    _loadAll();
  }

  @override
  void dispose() {
    _service.dispose();
    super.dispose();
  }

  Future<void> _loadAll() async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final results = await Future.wait([
        _service.fetchSettings(),
        _service.fetchSecretsStatus(),
      ]);
      if (!mounted) return;
      final cfg = results[0];
      final sec = results[1];
      setState(() {
        _settings = Map<String, dynamic>.from((cfg['settings'] as Map?) ?? {});
        _capabilities = Map<String, dynamic>.from((cfg['capabilities'] as Map?) ?? {});
        _localModels = ((cfg['local_models'] as List?) ?? [])
            .map((e) => Map<String, dynamic>.from(e as Map))
            .toList();
        _slotCache = Map<String, dynamic>.from((cfg['slot_cache'] as Map?) ?? {});
        _userProfile = Map<String, dynamic>.from((cfg['user_profile'] as Map?) ?? {});
        _vaultLabel = (sec['storage_label'] as String?) ?? 'Encrypted';
        _secrets = ((sec['keys'] as List?) ?? [])
            .map((e) => Map<String, dynamic>.from(e as Map))
            .toList();
        _loading = false;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _error = 'Could not reach OSIA backend.';
        _loading = false;
      });
    }
  }

  Future<void> _patchSetting(String key, dynamic value) async {
    final prev = _settings[key];
    setState(() => _settings[key] = value);
    if (key == 'ui_zoom_scale' && value is num) {
      OsiaZoom.scale.value = value.toDouble().clamp(OsiaZoom.min, OsiaZoom.max);
    }
    try {
      final resp = await _service.updateSettings({key: value});
      if (!mounted) return;
      setState(() {
        _settings = Map<String, dynamic>.from((resp['settings'] as Map?) ?? _settings);
        if (resp['slot_cache'] is Map) {
          _slotCache = Map<String, dynamic>.from(resp['slot_cache'] as Map);
        }
      });
    } catch (_) {
      if (!mounted) return;
      setState(() => _settings[key] = prev);
      _toast('Could not save setting');
    }
  }

  void _toast(String msg) {
    if (!mounted) return;
    ScaffoldMessenger.of(context)
      ..hideCurrentSnackBar()
      ..showSnackBar(
        SnackBar(
          content: Text(msg, style: const TextStyle(fontSize: 13)),
          duration: const Duration(seconds: 2),
          behavior: SnackBarBehavior.floating,
          width: 320,
        ),
      );
  }

  String get _pageTitle {
    switch (_page) {
      case _SettingsPage.root:
        return 'Settings';
      case _SettingsPage.apiKeys:
        return 'API Keys';
      case _SettingsPage.localModels:
        return 'Local Models & Hardware';
      case _SettingsPage.profile:
        return 'User Profile';
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: OsiaColors.background,
      body: SafeArea(
        child: Column(
          children: [
            _buildHeader(),
            const Divider(height: 1, color: OsiaColors.divider),
            Expanded(
              child: _loading
                  ? const Center(
                      child: SizedBox(
                        width: 20,
                        height: 20,
                        child: CircularProgressIndicator(
                          strokeWidth: 1.8,
                          color: OsiaColors.accent,
                        ),
                      ),
                    )
                  : _error != null
                      ? _buildErrorState()
                      : Center(
                          child: ConstrainedBox(
                            constraints: const BoxConstraints(maxWidth: 640),
                            child: AnimatedSwitcher(
                              duration: const Duration(milliseconds: 160),
                              child: _buildBody(),
                            ),
                          ),
                        ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader() {
    final isSubPage = _page != _SettingsPage.root;
    return Container(
      height: 54,
      padding: const EdgeInsets.symmetric(horizontal: 16),
      color: OsiaColors.topBar,
      child: Row(
        children: [
          IconButton(
            icon: Icon(
              isSubPage ? Icons.arrow_back_rounded : Icons.close_rounded,
              size: 19,
            ),
            color: OsiaColors.textSecondary,
            tooltip: isSubPage ? 'Back to Settings' : 'Close',
            onPressed: () {
              if (isSubPage) {
                setState(() => _page = _SettingsPage.root);
              } else {
                Navigator.of(context).pop();
              }
            },
          ),
          const SizedBox(width: 6),
          if (isSubPage) ...[
            GestureDetector(
              onTap: () => setState(() => _page = _SettingsPage.root),
              child: const Text(
                'Settings',
                style: TextStyle(color: OsiaColors.textMuted, fontSize: 14),
              ),
            ),
            const Padding(
              padding: EdgeInsets.symmetric(horizontal: 8),
              child: Text('/', style: TextStyle(color: OsiaColors.textDim, fontSize: 13)),
            ),
          ],
          Text(
            _pageTitle,
            style: const TextStyle(
              color: OsiaColors.textPrimary,
              fontSize: 15,
              fontWeight: FontWeight.w600,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildErrorState() {
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(_error!, style: const TextStyle(color: OsiaColors.textSecondary, fontSize: 13.5)),
          const SizedBox(height: 12),
          TextButton(
            onPressed: _loadAll,
            child: const Text('Retry', style: TextStyle(color: OsiaColors.accent)),
          ),
        ],
      ),
    );
  }

  Widget _buildBody() {
    switch (_page) {
      case _SettingsPage.root:
        return _buildRootPage();
      case _SettingsPage.apiKeys:
        return _ApiKeysSubPage(
          key: const ValueKey('apiKeys'),
          vaultLabel: _vaultLabel,
          secrets: _secrets,
          service: _service,
          onChanged: () async {
            final sec = await _service.fetchSecretsStatus();
            if (!mounted) return;
            setState(() {
              _vaultLabel = (sec['storage_label'] as String?) ?? _vaultLabel;
              _secrets = ((sec['keys'] as List?) ?? [])
                  .map((e) => Map<String, dynamic>.from(e as Map))
                  .toList();
            });
          },
          onToast: _toast,
        );
      case _SettingsPage.localModels:
        return _LocalModelsSubPage(
          key: const ValueKey('localModels'),
          capabilities: _capabilities,
          localModels: _localModels,
          slotCache: _slotCache,
          modelsDir: (_settings['models_dir'] as String?) ?? '',
          ocrDevice: (_settings['ocr_device'] as String?) ?? 'gpu',
          slotCacheMaxGb: (_settings['slot_cache_max_gb'] as num?)?.toDouble() ?? 5.0,
          onSaveModelsDir: (dir) => _patchSetting('models_dir', dir),
          onChangeOcrDevice: (dev) => _patchSetting('ocr_device', dev),
          onChangeSlotCacheMaxGb: (gb) => _patchSetting('slot_cache_max_gb', gb),
          onClearSlotCache: () async {
            final stats = await _service.clearSlotCache();
            if (!mounted) return;
            setState(() => _slotCache = stats);
            _toast('SSD slot cache cleared');
          },
        );
      case _SettingsPage.profile:
        return _UserProfileSubPage(
          key: const ValueKey('profile'),
          profile: _userProfile,
          onSave: (updated) async {
            final saved = await _service.updateUserProfile(updated);
            if (!mounted) return;
            setState(() => _userProfile = saved);
            _toast('Profile saved');
          },
        );
    }
  }

  Widget _buildRootPage() {
    final configuredCount = _secrets.where((s) => s['is_set'] == true).length;
    final installedCount = _localModels.where((m) => m['installed'] == true).length;
    final gpuVendor = (_capabilities['gpu_vendor'] as String?)?.toUpperCase() ?? 'CPU';
    final vramGb = _capabilities['gpu_vram_total_gb'];
    final hwSummary = vramGb != null
        ? '$gpuVendor ${vramGb}GB · $installedCount installed'
        : '$installedCount installed';

    final profileName = (_userProfile['name'] as String?)?.trim();
    final ocrEngine = (_settings['ocr_engine'] as String?) ?? 'rapidocr';
    final lowRam = (_settings['low_ram_mode'] as String?) ?? 'auto';
    final unloadSec = (_settings['reranker_idle_unload_s'] as num?)?.toInt() ?? 120;
    final zoom = (_settings['ui_zoom_scale'] as num?)?.toDouble() ?? OsiaZoom.scale.value;
    final snappedZoom = _nearestZoomOption(zoom);

    return ListView(
      key: const ValueKey('root'),
      padding: const EdgeInsets.fromLTRB(20, 24, 20, 40),
      children: [
        _SectionLabel('SECURITY'),
        _SettingsGroup(
          children: [
            _NavRow(
              title: 'API Keys',
              subtitle: 'Encrypted locally via $_vaultLabel',
              trailingText: configuredCount == 0 ? 'None set' : '$configuredCount configured',
              onTap: () => setState(() => _page = _SettingsPage.apiKeys),
            ),
          ],
        ),
        const SizedBox(height: 22),
        _SectionLabel('MODELS & DOCUMENTS'),
        _SettingsGroup(
          children: [
            _NavRow(
              title: 'Local Models & Hardware',
              subtitle: 'GGUF models, directory & compute',
              trailingText: hwSummary,
              onTap: () => setState(() => _page = _SettingsPage.localModels),
            ),
            _DropdownRow<String>(
              title: 'Document OCR Engine',
              subtitle: 'Used for scanned or noisy PDFs',
              value: ocrEngine,
              items: const {
                'rapidocr': 'RapidOCR (Fast)',
                'unlimited_ocr': 'Unlimited-OCR v1',
                'docling': 'Docling',
              },
              onChanged: (v) => _patchSetting('ocr_engine', v),
            ),
            _DropdownRow<String>(
              title: 'Memory Profile',
              subtitle: 'Embedder & context RAM footprint',
              value: lowRam,
              items: const {
                'auto': 'Auto',
                'on': 'Low RAM',
                'off': 'Standard',
              },
              onChanged: (v) => _patchSetting('low_ram_mode', v),
            ),
            _DropdownRow<int>(
              title: 'Reranker Idle Unload',
              subtitle: 'Free ONNX reranker RAM when idle',
              value: _nearestUnloadOption(unloadSec),
              items: const {
                60: '1 min',
                120: '2 min',
                300: '5 min',
                600: '10 min',
              },
              onChanged: (v) => _patchSetting('reranker_idle_unload_s', v),
            ),
          ],
        ),
        const SizedBox(height: 22),
        _SectionLabel('PRIVACY & BEHAVIOR'),
        _SettingsGroup(
          children: [
            _SwitchRow(
              title: 'Privacy Mode by Default',
              subtitle: 'Keep requests local and block cloud OCR',
              value: (_settings['privacy_mode_default'] as bool?) ?? true,
              onChanged: (v) => _patchSetting('privacy_mode_default', v),
            ),
            _SwitchRow(
              title: 'Thinking Mode by Default',
              subtitle: 'Enable reasoning traces on supported models',
              value: (_settings['default_thinking_enabled'] as bool?) ?? false,
              onChanged: (v) => _patchSetting('default_thinking_enabled', v),
            ),
            _SwitchRow(
              title: 'Auto-Reload Chat After OCR',
              subtitle: 'Resume suspended GPU model after heavy OCR',
              value: (_settings['auto_reload_chat_after_ocr'] as bool?) ?? true,
              onChanged: (v) => _patchSetting('auto_reload_chat_after_ocr', v),
            ),
          ],
        ),
        const SizedBox(height: 22),
        _SectionLabel('PERSONALIZATION'),
        _SettingsGroup(
          children: [
            _NavRow(
              title: 'User Profile',
              subtitle: 'Context shared with OSIA across chats',
              trailingText: (profileName != null && profileName.isNotEmpty) ? profileName : 'Edit',
              onTap: () => setState(() => _page = _SettingsPage.profile),
            ),
            _DropdownRow<double>(
              title: 'Interface Scale',
              subtitle: 'Vector text zoom (also Ctrl+Scroll)',
              value: snappedZoom,
              items: {
                0.9: '90%',
                0.95: '95%',
                1.0: '100%',
                1.05: '105%',
                1.1: '110%',
                1.2: '120%',
                1.3: '130%',
              },
              onChanged: (v) => _patchSetting('ui_zoom_scale', v),
            ),
          ],
        ),
      ],
    );
  }

  int _nearestUnloadOption(int sec) {
    const opts = [60, 120, 300, 600];
    return opts.reduce((a, b) => (a - sec).abs() <= (b - sec).abs() ? a : b);
  }

  double _nearestZoomOption(double z) {
    const opts = [0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3];
    return opts.reduce((a, b) => (a - z).abs() <= (b - z).abs() ? a : b);
  }
}

// ============================================================================
// Sub-Page 1: API Keys (Expand-on-Click Minimal Accordion)
// ============================================================================
class _ApiKeysSubPage extends StatefulWidget {
  final String vaultLabel;
  final List<Map<String, dynamic>> secrets;
  final SettingsService service;
  final Future<void> Function() onChanged;
  final void Function(String) onToast;

  const _ApiKeysSubPage({
    super.key,
    required this.vaultLabel,
    required this.secrets,
    required this.service,
    required this.onChanged,
    required this.onToast,
  });

  @override
  State<_ApiKeysSubPage> createState() => _ApiKeysSubPageState();
}

class _ApiKeysSubPageState extends State<_ApiKeysSubPage> {
  String? _expandedKeyId;
  final _ctrl = TextEditingController();
  bool _obscure = true;
  bool _saving = false;
  bool _testing = false;
  String? _testMessage;
  bool? _testOk;

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  void _toggleRow(String keyId) {
    setState(() {
      if (_expandedKeyId == keyId) {
        _expandedKeyId = null;
      } else {
        _expandedKeyId = keyId;
        _ctrl.clear();
        _obscure = true;
        _testMessage = null;
        _testOk = null;
      }
    });
  }

  Future<void> _save(String keyId) async {
    final val = _ctrl.text.trim();
    if (val.isEmpty) return;
    setState(() {
      _saving = true;
      _testMessage = null;
    });
    try {
      await widget.service.saveSecret(keyId, val);
      await widget.onChanged();
      if (!mounted) return;
      _ctrl.clear();
      setState(() => _saving = false);
      widget.onToast('Saved & encrypted');
    } catch (_) {
      if (!mounted) return;
      setState(() => _saving = false);
      widget.onToast('Failed to save key');
    }
  }

  Future<void> _remove(String keyId) async {
    setState(() => _saving = true);
    try {
      await widget.service.deleteSecret(keyId);
      await widget.onChanged();
      if (!mounted) return;
      setState(() {
        _saving = false;
        _testMessage = null;
        _testOk = null;
      });
      widget.onToast('Key removed');
    } catch (_) {
      if (!mounted) return;
      setState(() => _saving = false);
      widget.onToast('Failed to remove key');
    }
  }

  Future<void> _test(String keyId) async {
    setState(() {
      _testing = true;
      _testMessage = null;
      _testOk = null;
    });
    try {
      final res = await widget.service.testSecret(keyId);
      if (!mounted) return;
      final ok = res['ok'] == true;
      final ms = res['latency_ms'] ?? 0;
      final msg = (res['message'] as String?) ?? (ok ? 'Connected' : 'Failed');
      setState(() {
        _testing = false;
        _testOk = ok;
        _testMessage = ok ? '$msg · ${ms}ms' : msg;
      });
    } catch (_) {
      if (!mounted) return;
      setState(() {
        _testing = false;
        _testOk = false;
        _testMessage = 'Connection check failed';
      });
    }
  }

  Future<void> _confirmClearAll() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: OsiaColors.surfaceVariant,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
        title: const Text('Clear all API keys?', style: TextStyle(fontSize: 15, color: OsiaColors.textPrimary)),
        content: const Text(
          'This removes every key from your local encrypted vault.',
          style: TextStyle(fontSize: 13, color: OsiaColors.textSecondary),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx, false),
            child: const Text('Cancel', style: TextStyle(color: OsiaColors.textMuted)),
          ),
          TextButton(
            onPressed: () => Navigator.pop(ctx, true),
            child: const Text('Clear all', style: TextStyle(color: OsiaColors.statusError)),
          ),
        ],
      ),
    );
    if (confirmed != true) return;
    await widget.service.clearAllSecrets();
    await widget.onChanged();
    if (!mounted) return;
    setState(() => _expandedKeyId = null);
    widget.onToast('Vault cleared');
  }

  @override
  Widget build(BuildContext context) {
    final anySet = widget.secrets.any((s) => s['is_set'] == true);

    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 20, 20, 40),
      children: [
        Padding(
          padding: const EdgeInsets.only(left: 2, bottom: 16),
          child: Row(
            children: [
              const Icon(Icons.lock_outline_rounded, size: 14, color: OsiaColors.textMuted),
              const SizedBox(width: 6),
              Text(
                'Protected with ${widget.vaultLabel} · Zero plaintext files',
                style: const TextStyle(color: OsiaColors.textMuted, fontSize: 12),
              ),
            ],
          ),
        ),
        _SettingsGroup(
          children: [
            for (final item in widget.secrets) _buildKeyRow(item),
          ],
        ),
        if (anySet) ...[
          const SizedBox(height: 18),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton(
              onPressed: _confirmClearAll,
              style: TextButton.styleFrom(
                foregroundColor: OsiaColors.textMuted,
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              ),
              child: const Text('Clear all keys', style: TextStyle(fontSize: 12)),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildKeyRow(Map<String, dynamic> item) {
    final keyId = item['key_id'] as String;
    final label = (item['label'] as String?) ?? keyId;
    final desc = (item['description'] as String?) ?? '';
    final placeholder = (item['placeholder'] as String?) ?? 'Paste API key';
    final isSet = item['is_set'] == true;
    final preview = (item['masked_preview'] as String?) ?? '';
    final expanded = _expandedKeyId == keyId;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        InkWell(
          onTap: () => _toggleRow(keyId),
          hoverColor: OsiaColors.sidebarHover,
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
            child: Row(
              children: [
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        label,
                        style: const TextStyle(
                          color: OsiaColors.textPrimary,
                          fontSize: 13.5,
                          fontWeight: FontWeight.w500,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        desc,
                        style: const TextStyle(color: OsiaColors.textMuted, fontSize: 11.5),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 12),
                if (isSet) ...[
                  Container(
                    width: 6,
                    height: 6,
                    decoration: const BoxDecoration(
                      color: OsiaColors.statusReady,
                      shape: BoxShape.circle,
                    ),
                  ),
                  const SizedBox(width: 7),
                  Text(
                    preview,
                    style: OsiaText.mono(size: 11.5, color: OsiaColors.textSecondary),
                  ),
                ] else
                  const Text(
                    'Not set',
                    style: TextStyle(color: OsiaColors.textDim, fontSize: 12),
                  ),
                const SizedBox(width: 8),
                Icon(
                  expanded ? Icons.keyboard_arrow_up_rounded : Icons.keyboard_arrow_down_rounded,
                  size: 18,
                  color: OsiaColors.textMuted,
                ),
              ],
            ),
          ),
        ),
        if (expanded)
          Container(
            padding: const EdgeInsets.fromLTRB(16, 4, 16, 14),
            color: OsiaColors.codeBg.withValues(alpha: 0.45),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Row(
                  children: [
                    Expanded(
                      child: TextField(
                        controller: _ctrl,
                        obscureText: _obscure,
                        autofocus: true,
                        style: OsiaText.mono(size: 12.5),
                        cursorColor: OsiaColors.accent,
                        onSubmitted: (_) => _save(keyId),
                        decoration: InputDecoration(
                          hintText: isSet ? 'Enter new key to replace' : placeholder,
                          hintStyle: const TextStyle(color: OsiaColors.textDim, fontSize: 12.5),
                          isDense: true,
                          filled: true,
                          fillColor: OsiaColors.surface,
                          contentPadding: const EdgeInsets.symmetric(horizontal: 11, vertical: 10),
                          suffixIcon: IconButton(
                            icon: Icon(
                              _obscure ? Icons.visibility_off_outlined : Icons.visibility_outlined,
                              size: 16,
                              color: OsiaColors.textMuted,
                            ),
                            onPressed: () => setState(() => _obscure = !_obscure),
                          ),
                          border: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(8),
                            borderSide: const BorderSide(color: OsiaColors.divider),
                          ),
                          enabledBorder: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(8),
                            borderSide: const BorderSide(color: OsiaColors.divider),
                          ),
                          focusedBorder: OutlineInputBorder(
                            borderRadius: BorderRadius.circular(8),
                            borderSide: const BorderSide(color: OsiaColors.accent),
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    TextButton(
                      onPressed: _saving ? null : () => _save(keyId),
                      style: TextButton.styleFrom(
                        foregroundColor: OsiaColors.accent,
                        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
                      ),
                      child: _saving
                          ? const SizedBox(
                              width: 14,
                              height: 14,
                              child: CircularProgressIndicator(strokeWidth: 1.6, color: OsiaColors.accent),
                            )
                          : const Text('Save', style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
                    ),
                  ],
                ),
                if (isSet || _testMessage != null) ...[
                  const SizedBox(height: 8),
                  Row(
                    children: [
                      if (_testMessage != null)
                        Expanded(
                          child: Text(
                            _testMessage!,
                            style: TextStyle(
                              fontSize: 11.5,
                              color: _testOk == true ? OsiaColors.statusReady : OsiaColors.statusError,
                            ),
                          ),
                        )
                      else
                        const Spacer(),
                      if (isSet) ...[
                        TextButton(
                          onPressed: _testing ? null : () => _test(keyId),
                          style: TextButton.styleFrom(
                            foregroundColor: OsiaColors.textSecondary,
                            minimumSize: Size.zero,
                            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                          ),
                          child: Text(_testing ? 'Testing...' : 'Test', style: const TextStyle(fontSize: 12)),
                        ),
                        const SizedBox(width: 4),
                        TextButton(
                          onPressed: _saving ? null : () => _remove(keyId),
                          style: TextButton.styleFrom(
                            foregroundColor: OsiaColors.statusError,
                            minimumSize: Size.zero,
                            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                            tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                          ),
                          child: const Text('Remove', style: TextStyle(fontSize: 12)),
                        ),
                      ],
                    ],
                  ),
                ],
              ],
            ),
          ),
      ],
    );
  }
}

// ============================================================================
// Sub-Page 2: Local Models & Hardware
// ============================================================================
class _LocalModelsSubPage extends StatefulWidget {
  final Map<String, dynamic> capabilities;
  final List<Map<String, dynamic>> localModels;
  final Map<String, dynamic> slotCache;
  final String modelsDir;
  final String ocrDevice;
  final double slotCacheMaxGb;
  final Future<void> Function(String) onSaveModelsDir;
  final Future<void> Function(String) onChangeOcrDevice;
  final Future<void> Function(double) onChangeSlotCacheMaxGb;
  final Future<void> Function() onClearSlotCache;

  const _LocalModelsSubPage({
    super.key,
    required this.capabilities,
    required this.localModels,
    required this.slotCache,
    required this.modelsDir,
    required this.ocrDevice,
    required this.slotCacheMaxGb,
    required this.onSaveModelsDir,
    required this.onChangeOcrDevice,
    required this.onChangeSlotCacheMaxGb,
    required this.onClearSlotCache,
  });

  @override
  State<_LocalModelsSubPage> createState() => _LocalModelsSubPageState();
}

class _LocalModelsSubPageState extends State<_LocalModelsSubPage> {
  late final TextEditingController _dirCtrl;
  bool _clearingCache = false;

  @override
  void initState() {
    super.initState();
    _dirCtrl = TextEditingController(text: widget.modelsDir);
  }

  @override
  void dispose() {
    _dirCtrl.dispose();
    super.dispose();
  }

  double _nearestLimitGb(double v) {
    const opts = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0];
    return opts.reduce((a, b) => (a - v).abs() <= (b - v).abs() ? a : b);
  }

  String _formatCacheUsed() {
    final usedMb = (widget.slotCache['used_mb'] as num?)?.toDouble() ?? 0.0;
    final count = (widget.slotCache['file_count'] as num?)?.toInt() ?? 0;
    if (count == 0 && usedMb < 0.1) return 'Empty';
    final sizeStr = usedMb >= 1024 ? '${(usedMb / 1024).toStringAsFixed(2)} GB' : '${usedMb.toStringAsFixed(0)} MB';
    return '$sizeStr · $count ${count == 1 ? 'slot' : 'slots'}';
  }

  Future<void> _handleClearCache() async {
    setState(() => _clearingCache = true);
    try {
      await widget.onClearSlotCache();
    } finally {
      if (mounted) setState(() => _clearingCache = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final cap = widget.capabilities;
    final osName = (cap['os'] as String?) ?? 'unknown';
    final cpuThreads = cap['cpu_threads']?.toString() ?? '-';
    final ramGb = cap['ram_total_gb']?.toString() ?? '-';
    final gpuVendor = ((cap['gpu_vendor'] as String?) ?? 'none').toUpperCase();
    final vramGb = cap['gpu_vram_total_gb'];
    final koboldBin = (cap['kobold_executable'] as String?) ?? 'Not found';

    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 24, 20, 40),
      children: [
        _SectionLabel('DETECTED HARDWARE'),
        _SettingsGroup(
          children: [
            _InfoRow('System', '$osName · $cpuThreads threads · ${ramGb}GB RAM'),
            _InfoRow('GPU', vramGb != null ? '$gpuVendor · ${vramGb}GB VRAM' : gpuVendor),
            _InfoRow('Backend', koboldBin.split(RegExp(r'[/\\]')).last),
          ],
        ),
        const SizedBox(height: 22),
        _SectionLabel('RUNTIME'),
        _SettingsGroup(
          children: [
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
              child: Row(
                children: [
                  const Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text('Models Directory', style: TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w500)),
                        SizedBox(height: 2),
                        Text('Leave empty for default llm_models/', style: TextStyle(color: OsiaColors.textMuted, fontSize: 11.5)),
                      ],
                    ),
                  ),
                  const SizedBox(width: 12),
                  SizedBox(
                    width: 220,
                    child: TextField(
                      controller: _dirCtrl,
                      style: OsiaText.mono(size: 12),
                      cursorColor: OsiaColors.accent,
                      onSubmitted: (v) => widget.onSaveModelsDir(v.trim()),
                      decoration: InputDecoration(
                        hintText: 'Auto (llm_models/)',
                        hintStyle: const TextStyle(color: OsiaColors.textDim, fontSize: 12),
                        isDense: true,
                        filled: true,
                        fillColor: OsiaColors.codeBg,
                        contentPadding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                        border: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(7),
                          borderSide: const BorderSide(color: OsiaColors.divider),
                        ),
                        enabledBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(7),
                          borderSide: const BorderSide(color: OsiaColors.divider),
                        ),
                        focusedBorder: OutlineInputBorder(
                          borderRadius: BorderRadius.circular(7),
                          borderSide: const BorderSide(color: OsiaColors.accent),
                        ),
                      ),
                    ),
                  ),
                ],
              ),
            ),
            _DropdownRow<String>(
              title: 'OCR Compute Device',
              subtitle: 'Applies when using Unlimited-OCR v1',
              value: widget.ocrDevice,
              items: const {
                'gpu': 'GPU (VRAM Handoff)',
                'cpu': 'CPU Only',
              },
              onChanged: widget.onChangeOcrDevice,
            ),
          ],
        ),
        const SizedBox(height: 22),
        _SectionLabel('SSD SLOT CACHE'),
        _SettingsGroup(
          children: [
            _DropdownRow<double>(
              title: 'Storage Limit',
              subtitle: 'Oldest KV slots auto-evict once full',
              value: _nearestLimitGb(widget.slotCacheMaxGb),
              items: {
                1.0: '1 GB',
                2.0: '2 GB',
                3.0: '3 GB',
                4.0: '4 GB',
                5.0: '5 GB',
                6.0: '6 GB',
                8.0: '8 GB',
              },
              onChanged: widget.onChangeSlotCacheMaxGb,
            ),
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
              child: Row(
                children: [
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text('Cache Used', style: TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w500)),
                        const SizedBox(height: 2),
                        Text(_formatCacheUsed(), style: OsiaText.mono(size: 11.5, color: OsiaColors.textMuted)),
                      ],
                    ),
                  ),
                  if (((widget.slotCache['file_count'] as num?)?.toInt() ?? 0) > 0)
                    TextButton(
                      onPressed: _clearingCache ? null : _handleClearCache,
                      style: TextButton.styleFrom(
                        foregroundColor: OsiaColors.statusError,
                        minimumSize: Size.zero,
                        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
                        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      ),
                      child: Text(_clearingCache ? 'Clearing...' : 'Clear', style: const TextStyle(fontSize: 12.5)),
                    ),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 22),
        _SectionLabel('LOCAL GGUF MODELS'),
        _SettingsGroup(
          children: [
            for (final m in widget.localModels)
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
                child: Row(
                  children: [
                    Container(
                      width: 6,
                      height: 6,
                      decoration: BoxDecoration(
                        color: m['installed'] == true ? OsiaColors.statusReady : OsiaColors.textDim,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: 10),
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            (m['display_name'] as String?) ?? (m['id'] as String? ?? ''),
                            style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w500),
                          ),
                          Text(
                            (m['filename'] as String?) ?? '',
                            style: OsiaText.mono(size: 11, color: OsiaColors.textMuted),
                            overflow: TextOverflow.ellipsis,
                          ),
                        ],
                      ),
                    ),
                    const SizedBox(width: 10),
                    Text(
                      m['installed'] == true ? '${m['size_gb']} GB' : 'Not installed',
                      style: TextStyle(
                        color: m['installed'] == true ? OsiaColors.textSecondary : OsiaColors.textDim,
                        fontSize: 12,
                      ),
                    ),
                  ],
                ),
              ),
          ],
        ),
      ],
    );
  }
}

// ============================================================================
// Sub-Page 3: User Profile (Clean JSON Editor)
// ============================================================================
class _UserProfileSubPage extends StatefulWidget {
  final Map<String, dynamic> profile;
  final Future<void> Function(Map<String, dynamic>) onSave;

  const _UserProfileSubPage({
    super.key,
    required this.profile,
    required this.onSave,
  });

  @override
  State<_UserProfileSubPage> createState() => _UserProfileSubPageState();
}

class _UserProfileSubPageState extends State<_UserProfileSubPage> {
  late final TextEditingController _jsonCtrl;
  String? _parseError;
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    const encoder = JsonEncoder.withIndent('  ');
    _jsonCtrl = TextEditingController(text: encoder.convert(widget.profile));
  }

  @override
  void dispose() {
    _jsonCtrl.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    try {
      final parsed = jsonDecode(_jsonCtrl.text);
      if (parsed is! Map<String, dynamic>) {
        setState(() => _parseError = 'Profile must be a JSON object.');
        return;
      }
      setState(() {
        _parseError = null;
        _saving = true;
      });
      await widget.onSave(parsed);
      if (!mounted) return;
      setState(() => _saving = false);
    } catch (e) {
      setState(() => _parseError = 'Invalid JSON syntax');
    }
  }

  @override
  Widget build(BuildContext context) {
    return ListView(
      padding: const EdgeInsets.fromLTRB(20, 24, 20, 40),
      children: [
        Row(
          children: [
            const Expanded(
              child: Text(
                'Stored in user_profile.json and injected into system context.',
                style: TextStyle(color: OsiaColors.textMuted, fontSize: 12),
              ),
            ),
            TextButton(
              onPressed: _saving ? null : _save,
              style: TextButton.styleFrom(foregroundColor: OsiaColors.accent),
              child: Text(_saving ? 'Saving...' : 'Save', style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600)),
            ),
          ],
        ),
        const SizedBox(height: 10),
        TextField(
          controller: _jsonCtrl,
          maxLines: 18,
          minLines: 12,
          style: OsiaText.mono(size: 12.5),
          cursorColor: OsiaColors.accent,
          decoration: InputDecoration(
            filled: true,
            fillColor: OsiaColors.surface,
            contentPadding: const EdgeInsets.all(14),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(10),
              borderSide: const BorderSide(color: OsiaColors.divider),
            ),
            enabledBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(10),
              borderSide: const BorderSide(color: OsiaColors.divider),
            ),
            focusedBorder: OutlineInputBorder(
              borderRadius: BorderRadius.circular(10),
              borderSide: const BorderSide(color: OsiaColors.accent),
            ),
          ),
        ),
        if (_parseError != null) ...[
          const SizedBox(height: 8),
          Text(_parseError!, style: const TextStyle(color: OsiaColors.statusError, fontSize: 12)),
        ],
      ],
    );
  }
}

// ============================================================================
// Reusable Quiet Building Blocks
// ============================================================================
class _SectionLabel extends StatelessWidget {
  final String text;
  const _SectionLabel(this.text);

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.only(left: 4, bottom: 8),
        child: Text(
          text,
          style: const TextStyle(
            color: OsiaColors.textMuted,
            fontSize: 10.5,
            fontWeight: FontWeight.w700,
            letterSpacing: 1.1,
          ),
        ),
      );
}

class _SettingsGroup extends StatelessWidget {
  final List<Widget> children;
  const _SettingsGroup({required this.children});

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: OsiaColors.surface,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: OsiaColors.divider),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        children: [
          for (var i = 0; i < children.length; i++) ...[
            if (i > 0) const Divider(height: 1, color: OsiaColors.divider),
            children[i],
          ],
        ],
      ),
    );
  }
}

class _NavRow extends StatelessWidget {
  final String title;
  final String subtitle;
  final String trailingText;
  final VoidCallback onTap;

  const _NavRow({
    required this.title,
    required this.subtitle,
    required this.trailingText,
    required this.onTap,
  });

  @override
  Widget build(BuildContext context) => InkWell(
        onTap: onTap,
        hoverColor: OsiaColors.sidebarHover,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 13),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(title, style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w500)),
                    const SizedBox(height: 2),
                    Text(subtitle, style: const TextStyle(color: OsiaColors.textMuted, fontSize: 11.5)),
                  ],
                ),
              ),
              const SizedBox(width: 12),
              Text(trailingText, style: const TextStyle(color: OsiaColors.textSecondary, fontSize: 12)),
              const SizedBox(width: 4),
              const Icon(Icons.chevron_right_rounded, size: 18, color: OsiaColors.textMuted),
            ],
          ),
        ),
      );
}

class _DropdownRow<T> extends StatelessWidget {
  final String title;
  final String subtitle;
  final T value;
  final Map<T, String> items;
  final ValueChanged<T> onChanged;

  const _DropdownRow({
    required this.title,
    required this.subtitle,
    required this.value,
    required this.items,
    required this.onChanged,
  });

  @override
  Widget build(BuildContext context) {
    final safeValue = items.containsKey(value) ? value : items.keys.first;
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(title, style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w500)),
                const SizedBox(height: 2),
                Text(subtitle, style: const TextStyle(color: OsiaColors.textMuted, fontSize: 11.5)),
              ],
            ),
          ),
          const SizedBox(width: 12),
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 10),
            decoration: BoxDecoration(
              color: OsiaColors.codeBg,
              borderRadius: BorderRadius.circular(7),
              border: Border.all(color: OsiaColors.divider),
            ),
            child: DropdownButtonHideUnderline(
              child: DropdownButton<T>(
                value: safeValue,
                isDense: true,
                dropdownColor: OsiaColors.surfaceVariant,
                icon: const Icon(Icons.keyboard_arrow_down_rounded, size: 16, color: OsiaColors.textMuted),
                style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 12.5),
                items: items.entries
                    .map((e) => DropdownMenuItem<T>(value: e.key, child: Text(e.value)))
                    .toList(),
                onChanged: (v) {
                  if (v != null) onChanged(v);
                },
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _SwitchRow extends StatelessWidget {
  final String title;
  final String subtitle;
  final bool value;
  final ValueChanged<bool> onChanged;

  const _SwitchRow({
    required this.title,
    required this.subtitle,
    required this.value,
    required this.onChanged,
  });

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
        child: Row(
          children: [
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(title, style: const TextStyle(color: OsiaColors.textPrimary, fontSize: 13.5, fontWeight: FontWeight.w500)),
                  const SizedBox(height: 2),
                  Text(subtitle, style: const TextStyle(color: OsiaColors.textMuted, fontSize: 11.5)),
                ],
              ),
            ),
            const SizedBox(width: 12),
            Transform.scale(
              scale: 0.82,
              child: Switch(
                value: value,
                onChanged: onChanged,
                activeTrackColor: OsiaColors.accent.withValues(alpha: 0.45),
                activeThumbColor: OsiaColors.accent,
                inactiveThumbColor: OsiaColors.textMuted,
                inactiveTrackColor: OsiaColors.codeBg,
                trackOutlineColor: const WidgetStatePropertyAll(OsiaColors.divider),
              ),
            ),
          ],
        ),
      );
}

class _InfoRow extends StatelessWidget {
  final String label;
  final String value;
  const _InfoRow(this.label, this.value);

  @override
  Widget build(BuildContext context) => Padding(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
        child: Row(
          children: [
            Text(label, style: const TextStyle(color: OsiaColors.textSecondary, fontSize: 13)),
            const Spacer(),
            Text(value, style: OsiaText.mono(size: 12, color: OsiaColors.textPrimary)),
          ],
        ),
      );
}
