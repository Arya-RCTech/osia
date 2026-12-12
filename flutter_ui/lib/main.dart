import 'dart:convert';
import 'dart:io';
import 'dart:ui';
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'providers/chat_provider.dart';
import 'providers/organizer_provider.dart';
import 'screens/chat_screen.dart';
import 'screens/organizer_screen.dart';
import 'theme/osia_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const OsiaApp());
}

class OsiaApp extends StatefulWidget {
  const OsiaApp({super.key});

  @override
  State<OsiaApp> createState() => _OsiaAppState();
}

class _OsiaAppState extends State<OsiaApp> {
  Process? _backendProcess;
  late final ChatProvider _chatProvider;
  late final OrganizerProvider _organizerProvider;
  AppLifecycleListener? _lifecycleListener;
  final GlobalKey<NavigatorState> _navKey = GlobalKey(debugLabel: 'osia-nav');

  @override
  void initState() {
    super.initState();
    _chatProvider = ChatProvider(onOrganizerHandoff: _handleOrganizerHandoff);
    _organizerProvider = OrganizerProvider();

    // Intercept desktop window close / app exit to guarantee backend shutdown
    _lifecycleListener = AppLifecycleListener(
      onExitRequested: () async {
        await _shutdownBackend();
        return AppExitResponse.exit;
      },
    );

    _startBackendAndInitialize();
  }

  /// Persona-based Chat → Image Organizer handoff: pre-fill the provider,
  /// open OrganizerScreen, and auto-start Gemma immediately when a valid
  /// folder was provided in the prompt.
  void _handleOrganizerHandoff(Map<String, dynamic> config) {
    _organizerProvider.prefill(config);
    _navKey.currentState?.push(
      MaterialPageRoute<void>(builder: (_) => const OrganizerScreen()),
    );
    if (config['auto_start'] == true && _organizerProvider.hasFolder) {
      _organizerProvider.startScan();
    }
  }

  /// Check if an Osia backend instance is already running and healthy on port 8000
  Future<bool> _isBackendRunning() async {
    try {
      final client = HttpClient();
      client.connectionTimeout = const Duration(milliseconds: 500);
      final request = await client.getUrl(Uri.parse('http://127.0.0.1:8000/api/v1/health'));
      final response = await request.close();
      return response.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  /// Find the backend `api.py` by walking up from both the current working
  /// directory and `Platform.resolvedExecutable` so release builds work even
  /// when launched from Windows Explorer or a shortcut.
  String? _findApiPy() {
    final startDirs = <Directory>[
      Directory.current,
      File(Platform.resolvedExecutable).parent,
    ];
    final visited = <String>{};
    for (final start in startDirs) {
      var dir = start;
      for (var i = 0; i < 8; i++) {
        final key = dir.path;
        if (!visited.add(key)) {
          dir = dir.parent;
          continue;
        }
        final candidate = File(
          '${dir.path}${Platform.pathSeparator}backend${Platform.pathSeparator}api.py',
        );
        if (candidate.existsSync()) {
          return candidate.path;
        }
        if (dir.parent.path == dir.path) break;
        dir = dir.parent;
      }
    }
    return null;
  }

  Future<void> _startBackendAndInitialize() async {
    // 1. Check if backend is already alive on port 8000
    final alreadyRunning = await _isBackendRunning();
    if (alreadyRunning) {
      debugPrint('✅ Backend is already alive on port 8000. Reusing existing instance.');
    } else {
      // 2. Try to find and start the backend
      final apiPath = _findApiPy();
      if (apiPath != null) {
        debugPrint('Starting backend: $apiPath');
        try {
          final apiDir = File(apiPath).parent.path;
          final projectRoot = File(apiDir).parent.path;
          final repoRoot = File(projectRoot).parent.path;
          String pythonExe = Platform.isWindows ? 'python' : 'python3';

          // Check project-local and parent-repo venvs before falling back to PATH
          final sep = Platform.pathSeparator;
          final venvCandidates = Platform.isWindows
              ? <String>[
                  '$projectRoot${sep}venv${sep}Scripts${sep}python.exe',
                  '$projectRoot$sep.venv${sep}Scripts${sep}python.exe',
                  '$repoRoot${sep}venv${sep}Scripts${sep}python.exe',
                ]
              : <String>[
                  '$projectRoot/venv/bin/python',
                  '$projectRoot/.venv/bin/python',
                  '$repoRoot/venv/bin/python',
                ];
          for (final cand in venvCandidates) {
            if (File(cand).existsSync()) {
              pythonExe = cand;
              break;
            }
          }

          _backendProcess = await Process.start(
            pythonExe,
            [apiPath],
            workingDirectory: projectRoot,
            mode: ProcessStartMode.normal,
            environment: {'PYTHONUNBUFFERED': '1'},
          );
          debugPrint('Backend process started (PID: ${_backendProcess?.pid})');
          
          _backendProcess!.stdout.transform(utf8.decoder).listen((data) {
            debugPrint('Backend: $data');
          });
          _backendProcess!.stderr.transform(utf8.decoder).listen((data) {
            debugPrint('Backend Error: $data');
          });
        } catch (e) {
          debugPrint('Failed to start backend: $e');
        }
      } else {
        debugPrint('api.py not found — assuming backend is running externally.');
      }
    }

    // Initialize the provider (waits for backend to be ready)
    await _chatProvider.initialize();
    _loadSavedZoom();
  }

  Future<void> _loadSavedZoom() async {
    try {
      final client = HttpClient();
      client.connectionTimeout = const Duration(seconds: 2);
      final req = await client.getUrl(Uri.parse('http://127.0.0.1:8000/api/v1/settings'));
      final resp = await req.close();
      if (resp.statusCode == 200) {
        final body = await resp.transform(utf8.decoder).join();
        final data = jsonDecode(body) as Map<String, dynamic>;
        final settings = data['settings'] as Map<String, dynamic>?;
        final saved = settings?['ui_zoom_scale'];
        if (saved is num) {
          OsiaZoom.scale.value = saved.toDouble().clamp(OsiaZoom.min, OsiaZoom.max);
        }
      }
      client.close();
    } catch (_) {}
  }

  /// Gracefully terminate backend processes and release port 8000
  Future<void> _shutdownBackend() async {
    debugPrint('🛑 Shutting down backend and freeing port 8000...');
    // 1. Send shutdown request to FastAPI server if active
    try {
      final client = HttpClient();
      client.connectionTimeout = const Duration(milliseconds: 600);
      final request = await client.postUrl(Uri.parse('http://127.0.0.1:8000/api/v1/shutdown'));
      final response = await request.close();
      await response.drain();
    } catch (_) {}

    // 2. Terminate the spawned child process if any
    if (_backendProcess != null) {
      final proc = _backendProcess!;
      _backendProcess = null;
      if (Platform.isWindows) {
        // Wait briefly for graceful FastAPI lifespan teardown, then tree-kill
        try {
          await proc.exitCode.timeout(const Duration(milliseconds: 1500));
        } catch (_) {
          try {
            await Process.run('taskkill', ['/F', '/T', '/PID', '${proc.pid}']);
          } catch (_) {
            proc.kill();
          }
        }
      } else {
        proc.kill(ProcessSignal.sigterm);
        await Future.delayed(const Duration(seconds: 2));
        proc.kill(ProcessSignal.sigkill);
      }
    }
  }

  @override
  void dispose() {
    _lifecycleListener?.dispose();
    _shutdownBackend();
    _chatProvider.dispose();
    _organizerProvider.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return MultiProvider(
      providers: [
        ChangeNotifierProvider.value(value: _chatProvider),
        ChangeNotifierProvider.value(value: _organizerProvider),
      ],
      child: MaterialApp(
        title: 'Osia',
        debugShowCheckedModeBanner: false,
        navigatorKey: _navKey,
        theme: buildOsiaTheme(),
        builder: (context, child) => ValueListenableBuilder<double>(
          valueListenable: OsiaZoom.scale,
          builder: (_, z, _) => MediaQuery(
            data: MediaQuery.of(context).copyWith(
              textScaler: TextScaler.linear(z * OsiaZoom.baseMultiplier),
            ),
            child: child!,
          ),
        ),
        home: const ChatScreen(),
      ),
    );
  }
}
