import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// Osia palette — deep slate-navy (from the logo backdrop), brushed-steel neutrals,
/// and a restrained amber highlight (the logo's circuit glow).
class OsiaColors {
  OsiaColors._();

  // Backgrounds
  static const background = Color(0xFF13161D);
  static const surface = Color(0xFF1A1E27);
  static const surfaceVariant = Color(0xFF232834);
  static const topBar = Color(0xFF171A22);
  static const codeBg = Color(0xFF0F1218);

  // Accents (amber circuit glow)
  static const accent = Color(0xFFF0A63A);
  static const accentLight = Color(0xFFFFC46B);
  static const accentGlow = Color(0x33F0A63A);

  // Bubbles
  static const userBubble = Color(0xFF232A38);
  static const aiBubbleBg = Color(0x00000000);
  static const aiBubbleBorder = Color(0xFF2A303C);

  // System
  static const systemBorder = Color(0xFF2A303C);
  static const systemBg = Color(0xFF1A1E27);

  // Text (steel whites, high contrast but not harsh)
  static const textPrimary = Color(0xFFE9ECF2);
  static const textSecondary = Color(0xFFB6BDCA);
  static const textMuted = Color(0xFF8991A1);
  static const textDim = Color(0xFF5F6777);

  // Status
  static const statusReady = Color(0xFF5CCB9B);
  static const statusThinking = Color(0xFFF0A63A);
  static const statusError = Color(0xFFEF7B7B);
  static const success = Color(0xFF3FB984);
  static const warn = Color(0xFFF0A63A);

  static const divider = Color(0xFF2A303C);

  // Sidebar
  static const sidebarBg = Color(0xFF0F1218);
  static const sidebarHover = Color(0xFF181C25);
  static const sidebarActive = Color(0x26F0A63A);
}

/// Global UI zoom (Ctrl+scroll). Applied as a text scaler, so text re-renders as vectors (no pixelation).
/// Base multiplier is 1.10 (+10% global readability boost across the entire app).
class OsiaZoom {
  OsiaZoom._();
  static const double baseMultiplier = 1.10;
  static const min = 0.9, max = 1.4, step = 0.05; // hard limits so the UI can't break
  static final scale = ValueNotifier<double>(1.0);
  static void nudge(double d) => scale.value = (scale.value + d).clamp(min, max);
  static void reset() => scale.value = 1.0;
}

/// Font helpers: Newsreader serif for AI prose (Claude-like), DM Sans for UI, JetBrains Mono Medium for code.
class OsiaText {
  OsiaText._();
  static TextStyle serif({double size = 17.5, FontWeight? weight, Color? color, FontStyle? style, double height = 1.62}) =>
      GoogleFonts.newsreader(fontSize: size, fontWeight: weight, color: color ?? OsiaColors.textPrimary, fontStyle: style, height: height);
  static TextStyle mono({double size = 13.5, Color? color, Color? bg}) =>
      GoogleFonts.jetBrainsMono(fontSize: size, fontWeight: FontWeight.w500, color: color ?? OsiaColors.textPrimary, backgroundColor: bg, height: 1.5);
}

/// Osia dark theme.
ThemeData buildOsiaTheme() {
  final base = ThemeData.dark(useMaterial3: true);
  final textTheme = GoogleFonts.dmSansTextTheme(base.textTheme).apply(
    bodyColor: OsiaColors.textPrimary,
    displayColor: OsiaColors.textPrimary,
  );

  OutlineInputBorder border(Color c, double r) => OutlineInputBorder(
        borderRadius: BorderRadius.circular(r),
        borderSide: BorderSide(color: c),
      );

  return base.copyWith(
    scaffoldBackgroundColor: OsiaColors.background,
    colorScheme: const ColorScheme.dark(
      surface: OsiaColors.surface,
      primary: OsiaColors.accent,
      secondary: OsiaColors.accentLight,
      onSurface: OsiaColors.textPrimary,
      onPrimary: Color(0xFF1A1305),
      error: OsiaColors.statusError,
    ),
    textTheme: textTheme,
    iconTheme: const IconThemeData(color: OsiaColors.textSecondary),
    dividerColor: OsiaColors.divider,
    snackBarTheme: const SnackBarThemeData(
      backgroundColor: OsiaColors.surfaceVariant,
      contentTextStyle: TextStyle(color: OsiaColors.textPrimary),
    ),
    inputDecorationTheme: InputDecorationTheme(
      filled: false,
      border: border(OsiaColors.divider, 12),
      enabledBorder: border(OsiaColors.divider, 12),
      focusedBorder: border(OsiaColors.accent, 12),
      hintStyle: const TextStyle(color: OsiaColors.textDim),
    ),
  );
}
