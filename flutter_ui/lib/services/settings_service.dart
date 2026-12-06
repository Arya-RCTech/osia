import 'dart:convert';
import 'package:http/http.dart' as http;

/// HTTP client for OSIA Settings and Encrypted Secrets Vault endpoints.
class SettingsService {
  final String baseUrl;
  final http.Client _client;

  SettingsService({this.baseUrl = 'http://127.0.0.1:8000'})
      : _client = http.Client();

  Future<Map<String, dynamic>> fetchSettings() async {
    final resp = await _client
        .get(Uri.parse('$baseUrl/api/v1/settings'))
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to load settings (${resp.statusCode})');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> updateSettings(Map<String, dynamic> patch) async {
    final resp = await _client
        .patch(
          Uri.parse('$baseUrl/api/v1/settings'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode(patch),
        )
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to save settings (${resp.statusCode})');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> clearSlotCache() async {
    final resp = await _client
        .delete(Uri.parse('$baseUrl/api/v1/settings/slot-cache'))
        .timeout(const Duration(seconds: 10));
    if (resp.statusCode != 200) {
      throw Exception('Failed to clear slot cache (${resp.statusCode})');
    }
    final data = jsonDecode(resp.body) as Map<String, dynamic>;
    return (data['slot_cache'] as Map<String, dynamic>?) ?? {};
  }

  Future<Map<String, dynamic>> updateUserProfile(Map<String, dynamic> profile) async {
    final resp = await _client
        .put(
          Uri.parse('$baseUrl/api/v1/settings/profile'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode(profile),
        )
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to save profile (${resp.statusCode})');
    }
    final data = jsonDecode(resp.body) as Map<String, dynamic>;
    return (data['user_profile'] as Map<String, dynamic>?) ?? {};
  }

  Future<Map<String, dynamic>> fetchSecretsStatus() async {
    final resp = await _client
        .get(Uri.parse('$baseUrl/api/v1/settings/secrets'))
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to load vault status (${resp.statusCode})');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  Future<Map<String, dynamic>> saveSecret(String keyId, String value) async {
    final resp = await _client
        .put(
          Uri.parse('$baseUrl/api/v1/settings/secrets/$keyId'),
          headers: {'Content-Type': 'application/json'},
          body: jsonEncode({'value': value}),
        )
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to save $keyId (${resp.statusCode})');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  Future<void> deleteSecret(String keyId) async {
    final resp = await _client
        .delete(Uri.parse('$baseUrl/api/v1/settings/secrets/$keyId'))
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to remove $keyId (${resp.statusCode})');
    }
  }

  Future<void> clearAllSecrets() async {
    final resp = await _client
        .delete(Uri.parse('$baseUrl/api/v1/settings/secrets'))
        .timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) {
      throw Exception('Failed to clear vault (${resp.statusCode})');
    }
  }

  Future<Map<String, dynamic>> testSecret(String keyId) async {
    final resp = await _client
        .post(Uri.parse('$baseUrl/api/v1/settings/secrets/$keyId/test'))
        .timeout(const Duration(seconds: 12));
    if (resp.statusCode != 200) {
      throw Exception('Connection test failed (${resp.statusCode})');
    }
    return jsonDecode(resp.body) as Map<String, dynamic>;
  }

  void dispose() {
    _client.close();
  }
}
