import 'dart:convert';
import 'package:http/http.dart' as http;
import '../models/cart_models.dart';

class GroceryApiService {
  // Replace with your local machine's IP address (e.g. http://10.0.2.2:8000)
  // Or use 10.0.2.2 for Android Studio Emulator
  static const String defaultBaseUrl = 'http://10.0.2.2:8000';
  static const String defaultApiKey = 'dev-grocery-key-change-me';

  final String baseUrl;
  final String apiKey;
  String? sessionId;

  GroceryApiService({
    this.baseUrl = defaultBaseUrl,
    this.apiKey = defaultApiKey,
  });

  Future<CartCalculateResponse> calculateCart({
    required String userId,
    required double targetBudget,
    required List<ScannedItemPayload> scannedItems,
    String jurisdictionCode = 'US-CA-LAX',
    bool loyaltyMember = true,
    int bagCount = 0,
    List<String> dietaryPreferences = const [],
  }) async {
    final url = Uri.parse('$baseUrl/api/v1/cart/calculate');
    final payload = {
      if (sessionId != null) 'session_id': sessionId,
      'user_id': userId,
      'jurisdiction_code': jurisdictionCode,
      'loyalty_member': loyaltyMember,
      'target_budget': targetBudget.toStringAsFixed(2),
      'bag_count': bagCount,
      'dietary_preferences': dietaryPreferences,
      'strict_dietary_match': true,
      'scanned_items': scannedItems.map((item) => item.toJson()).toList(),
    };

    final response = await http.post(
      url,
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': apiKey,
      },
      body: jsonEncode(payload),
    );

    if (response.statusCode == 200) {
      final json = jsonDecode(response.body);
      final calcResponse = CartCalculateResponse.fromJson(json);
      sessionId = calcResponse.sessionId;
      return calcResponse;
    } else {
      throw Exception('Failed to calculate cart: ${response.statusCode} - ${response.body}');
    }
  }

  Future<bool> checkHealth() async {
    try {
      final response = await http.get(Uri.parse('$baseUrl/health')).timeout(const Duration(seconds: 4));
      return response.statusCode == 200;
    } catch (_) {
      return false;
    }
  }
}
