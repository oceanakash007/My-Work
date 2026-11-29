class ScannedItemPayload {
  final String code;
  final double quantity;
  final String source;

  ScannedItemPayload({
    required this.code,
    this.quantity = 1.0,
    this.source = 'CAMERA_BARCODE',
  });

  Map<String, dynamic> toJson() => {
    'code': code,
    'quantity': quantity.toStringAsFixed(quantity % 1 == 0 ? 0 : 3),
    'source': source,
  };
}

class CartLine {
  final int lineNumber;
  final String sku;
  final String productName;
  final String category;
  final double quantity;
  final double unitPrice;
  final double grossAmount;
  final double discountAmount;
  final double taxableAmount;
  final double taxAmount;
  final double bottleDepositAmount;
  final double netAmount;
  final String aisleToken;
  final String? promoDesc;

  CartLine({
    required this.lineNumber,
    required this.sku,
    required this.productName,
    required this.category,
    required this.quantity,
    required this.unitPrice,
    required this.grossAmount,
    required this.discountAmount,
    required this.taxableAmount,
    required this.taxAmount,
    required this.bottleDepositAmount,
    required this.netAmount,
    required this.aisleToken,
    this.promoDesc,
  });

  factory CartLine.fromJson(Map<String, dynamic> json) {
    return CartLine(
      lineNumber: json['line_number'] ?? 0,
      sku: json['sku'] ?? '',
      productName: json['product_name'] ?? '',
      category: json['category'] ?? '',
      quantity: double.tryParse(json['quantity'].toString()) ?? 1.0,
      unitPrice: double.tryParse(json['unit_price'].toString()) ?? 0.0,
      grossAmount: double.tryParse(json['gross_amount'].toString()) ?? 0.0,
      discountAmount: double.tryParse(json['discount_amount'].toString()) ?? 0.0,
      taxableAmount: double.tryParse(json['taxable_amount'].toString()) ?? 0.0,
      taxAmount: double.tryParse(json['tax_amount'].toString()) ?? 0.0,
      bottleDepositAmount: double.tryParse(json['bottle_deposit_amount']?.toString() ?? '0') ?? 0.0,
      netAmount: double.tryParse(json['net_amount'].toString()) ?? 0.0,
      aisleToken: json['aisle_token'] ?? '',
      promoDesc: json['applied_promotion'] != null ? json['applied_promotion']['description'] : null,
    );
  }
}

class CartTotals {
  final int itemCount;
  final double subtotal;
  final double discountTotal;
  final double taxTotal;
  final double bottleDepositTotal;
  final double bagFeesTotal;
  final double grandTotal;

  CartTotals({
    required this.itemCount,
    required this.subtotal,
    required this.discountTotal,
    required this.taxTotal,
    required this.bottleDepositTotal,
    required this.bagFeesTotal,
    required this.grandTotal,
  });

  factory CartTotals.fromJson(Map<String, dynamic> json) {
    return CartTotals(
      itemCount: json['item_count'] ?? 0,
      subtotal: double.tryParse(json['subtotal'].toString()) ?? 0.0,
      discountTotal: double.tryParse(json['discount_total'].toString()) ?? 0.0,
      taxTotal: double.tryParse(json['tax_total'].toString()) ?? 0.0,
      bottleDepositTotal: double.tryParse(json['bottle_deposit_total']?.toString() ?? '0') ?? 0.0,
      bagFeesTotal: double.tryParse(json['bag_fees_total']?.toString() ?? '0') ?? 0.0,
      grandTotal: double.tryParse(json['grand_total'].toString()) ?? 0.0,
    );
  }
}

class SavingsSuggestion {
  final String replaceSku;
  final String replaceName;
  final String withSku;
  final String withName;
  final String withAisleToken;
  final double estimatedSavings;
  final String rationale;

  SavingsSuggestion({
    required this.replaceSku,
    required this.replaceName,
    required this.withSku,
    required this.withName,
    required this.withAisleToken,
    required this.estimatedSavings,
    required this.rationale,
  });

  factory SavingsSuggestion.fromJson(Map<String, dynamic> json) {
    return SavingsSuggestion(
      replaceSku: json['replace_sku'] ?? '',
      replaceName: json['replace_name'] ?? '',
      withSku: json['with_sku'] ?? '',
      withName: json['with_name'] ?? '',
      withAisleToken: json['with_aisle_token'] ?? '',
      estimatedSavings: double.tryParse(json['estimated_savings'].toString()) ?? 0.0,
      rationale: json['rationale'] ?? '',
    );
  }
}

class BudgetAssessment {
  final double targetBudget;
  final double spent;
  final double remaining;
  final double utilizationRatio;
  final double projectedTotal;
  final String status;
  final List<SavingsSuggestion> savingsSuggestions;

  BudgetAssessment({
    required this.targetBudget,
    required this.spent,
    required this.remaining,
    required this.utilizationRatio,
    required this.projectedTotal,
    required this.status,
    required this.savingsSuggestions,
  });

  factory BudgetAssessment.fromJson(Map<String, dynamic> json) {
    var rawSuggestions = json['savings_suggestions'] as List<dynamic>? ?? [];
    return BudgetAssessment(
      targetBudget: double.tryParse(json['target_budget'].toString()) ?? 0.0,
      spent: double.tryParse(json['spent'].toString()) ?? 0.0,
      remaining: double.tryParse(json['remaining'].toString()) ?? 0.0,
      utilizationRatio: double.tryParse(json['utilization_ratio'].toString()) ?? 0.0,
      projectedTotal: double.tryParse(json['projected_total'].toString()) ?? 0.0,
      status: json['status'] ?? 'ON_TRACK',
      savingsSuggestions: rawSuggestions.map((s) => SavingsSuggestion.fromJson(s)).toList(),
    );
  }
}

class CartCalculateResponse {
  final String sessionId;
  final int cartVersion;
  final String jurisdictionCode;
  final List<CartLine> lines;
  final CartTotals totals;
  final BudgetAssessment budget;

  CartCalculateResponse({
    required this.sessionId,
    required this.cartVersion,
    required this.jurisdictionCode,
    required this.lines,
    required this.totals,
    required this.budget,
  });

  factory CartCalculateResponse.fromJson(Map<String, dynamic> json) {
    var rawLines = json['lines'] as List<dynamic>? ?? [];
    return CartCalculateResponse(
      sessionId: json['session']?['session_id'] ?? '',
      cartVersion: json['session']?['cart_version'] ?? 1,
      jurisdictionCode: json['jurisdiction_code'] ?? 'US-CA-LAX',
      lines: rawLines.map((l) => CartLine.fromJson(l)).toList(),
      totals: CartTotals.fromJson(json['totals'] ?? {}),
      budget: BudgetAssessment.fromJson(json['budget'] ?? {}),
    );
  }
}
