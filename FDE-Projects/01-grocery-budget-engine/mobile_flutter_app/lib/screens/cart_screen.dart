import 'package:flutter/material.dart';
import '../models/cart_models.dart';
import '../services/grocery_api_service.dart';
import '../widgets/budget_gauge.dart';
import 'barcode_scanner_screen.dart';

class CartScreen extends StatefulWidget {
  const CartScreen({super.key});

  @override
  State<CartScreen> createState() => _CartScreenState();
}

class _CartScreenState extends State<CartScreen> {
  final GroceryApiService _api = GroceryApiService();
  final List<ScannedItemPayload> _items = [];
  CartCalculateResponse? _response;
  bool _isLoading = false;

  double _budget = 50.0;
  String _jurisdiction = 'US-CA-LAX';
  final String _userId = 'flutter_shopper_01';

  @override
  void initState() {
    super.initState();
    _recalculate();
  }

  Future<void> _recalculate() async {
    setState(() => _isLoading = true);
    try {
      final res = await _api.calculateCart(
        userId: _userId,
        targetBudget: _budget,
        scannedItems: _items,
        jurisdictionCode: _jurisdiction,
      );
      setState(() {
        _response = res;
        _isLoading = false;
      });
    } catch (e) {
      setState(() => _isLoading = false);
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Error: $e'), backgroundColor: Colors.red),
        );
      }
    }
  }

  void _addItem(String code, {double qty = 1.0}) {
    final existingIndex = _items.indexWhere((i) => i.code == code);
    if (existingIndex != -1) {
      final old = _items[existingIndex];
      _items[existingIndex] = ScannedItemPayload(code: old.code, quantity: old.quantity + qty);
    } else {
      _items.add(ScannedItemPayload(code: code, quantity: qty));
    }
    _recalculate();
  }

  void _removeItem(String sku) {
    _items.removeWhere((i) => i.code == sku);
    _recalculate();
  }

  Future<void> _openScanner() async {
    final scannedCode = await Navigator.push<String>(
      context,
      MaterialPageRoute(builder: (context) => const BarcodeScannerScreen()),
    );
    if (scannedCode != null && scannedCode.isNotEmpty) {
      _addItem(scannedCode);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF090D16),
      appBar: AppBar(
        title: const Text('GroceryGuard AI', style: TextStyle(fontWeight: FontWeight.bold)),
        backgroundColor: const Color(0xFF090D16),
        elevation: 0,
        actions: [
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: _recalculate,
          ),
        ],
      ),
      body: _response == null && _isLoading
          ? const Center(child: CircularProgressIndicator(color: Color(0xFF10B981)))
          : SingleChildScrollView(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  if (_response != null) BudgetGauge(budget: _response!.budget),
                  const SizedBox(height: 16),
                  
                  // Smart Savings Swap Notification
                  if (_response?.budget.savingsSuggestions.isNotEmpty ?? false)
                    _buildSavingsCard(_response!.budget.savingsSuggestions.first),

                  const SizedBox(height: 16),

                  // Action Buttons: Live Camera Scan + Quick Test Chips
                  ElevatedButton.icon(
                    style: ElevatedButton.styleFrom(
                      backgroundColor: const Color(0xFF10B981),
                      foregroundColor: Colors.white,
                      minimumSize: const Size.fromHeight(50),
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                    ),
                    icon: const Icon(Icons.qr_code_scanner, size: 24),
                    label: const Text('Scan Product Barcode', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                    onPressed: _openScanner,
                  ),
                  const SizedBox(height: 12),

                  // Quick Test Chips
                  SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: Row(
                      children: [
                        _quickChip('🍌 Bananas (4011)', '4011', 1.25),
                        _quickChip('🍺 Craft Beer', 'ALC-BEE-00001', 1.0),
                        _quickChip('🥛 Organic Milk', 'DRY-MIL-00001', 1.0),
                        _quickChip('🍗 Rotisserie Chicken', 'DEL-ROT-00001', 1.0),
                      ],
                    ),
                  ),

                  const SizedBox(height: 20),
                  Text(
                    'Shopping Cart (${_response?.lines.length ?? 0} items)',
                    style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold, color: Colors.white),
                  ),
                  const SizedBox(height: 10),

                  // Cart Lines
                  if (_response != null && _response!.lines.isEmpty)
                    Container(
                      padding: const EdgeInsets.all(30),
                      alignment: Alignment.center,
                      decoration: BoxDecoration(
                        color: const Color(0xFF161D2F),
                        borderRadius: BorderRadius.circular(16),
                      ),
                      child: const Text('Cart is empty. Tap Scan or a Quick Chip to begin!', style: TextStyle(color: Colors.grey)),
                    )
                  else if (_response != null)
                    ..._response!.lines.map((line) => _buildCartLineCard(line)),

                  const SizedBox(height: 20),

                  // Receipt Summary
                  if (_response != null) _buildTotalsCard(_response!.totals),
                ],
              ),
            ),
    );
  }

  Widget _quickChip(String label, String code, double qty) {
    return Padding(
      padding: const EdgeInsets.only(right: 8),
      child: ActionChip(
        backgroundColor: const Color(0xFF161D2F),
        label: Text(label, style: const TextStyle(color: Colors.white70, fontSize: 12)),
        onPressed: () => _addItem(code, qty: qty),
      ),
    );
  }

  Widget _buildSavingsCard(SavingsSuggestion sugg) {
    return Container(
      margin: const EdgeInsets.only(bottom: 16),
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFF4F46E5).withValues(alpha: 0.15),
        border: Border.all(color: const Color(0xFF6366F1)),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          const Icon(Icons.lightbulb, color: Color(0xFFA5B4FC)),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'Save \$${sugg.estimatedSavings.toStringAsFixed(2)} with Smart Swap',
                  style: const TextStyle(color: Color(0xFFA5B4FC), fontWeight: FontWeight.bold, fontSize: 13),
                ),
                Text(
                  'Swap ${sugg.replaceName} with ${sugg.withName}',
                  style: const TextStyle(color: Colors.white70, fontSize: 12),
                ),
              ],
            ),
          ),
          ElevatedButton(
            style: ElevatedButton.styleFrom(
              backgroundColor: const Color(0xFF4F46E5),
              foregroundColor: Colors.white,
              padding: const EdgeInsets.symmetric(horizontal: 12),
            ),
            child: const Text('Swap'),
            onPressed: () {
              _removeItem(sugg.replaceSku);
              _addItem(sugg.withSku);
            },
          ),
        ],
      ),
    );
  }

  Widget _buildCartLineCard(CartLine line) {
    return Container(
      margin: const EdgeInsets.only(bottom: 10),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF161D2F),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: Colors.white.withValues(alpha: 0.06)),
      ),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(line.productName, style: const TextStyle(fontWeight: FontWeight.bold, color: Colors.white)),
                const SizedBox(height: 4),
                Text(
                  'Aisle: ${line.aisleToken} | \$${line.unitPrice.toStringAsFixed(2)} ea',
                  style: TextStyle(color: Colors.grey.shade400, fontSize: 12),
                ),
                if (line.bottleDepositAmount > 0)
                  Text('+ \$${line.bottleDepositAmount.toStringAsFixed(2)} CRV Deposit',
                      style: const TextStyle(color: Color(0xFFA5B4FC), fontSize: 11)),
              ],
            ),
          ),
          Column(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              Text('\$${line.netAmount.toStringAsFixed(2)}',
                  style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold, color: Colors.white)),
              Text('Qty: ${line.quantity.toStringAsFixed(line.quantity % 1 == 0 ? 0 : 2)}',
                  style: TextStyle(color: Colors.grey.shade400, fontSize: 12)),
            ],
          ),
          IconButton(
            icon: const Icon(Icons.delete_outline, color: Colors.redAccent),
            onPressed: () => _removeItem(line.sku),
          ),
        ],
      ),
    );
  }

  Widget _buildTotalsCard(CartTotals t) {
    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFF161D2F),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
      ),
      child: Column(
        children: [
          _summaryRow('Subtotal', '\$${t.subtotal.toStringAsFixed(2)}'),
          if (t.discountTotal > 0)
            _summaryRow('Loyalty / Bundle Savings', '-\$${t.discountTotal.toStringAsFixed(2)}', color: const Color(0xFF10B981)),
          _summaryRow('Sales Tax', '\$${t.taxTotal.toStringAsFixed(2)}'),
          if (t.bottleDepositTotal > 0)
            _summaryRow('CRV Bottle Deposits', '\$${t.bottleDepositTotal.toStringAsFixed(2)}'),
          if (t.bagFeesTotal > 0)
            _summaryRow('Store Bags', '\$${t.bagFeesTotal.toStringAsFixed(2)}'),
          const Divider(color: Colors.white24, height: 20),
          _summaryRow('Estimated Grand Total', '\$${t.grandTotal.toStringAsFixed(2)}', isBold: true),
        ],
      ),
    );
  }

  Widget _summaryRow(String label, String value, {bool isBold = false, Color? color}) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label, style: TextStyle(color: Colors.grey.shade300, fontSize: isBold ? 16 : 14, fontWeight: isBold ? FontWeight.bold : FontWeight.normal)),
          Text(value, style: TextStyle(color: color ?? Colors.white, fontSize: isBold ? 18 : 14, fontWeight: isBold ? FontWeight.bold : FontWeight.w600)),
        ],
      ),
    );
  }
}
