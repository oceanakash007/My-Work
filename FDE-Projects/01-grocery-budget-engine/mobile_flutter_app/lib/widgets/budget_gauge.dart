import 'package:flutter/material.dart';
import '../models/cart_models.dart';

class BudgetGauge extends StatelessWidget {
  final BudgetAssessment budget;

  const BudgetGauge({super.key, required this.budget});

  Color _getStatusColor() {
    switch (budget.status) {
      case 'CAUTION':
        return const Color(0xFFF59E0B);
      case 'CRITICAL':
      case 'PROJECTED_OVERRUN':
      case 'OVER_BUDGET':
        return const Color(0xFFF43F5E);
      case 'ON_TRACK':
      default:
        return const Color(0xFF10B981);
    }
  }

  String _getStatusText() {
    switch (budget.status) {
      case 'CAUTION':
        return 'Caution';
      case 'CRITICAL':
        return 'Critical';
      case 'PROJECTED_OVERRUN':
        return 'Overrun Warning';
      case 'OVER_BUDGET':
        return 'Over Budget';
      case 'ON_TRACK':
      default:
        return 'On Track';
    }
  }

  @override
  Widget build(BuildContext context) {
    final statusColor = _getStatusColor();
    final progress = budget.targetBudget > 0 ? (budget.spent / budget.targetBudget).clamp(0.0, 1.0) : 0.0;

    return Container(
      padding: const EdgeInsets.all(20),
      decoration: BoxDecoration(
        color: const Color(0xFF161D2F),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.3),
            blurRadius: 20,
            offset: const Offset(0, 10),
          ),
        ],
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'TRIP BUDGET STATUS',
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w600,
                  letterSpacing: 1.1,
                  color: Colors.grey.shade400,
                ),
              ),
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                decoration: BoxDecoration(
                  color: statusColor.withValues(alpha: 0.15),
                  borderRadius: BorderRadius.circular(20),
                  border: Border.all(color: statusColor.withValues(alpha: 0.4)),
                ),
                child: Text(
                  _getStatusText(),
                  style: TextStyle(
                    color: statusColor,
                    fontSize: 11,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 12),
          Row(
            crossAxisAlignment: CrossAxisAlignment.baseline,
            textBaseline: TextBaseline.alphabetic,
            children: [
              Text(
                '\$${budget.spent.toStringAsFixed(2)}',
                style: const TextStyle(
                  fontSize: 34,
                  fontWeight: FontWeight.w800,
                  color: Colors.white,
                ),
              ),
              const SizedBox(width: 8),
              Text(
                '/ \$${budget.targetBudget.toStringAsFixed(2)}',
                style: TextStyle(
                  fontSize: 16,
                  color: Colors.grey.shade500,
                ),
              ),
            ],
          ),
          const SizedBox(height: 14),
          ClipRRect(
            borderRadius: BorderRadius.circular(10),
            child: LinearProgressIndicator(
              value: progress,
              minHeight: 10,
              backgroundColor: Colors.white.withValues(alpha: 0.08),
              valueColor: AlwaysStoppedAnimation<Color>(statusColor),
            ),
          ),
          const SizedBox(height: 12),
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(
                'Projected Total: \$${budget.projectedTotal.toStringAsFixed(2)}',
                style: TextStyle(fontSize: 13, color: Colors.grey.shade400),
              ),
              Text(
                'Remaining: \$${budget.remaining.toStringAsFixed(2)}',
                style: const TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: Colors.white),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
