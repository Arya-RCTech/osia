import 'package:flutter_test/flutter_test.dart';
import 'package:osia_flutter/main.dart';

void main() {
  testWidgets('Osia app launches', (WidgetTester tester) async {
    tester.binding.scheduleFrame();
    await tester.pumpWidget(const OsiaApp());
    // Just verify the app renders without crashing
    expect(find.byType(OsiaApp), findsOneWidget);
  });
}
