import 'dart:math' as math;
import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'dart:convert';
import 'package:shared_preferences/shared_preferences.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: HomeScreen(),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  Interpreter? interpreter;
  bool isModelLoaded = false;
  bool isWorking = false;
  String? ladeFehler;
  String modellInfo = "";
  List labels = [];

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  Future<void> _loadModel() async {
    try {
      interpreter = await Interpreter.fromAsset('assets/grazlens.tflite');
      interpreter!.allocateTensors();

      final inTensor = interpreter!.getInputTensor(0);
      final outTensor = interpreter!.getOutputTensor(0);

      final rawLabels = await rootBundle.loadString('assets/labels.txt');
      labels = rawLabels
          .split('\n')
          .map((e) => e.trim())
          .where((e) => e.isNotEmpty)
          .toList();

      if (!mounted) return;
      setState(() {
        isModelLoaded = true;
        modellInfo =
            "Input: ${inTensor.shape} (${inTensor.type})\nOutput: ${outTensor.shape} (${outTensor.type})";
      });
    } catch (e, st) {
      debugPrint("Modell-Ladefehler: $e\n$st");
      if (!mounted) return;
      setState(() {
        ladeFehler = e.toString();
      });
    }
  }

  List _applyNMS(List boxes, {double iouThreshold = 0.45}) {
    if (boxes.isEmpty) return [];
    final sorted = List.from(boxes)
      ..sort((a, b) => (b['score'] as double).compareTo(a['score'] as double));

    final List selected = [];

    while (sorted.isNotEmpty) {
      final best = sorted.removeAt(0);
      selected.add(best);

      sorted.removeWhere((box) => _calculateIoU(best, box) > iouThreshold);
    }
    return selected;
  }

  double _calculateIoU(Map a, Map b) {
    final double x1 = math.max(a['xMin'] as double, b['xMin'] as double);
    final double y1 = math.max(a['yMin'] as double, b['yMin'] as double);
    final double x2 = math.min(
      (a['xMin'] as double) + (a['w'] as double),
      (b['xMin'] as double) + (b['w'] as double),
    );
    final double y2 = math.min(
      (a['yMin'] as double) + (a['h'] as double),
      (b['yMin'] as double) + (b['h'] as double),
    );

    final double interArea = math.max(0.0, x2 - x1) * math.max(0.0, y2 - y1);
    final double areaA = (a['w'] as double) * (a['h'] as double);
    final double areaB = (b['w'] as double) * (b['h'] as double);
    final double unionArea = areaA + areaB - interArea;

    return unionArea <= 0 ? 0.0 : interArea / unionArea;
  }

  Future<void> _bildAnalysieren(ImageSource quelle) async {
    try {
      setState(() {
        ladeFehler = null;
      });

      ImagePicker picker = ImagePicker();
      XFile? bild = await picker.pickImage(source: quelle, imageQuality: 90);

      if (bild == null) return;

      setState(() {
        isWorking = true;
      });

      Uint8List imageBytes = await bild.readAsBytes();
      final img.Image? decodedRaw = img.decodeImage(imageBytes);

      if (decodedRaw == null) {
        setState(() {
          isWorking = false;
          ladeFehler = "Bildformat konnte nicht gelesen werden.";
        });
        return;
      }

      final img.Image decodedImage = img.bakeOrientation(decodedRaw);

      final inTensor = interpreter!.getInputTensor(0);
      final inShape = inTensor.shape;
      final bool channelsFirst = inShape[1] == 3;
      final int imgHeight = channelsFirst ? inShape[2] : inShape[1];
      final int imgWidth = channelsFirst ? inShape[3] : inShape[2];
      final bool isUint8 =
          inTensor.type.toString().toLowerCase().contains('uint8');

      final img.Image resizedImage = img.copyResize(
        decodedImage,
        width: imgWidth,
        height: imgHeight,
      );

      Object input;
      if (channelsFirst) {
        input = List.generate(
          1,
          (_) => List.generate(
            3,
            (c) => List.generate(
              imgHeight,
              (y) => List.generate(
                imgWidth,
                (x) {
                  final pixel = resizedImage.getPixel(x, y);
                  final num val =
                      c == 0 ? pixel.r : (c == 1 ? pixel.g : pixel.b);
                  return isUint8 ? val.toInt() : val / 255.0;
                },
              ),
            ),
          ),
        );
      } else {
        input = List.generate(
          1,
          (_) => List.generate(
            imgHeight,
            (y) => List.generate(
              imgWidth,
              (x) {
                final pixel = resizedImage.getPixel(x, y);
                if (isUint8) {
                  return [pixel.r.toInt(), pixel.g.toInt(), pixel.b.toInt()];
                }
                return [
                  pixel.r / 255.0,
                  pixel.g / 255.0,
                  pixel.b / 255.0,
                ];
              },
            ),
          ),
        );
      }

      final outTensor = interpreter!.getOutputTensor(0);
      final outShape = outTensor.shape;
      final int dim1 = outShape[1];
      final int dim2 = outShape[2];

      var output = List.generate(
        1,
        (_) => List.generate(
          dim1,
          (_) => List.filled(dim2, 0.0),
        ),
      );

      interpreter!.run(input, output);

      List rawErgebnisse = [];
      double confThreshold = 0.4;

      final bool isTransposed = dim1 > dim2;
      final int numBoxes = isTransposed ? dim1 : dim2;
      final int numRows = isTransposed ? dim2 : dim1;
      final int numClasses = numRows - 4;

      for (int c = 0; c < numBoxes; c++) {
        double maxScore = 0.0;
        int bestClassId = -1;

        for (int i = 0; i < numClasses; i++) {
          final double score = isTransposed
              ? (output[0][c][i + 4] as num).toDouble()
              : (output[0][i + 4][c] as num).toDouble();
          if (score > maxScore) {
            maxScore = score;
            bestClassId = i;
          }
        }

        if (maxScore > confThreshold && bestClassId >= 0) {
          final double x = isTransposed
              ? (output[0][c][0] as num).toDouble()
              : (output[0][0][c] as num).toDouble();
          final double y = isTransposed
              ? (output[0][c][1] as num).toDouble()
              : (output[0][1][c] as num).toDouble();
          final double w = isTransposed
              ? (output[0][c][2] as num).toDouble()
              : (output[0][2][c] as num).toDouble();
          final double h = isTransposed
              ? (output[0][c][3] as num).toDouble()
              : (output[0][3][c] as num).toDouble();

          String labelName = bestClassId < labels.length
              ? labels[bestClassId].toString()
              : "Klasse $bestClassId";

          rawErgebnisse.add({
            'label': labelName,
            'xMin': x - w / 2,
            'yMin': y - h / 2,
            'w': w,
            'h': h,
            'classId': bestClassId,
            'score': maxScore,
          });
        }
      }

      final ergebnisse = _applyNMS(rawErgebnisse, iouThreshold: 0.45);

      
final String erkannterName = ergebnisse.isEmpty
    ? 'Keine Sehenswürdigkeit erkannt'
    : ergebnisse
        .map((item) => item['label'].toString())
        .toSet()
        .join(', ');

      final bisherigerVerlauf = await VerlaufSpeicher.laden();
      bisherigerVerlauf.insert(
        0,
        VerlaufEintrag(
          name: erkannterName,
          zeitpunkt: DateTime.now(),
        ),
      );
      await VerlaufSpeicher.speichern(bisherigerVerlauf);

      if (!mounted) return;
      setState(() {
        isWorking = false;
      });

      Navigator.push(
        context,
        MaterialPageRoute(
          builder: (context) => ErgebnisScreen(
            imageBytes: imageBytes,
            imageAspectRatio: decodedImage.width / decodedImage.height,
            modelInputWidth: imgWidth,
            modelInputHeight: imgHeight,
            ergebnisse: ergebnisse,
          ),
        ),
      );
    } catch (e) {
      if (!mounted) return;
      setState(() {
        isWorking = false;
        ladeFehler = e.toString();
      });
    }
  }

  @override
  void dispose() {
    interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Center(
        child: SingleChildScrollView(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Text(
                "GrazLens",
                style: GoogleFonts.playfairDisplay(fontSize: 50),
              ),
              if (modellInfo.isNotEmpty)
                Padding(
                  padding: const EdgeInsets.all(8),
                  child: Text(
                    modellInfo,
                    style: const TextStyle(fontSize: 12, color: Colors.grey),
                    textAlign: TextAlign.center,
                  ),
                ),
              if (isWorking)
                const Padding(
                  padding: EdgeInsets.all(16),
                  child: CircularProgressIndicator(),
                ),
              if (ladeFehler != null)
                Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    "Fehler: $ladeFehler",
                    style: const TextStyle(color: Colors.red),
                    textAlign: TextAlign.center,
                  ),
                ),
              const SizedBox(height: 20),
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.blueAccent,
                  foregroundColor: Colors.black,
                  minimumSize: const Size(220, 50),
                ),
                onPressed: isModelLoaded && !isWorking
                    ? () => _bildAnalysieren(ImageSource.camera)
                    : null,
                child: const Text("FOTO AUFNEHMEN"),
              ),
              const SizedBox(height: 20),
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.blueAccent,
                  foregroundColor: Colors.black,
                  minimumSize: const Size(220, 50),
                ),
                onPressed: isModelLoaded && !isWorking
                    ? () => _bildAnalysieren(ImageSource.gallery)
                    : null,
                child: const Text("FOTO HOCHLADEN"),
              ),
              const SizedBox(height: 20),
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.blueAccent,
                  foregroundColor: Colors.black,
                  minimumSize: const Size(220, 50),
                ),
                onPressed: () {
                  Navigator.push(
                    context,
                    MaterialPageRoute(builder: (context) => const VerlaufScreen()),
                  );
                },
                child: const Text("VERLAUF"),
              ),
              const SizedBox(height: 20),
              ElevatedButton(
                style: ElevatedButton.styleFrom(
                  backgroundColor: Colors.blueAccent,
                  foregroundColor: Colors.black,
                  minimumSize: const Size(220, 50),
                ),
                onPressed: () {},
                child: const Text("FAVORITEN"),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class ErgebnisScreen extends StatelessWidget {
  final Uint8List imageBytes;
  final double imageAspectRatio;
  final int modelInputWidth;
  final int modelInputHeight;
  final List ergebnisse;

  const ErgebnisScreen({
    super.key,
    required this.imageBytes,
    required this.imageAspectRatio,
    required this.modelInputWidth,
    required this.modelInputHeight,
    required this.ergebnisse,
  });

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("Erkannte Objekte")),
      body: Column(
        children: [
          Expanded(
            flex: 3,
            child: Center(
              child: Padding(
                padding: const EdgeInsets.all(12),
                child: AspectRatio(
                  aspectRatio: imageAspectRatio,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      Image.memory(
                        imageBytes,
                        fit: BoxFit.fill,
                      ),
                      CustomPaint(
                        painter: BoundingBoxPainter(
                          ergebnisse: ergebnisse,
                          modelInputWidth: modelInputWidth,
                          modelInputHeight: modelInputHeight,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
          Expanded(
            flex: 2,
            child: ergebnisse.isEmpty
                ? const Center(
                    child: Text("Keine Objekte erkannt (Sicherheit unter 40 %)."),
                  )
                : ListView.builder(
                    itemCount: ergebnisse.length,
                    itemBuilder: (context, index) {
                      final item = ergebnisse[index];
                      final double prozent = (item['score'] as double) * 100;

                      return ListTile(
                        leading: const Icon(Icons.location_city,
                            color: Colors.blueAccent),
                        title: Text(
                          item['label'].toString(),
                          style: const TextStyle(fontWeight: FontWeight.bold),
                        ),
                        subtitle: Text(
                          "Wahrscheinlichkeit: ${prozent.toStringAsFixed(1)} %",
                        ),
                      );
                    },
                  ),
          ),
        ],
      ),
    );
  }
}

class BoundingBoxPainter extends CustomPainter {
  final List ergebnisse;
  final int modelInputWidth;
  final int modelInputHeight;

  BoundingBoxPainter({
    required this.ergebnisse,
    required this.modelInputWidth,
    required this.modelInputHeight,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Paint boxPaint = Paint()
      ..color = Colors.greenAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    final Paint bgPaint = Paint()
      ..color = Colors.greenAccent
      ..style = PaintingStyle.fill;

    for (final item in ergebnisse) {
      double xMin = (item['xMin'] as num).toDouble();
      double yMin = (item['yMin'] as num).toDouble();
      double w = (item['w'] as num).toDouble();
      double h = (item['h'] as num).toDouble();

      final bool isNormalized = w <= 1.5 && h <= 1.5;

      final double left = isNormalized
          ? xMin * size.width
          : (xMin / modelInputWidth) * size.width;
      final double top = isNormalized
          ? yMin * size.height
          : (yMin / modelInputHeight) * size.height;
      final double width = isNormalized
          ? w * size.width
          : (w / modelInputWidth) * size.width;
      final double height = isNormalized
          ? h * size.height
          : (h / modelInputHeight) * size.height;

      final Rect rect = Rect.fromLTWH(
        left.clamp(0.0, size.width),
        top.clamp(0.0, size.height),
        width.clamp(0.0, size.width - left.clamp(0.0, size.width)),
        height.clamp(0.0, size.height - top.clamp(0.0, size.height)),
      );

      canvas.drawRect(rect, boxPaint);

      final double prozent = (item['score'] as double) * 100;
      final String text = "${item['label']} ${prozent.toStringAsFixed(1)}%";

      final TextPainter textPainter = TextPainter(
        text: TextSpan(
          text: text,
          style: const TextStyle(
            color: Colors.black,
            fontSize: 13,
            fontWeight: FontWeight.bold,
          ),
        ),
        textDirection: TextDirection.ltr,
      )..layout();

      final double labelTop = rect.top - textPainter.height - 6 >= 0
          ? rect.top - textPainter.height - 6
          : rect.top;

      final Rect labelBgRect = Rect.fromLTWH(
        rect.left,
        labelTop,
        textPainter.width + 8,
        textPainter.height + 6,
      );

      canvas.drawRect(labelBgRect, bgPaint);
      textPainter.paint(canvas, Offset(rect.left + 4, labelTop + 3));
    }
  }

  @override
  bool shouldRepaint(covariant BoundingBoxPainter oldDelegate) => true;
}

class VerlaufEintrag {
  final String name;
  final DateTime zeitpunkt;
  bool istFavorit;

  VerlaufEintrag({
    required this.name,
    required this.zeitpunkt,
    this.istFavorit = false,
  });

  Map<String, dynamic> toMap() => {
    'name': name,
    'zeitpunkt': zeitpunkt.toIso8601String(),
    'istFavorit': istFavorit,
  };

  factory VerlaufEintrag.fromMap(Map<String, dynamic> map) => VerlaufEintrag(
    name: map['name'],
    zeitpunkt: DateTime.parse(map['zeitpunkt']),
    istFavorit: map['istFavorit'],
  );
}

class VerlaufSpeicher {
  static const _key = 'verlauf';

  static Future<List<VerlaufEintrag>> laden() async {
    final prefs = await SharedPreferences.getInstance();
    final jsonString = prefs.getString(_key);
    if (jsonString == null) return [];
    final List<dynamic> liste = jsonDecode(jsonString);
    return liste.map((e) => VerlaufEintrag.fromMap(e)).toList();
  }

  static Future<void> speichern(List<VerlaufEintrag> eintraege) async {
    final prefs = await SharedPreferences.getInstance();
    final jsonString = jsonEncode(eintraege.map((e) => e.toMap()).toList());
    await prefs.setString(_key, jsonString);
  }
}

class VerlaufScreen extends StatefulWidget {
  const VerlaufScreen({super.key});

  @override
  State<VerlaufScreen> createState() => _VerlaufScreenState();
}

class _VerlaufScreenState extends State<VerlaufScreen> {
  List<VerlaufEintrag> _eintraege = [];
  bool _laedt = true;

  @override
  void initState() {
    super.initState();
    _verlaufLaden();
  }

  Future<void> _verlaufLaden() async {
    final daten = await VerlaufSpeicher.laden();
    if (!mounted) return;
    setState(() {
      _eintraege = daten;
      _laedt = false;
    });
  }

  Future<void> _favoritUmschalten(int index) async {
    setState(() {
      _eintraege[index].istFavorit = !_eintraege[index].istFavorit;
    });
    await VerlaufSpeicher.speichern(_eintraege);
  }

  Future<void> _eintragLoeschen(int index) async {
    setState(() {
      _eintraege.removeAt(index);
    });
    await VerlaufSpeicher.speichern(_eintraege);
  }

  String _formatiereZeitpunkt(DateTime dt) {
    final stunde = dt.hour.toString().padLeft(2, '0');
    final minute = dt.minute.toString().padLeft(2, '0');
    final tag = dt.day.toString().padLeft(2, '0');
    final monat = dt.month.toString().padLeft(2, '0');
    return '$stunde:$minute  $tag.$monat.${dt.year}';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text(
          'Verlauf',
          style: TextStyle(
            fontSize: 28,
            fontWeight: FontWeight.bold,
            color: Colors.blue,
          ),
        ),
        centerTitle: true,
      ),
      body: _laedt
          ? const Center(child: CircularProgressIndicator())
          : _eintraege.isEmpty
              ? const Center(
                  child: Text(
                    'Noch keine Einträge im Verlauf.',
                    style: TextStyle(fontSize: 16, color: Colors.grey),
                  ),
                )
              : ListView.builder(
                  padding: const EdgeInsets.all(16),
                  itemCount: _eintraege.length,
                  itemBuilder: (context, index) {
                    final eintrag = _eintraege[index];
                    return Container(
                      margin: const EdgeInsets.only(bottom: 12),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 8,
                        vertical: 4,
                      ),
                      decoration: BoxDecoration(
                        border: Border.all(color: Colors.blue, width: 1.5),
                        borderRadius: BorderRadius.circular(30),
                      ),
                      child: Row(
                        children: [
                          IconButton(
                            icon: Icon(
                              eintrag.istFavorit
                                  ? Icons.favorite
                                  : Icons.favorite_border,
                              color: Colors.red,
                            ),
                            onPressed: () => _favoritUmschalten(index),
                          ),
                          Expanded(
                            child: Text(
                              '${eintrag.name}  ${_formatiereZeitpunkt(eintrag.zeitpunkt)}',
                              style: const TextStyle(
                                fontSize: 14,
                                color: Colors.blue,
                                fontWeight: FontWeight.w500,
                              ),
                              overflow: TextOverflow.ellipsis,
                            ),
                          ),
                          IconButton(
                            icon: const Icon(
                              Icons.cancel,
                              color: Colors.red,
                            ),
                            onPressed: () => _eintragLoeschen(index),
                          ),
                        ],
                      ),
                    );
                  },
                ),
    );
  }
}