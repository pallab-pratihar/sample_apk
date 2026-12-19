import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() => runApp(const MaterialApp(home: Home(), debugShowCheckedModeBanner: false));

const labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];
const emoji = ['😠', '🤢', '😨', '😊', '😢', '😲', '😐'];

class Home extends StatefulWidget { const Home({super.key}); @override State<Home> createState() => _S(); }

class _S extends State<Home> {
  Interpreter? _it;
  final _det = FaceDetector(options: FaceDetectorOptions());
  File? _file;
  List<String> _res = [];
  bool _busy = false;
  final Map<String, int> _stats = {};

  @override
  void initState() {
    super.initState();
    Interpreter.fromAsset('assets/emotion.tflite').then((i) => _it = i);
  }

  Future<void> _pick(ImageSource s) async {
    final x = await ImagePicker().pickImage(source: s);
    if (x == null || _it == null) return;
    setState(() { _file = File(x.path); _busy = true; _res = []; });

    final faces = await _det.processImage(InputImage.fromFilePath(x.path));
    final im = img.bakeOrientation(img.decodeImage(await File(x.path).readAsBytes())!);
    final out = <String>[];

    for (final f in faces) {
      final b = f.boundingBox;
      final x0 = b.left.toInt().clamp(0, im.width - 1), y0 = b.top.toInt().clamp(0, im.height - 1);
      final w = b.width.toInt().clamp(1, im.width - x0), h = b.height.toInt().clamp(1, im.height - y0);
      final face = img.grayscale(img.copyResize(img.copyCrop(im, x: x0, y: y0, width: w, height: h), width: 64, height: 64));

      // preprocessing must match training: (x/255 - 0.5) * 2
      final input = [List.generate(64, (r) => List.generate(64, (c) => [(face.getPixel(c, r).r / 255.0 - 0.5) * 2.0]))];
      final output = [List.filled(7, 0.0)];
      _it!.run(input, output);

      final p = output[0];
      int k = 0;
      for (int i = 1; i < 7; i++) { if (p[i] > p[k]) k = i; }
      _stats[labels[k]] = (_stats[labels[k]] ?? 0) + 1;
      out.add('Face ${out.length + 1}: ${emoji[k]} ${labels[k]} (${(p[k] * 100).toStringAsFixed(0)}%)');
    }
    setState(() { _res = out.isEmpty ? ['No face detected'] : out; _busy = false; });
  }

  @override
  Widget build(BuildContext c) => Scaffold(
    appBar: AppBar(title: const Text('EmotionAI')),
    body: ListView(padding: const EdgeInsets.all(16), children: [
      Row(mainAxisAlignment: MainAxisAlignment.spaceEvenly, children: [
        ElevatedButton.icon(onPressed: () => _pick(ImageSource.camera), icon: const Icon(Icons.camera_alt), label: const Text('Camera')),
        ElevatedButton.icon(onPressed: () => _pick(ImageSource.gallery), icon: const Icon(Icons.photo), label: const Text('Upload')),
      ]),
      const SizedBox(height: 16),
      if (_file != null) Image.file(_file!, height: 300),
      if (_busy) const Center(child: CircularProgressIndicator()),
      for (final r in _res) Text(r, style: const TextStyle(fontSize: 22)),
      const Divider(height: 32),
      const Text('Session stats', style: TextStyle(fontWeight: FontWeight.bold)),
      for (final e in _stats.entries) ListTile(dense: true, title: Text(e.key), trailing: Text('${e.value}')),
    ]),
  );
}
