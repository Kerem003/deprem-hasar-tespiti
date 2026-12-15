# Model ağırlıkları

Her model, GitHub'ın dosya boyutu sınırı nedeniyle yarı hassasiyetli (FP16) ve 20 MB'lık parçalar hâlindedir
(`<model>.pth.parca1`, `.parca2`, ...). Elle birleştirmeye gerek yok: `src/agirliklar.py` parçaları yüklerken birleştirir.
