Visage Live - models folder
===========================

The app downloads its ONNX models here (Models button in the app, or
download_models.bat). To install them manually, place these files directly in
this folder:

  det_10g.onnx              } from InsightFace buffalo_l.zip
  2d106det.onnx             } https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
  w600k_r50.onnx            }
  inswapper_128_fp16.onnx   (and/or inswapper_128.onnx)
  gfpgan_1.4.onnx           (optional face enhancer)

InsightFace models: non-commercial research use only.
GFPGAN: Apache-2.0.
Override this location with the VISAGE_MODELS_DIR environment variable.
