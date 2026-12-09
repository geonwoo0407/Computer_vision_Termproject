# Person ReID weights

SeatSense uses OSNet x0.25 (MSMT17) to describe detected people. The 512-dimensional embedding is L2-normalized after inference. The bundled ONNX model runs locally with OpenCV DNN. [OSNet implementation](https://github.com/KaiyangZhou/deep-person-reid) · [MIT-licensed ONNX export, pinned revision](https://huggingface.co/anriha/osnet_x0_25_msmt17/tree/1e22b925c70caa5591e9fab3f5540af8484bcad8) · [License](OSNet-LICENSE)

The original export declares a batch of 16. The bundled graph declares batch size 1 on its input and output for OpenCV 4.x and 5.x. Weights and operators are identical. The SHA-256 of the source export is `e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277`.

Bundled SHA-256 is `ede232aa2ad68a76010861437c707a7b1207075308b666ee6cd8ff7f3cf41941`.
