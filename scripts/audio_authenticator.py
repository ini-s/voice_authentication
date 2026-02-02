import os
import numpy as np
import onnxruntime as ort


class AudioAuthenticator:
    """
    - Loads ONNX speaker embedding model
    - Extracts voice embeddings from raw waveform
    - Computes cosine similarity between embeddings
    """

    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX model file not found: {model_path}")

        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]  # or CUDA if available
        )

        self.input_name, self.output_name = self._pick_io_names()

    # Embedding extraction

    def get_embedding(self, audio_samples: np.ndarray) -> np.ndarray:
        if audio_samples.ndim != 1:
            raise ValueError("audio_samples must be a 1-D float32 numpy array")

        x = audio_samples.astype(np.float32, copy=False)

        # Prepare input for ONNX: [1,1,T]
        inp = x[None, None, :]

        outputs = self.session.run([self.output_name], {self.input_name: inp})

        embedding = outputs[0]

        # Flatten to 1D vector
        return embedding.squeeze().astype(np.float32)

    # Cosine similarity
    @staticmethod
    def cosine_similarity(vecA: np.ndarray, vecB: np.ndarray) -> float:
        vecA = vecA.astype(np.float32)
        vecB = vecB.astype(np.float32)

        dot = np.dot(vecA, vecB)
        magA = np.linalg.norm(vecA)
        magB = np.linalg.norm(vecB)

        return float(dot / (magA * magB))

    # Internal helper to detect I/O names from ONNX
    def _pick_io_names(self):
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        # Typical speech models use names like "wave" and "embedding"
        def pick(preferred, available):
            available_names = [a.name.lower() for a in available]
            for p in preferred:
                if p.lower() in available_names:
                    return available[available_names.index(p.lower())].name
            return available[0].name  # fallback

        input_name = pick(["wave", "input", "audio"], inputs)
        output_name = pick(["embedding", "output"], outputs)

        return input_name, output_name

    # Cleanup
    def close(self):
        self.session = None

    def __del__(self):
        self.close()
