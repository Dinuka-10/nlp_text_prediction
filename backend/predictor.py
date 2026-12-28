
import torch
import re

from pathlib import Path

from backend.model_architectures import (
    RNNLanguageModel,
    LSTMLanguageModel,
    GRULanguageModel,
    AttentionGRULanguageModel,
    TransformerLanguageModel
)


class TextPredictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.base_dir = Path(__file__).resolve().parent.parent

        self.model_dir = self.base_dir / "models"

        self.data_path = self.base_dir / "processed_data.pt"

        self.models = {}

        self.word_to_idx = {}
        self.idx_to_word = {}

        self.vocab_size = 0
        self.context_length = 0

        self.load_data()
        self.load_models()

    # LOAD PREPROCESSED DATA

    def load_data(self):

        if not self.data_path.exists():

            raise FileNotFoundError(
                f"Preprocessed data not found: {self.data_path}"
            )

        data = torch.load(
            self.data_path,
            map_location="cpu",
            weights_only=False
        )

        self.word_to_idx = data["word_to_idx"]
        self.idx_to_word = data["idx_to_word"]

        self.vocab_size = data["vocab_size"]
        self.context_length = data["context_length"]

        print("Vocabulary loaded successfully!")
        print("Vocabulary size:", self.vocab_size)
        print("Context length:", self.context_length)

    # LOAD ALL TRAINED MODELS

    def load_models(self):

        model_configs = {

            "rnn": (
                RNNLanguageModel(
                    self.vocab_size,
                    embedding_dim=128,
                    hidden_dim=256,
                    dropout_rate=0.2
                ),
                "rnn_next_word.pth"
            ),

            "lstm": (
                LSTMLanguageModel(
                    self.vocab_size,
                    embedding_dim=128,
                    hidden_dim=256,
                    dropout_rate=0.2
                ),
                "lstm_next_word.pth"
            ),

            "gru": (
                GRULanguageModel(
                    self.vocab_size,
                    embedding_dim=128,
                    hidden_dim=256,
                    dropout_rate=0.2
                ),
                "gru_next_word.pth"
            ),

            "attention": (
                AttentionGRULanguageModel(
                    self.vocab_size,
                    embedding_dim=128,
                    hidden_dim=256,
                    dropout_rate=0.2
                ),
                "attention_gru_next_word.pth"
            ),

            "transformer": (
                TransformerLanguageModel(
                    vocab_size=self.vocab_size,
                    context_length=self.context_length,
                    embedding_dim=128,
                    num_heads=4,
                    num_layers=2,
                    dropout_rate=0.1
                ),
                "transformer_next_word.pth"
            )
        }

        for name, (model, filename) in model_configs.items():

            model_path = self.model_dir / filename

            if not model_path.exists():

                print(f"[WARNING] {name} model not found: {filename}")
                continue

            try:

                state_dict = torch.load(
                    model_path,
                    map_location=self.device,
                    weights_only=True
                )

                model.load_state_dict(state_dict)

                model = model.to(self.device)

                model.eval()

                self.models[name] = model

                print(f"[SUCCESS] {name.upper()} model loaded!")

            except Exception as error:

                print(f"[ERROR] Could not load {name}: {error}")

        print(
            f"Loaded {len(self.models)} out of "
            f"{len(model_configs)} models."
        )

    # PREPROCESS USER INPUT

    def preprocess_text(self, text):

        tokens = re.findall(
            r"\w+|[^\w\s]",
            text.lower()
        )

        token_ids = [

            self.word_to_idx.get(
                token,
                self.word_to_idx["<unk>"]
            )

            for token in tokens
        ]

        token_ids = token_ids[-self.context_length:]

        padding_length = self.context_length - len(token_ids)

        token_ids = (
            [self.word_to_idx["<pad>"]] * padding_length
            + token_ids
        )

        input_tensor = torch.tensor(
            [token_ids],
            dtype=torch.long
        ).to(self.device)

        return input_tensor

    # PREDICT NEXT WORD

    def predict(self, text, model_name="transformer", top_k=5):

        if not text.strip():

            raise ValueError("Please enter some text.")

        if model_name not in self.models:

            raise ValueError(
                f"Model '{model_name}' is not available."
            )

        top_k = max(1, min(int(top_k), 20, self.vocab_size))

        model = self.models[model_name]

        input_tensor = self.preprocess_text(text)

        with torch.no_grad():

            outputs = model(input_tensor)

            # Attention-GRU returns logits and attention weights.
            if isinstance(outputs, tuple):

                outputs = outputs[0]

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            top_probabilities, top_indices = torch.topk(
                probabilities,
                k=top_k,
                dim=1
            )

        results = []

        for probability, index in zip(
            top_probabilities[0],
            top_indices[0]
        ):

            results.append({

                "word": self.idx_to_word[index.item()],

                "confidence": round(
                    probability.item() * 100,
                    2
                )
            })

        return results

    # GENERATE TEXT

    def generate_text(
        self,
        prompt,
        model_name="transformer",
        max_new_words=30
    ):

        if not prompt.strip():

            raise ValueError("Please enter a starting sentence.")

        generated_text = prompt.strip()

        max_new_words = max(
            1,
            min(int(max_new_words), 100)
        )

        for _ in range(max_new_words):

            predictions = self.predict(
                generated_text,
                model_name=model_name,
                top_k=1
            )

            next_word = predictions[0]["word"]

            generated_text += " " + next_word

        return generated_text