
import math
import torch
import torch.nn as nn


# 1. VANILLA RNN

class RNNLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        dropout_rate=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):

        embedded = self.embedding(x)

        output, hidden = self.rnn(embedded)

        last_output = output[:, -1, :]

        last_output = self.dropout(last_output)

        return self.fc(last_output)


# 2. LSTM

class LSTMLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        dropout_rate=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(embedded)

        last_output = output[:, -1, :]

        last_output = self.dropout(last_output)

        return self.fc(last_output)


# 3. GRU

class GRULanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        dropout_rate=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):

        embedded = self.embedding(x)

        output, hidden = self.gru(embedded)

        last_output = output[:, -1, :]

        last_output = self.dropout(last_output)

        return self.fc(last_output)


# 4. ATTENTION LAYER

class AdditiveAttention(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.attention_layer = nn.Linear(
            hidden_dim,
            hidden_dim
        )

        self.score_layer = nn.Linear(
            hidden_dim,
            1,
            bias=False
        )

    def forward(self, hidden_states):

        energy = torch.tanh(
            self.attention_layer(hidden_states)
        )

        scores = self.score_layer(energy).squeeze(-1)

        attention_weights = torch.softmax(
            scores,
            dim=1
        )

        context_vector = torch.sum(
            hidden_states * attention_weights.unsqueeze(-1),
            dim=1
        )

        return context_vector, attention_weights


# 5. ATTENTION GRU

class AttentionGRULanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_dim=256,
        dropout_rate=0.2
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.attention = AdditiveAttention(hidden_dim)

        self.dropout = nn.Dropout(dropout_rate)

        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):

        embedded = self.embedding(x)

        hidden_states, hidden = self.gru(embedded)

        context_vector, attention_weights = self.attention(
            hidden_states
        )

        context_vector = self.dropout(context_vector)

        predictions = self.fc(context_vector)

        return predictions, attention_weights


# 6. TRANSFORMER SELF ATTENTION

class SelfAttention(nn.Module):

    def __init__(self, embedding_dim, head_dim, context_length):

        super().__init__()

        self.query = nn.Linear(
            embedding_dim,
            head_dim,
            bias=False
        )

        self.key = nn.Linear(
            embedding_dim,
            head_dim,
            bias=False
        )

        self.value = nn.Linear(
            embedding_dim,
            head_dim,
            bias=False
        )

        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(context_length, context_length)
            )
        )

        self.scale = math.sqrt(head_dim)

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / self.scale

        mask = self.mask[:sequence_length, :sequence_length]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        output = attention_weights @ V

        return output


# 7. MULTI-HEAD ATTENTION

class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        context_length,
        dropout_rate=0.1
    ):

        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False
        )

        self.key = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False
        )

        self.value = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=False
        )

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(context_length, context_length)
            )
        )

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        K = K.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        V = V.view(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim
        ).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)

        scores = scores / math.sqrt(self.head_dim)

        mask = self.mask[:sequence_length, :sequence_length]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        attention_weights = self.dropout(attention_weights)

        output = attention_weights @ V

        output = output.transpose(1, 2).contiguous()

        output = output.view(
            batch_size,
            sequence_length,
            embedding_dim
        )

        output = self.output_projection(output)

        return output


# 8. FEED FORWARD

class FeedForward(nn.Module):

    def __init__(self, embedding_dim, dropout_rate=0.1):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim,
                embedding_dim * 4
            ),

            nn.GELU(),

            nn.Linear(
                embedding_dim * 4,
                embedding_dim
            ),

            nn.Dropout(dropout_rate)
        )

    def forward(self, x):

        return self.network(x)


# 9. TRANSFORMER BLOCK

class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        context_length,
        dropout_rate=0.1
    ):

        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            context_length,
            dropout_rate
        )

        self.feed_forward = FeedForward(
            embedding_dim,
            dropout_rate
        )

        self.norm1 = nn.LayerNorm(embedding_dim)

        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):

        x = x + self.attention(self.norm1(x))

        x = x + self.feed_forward(self.norm2(x))

        return x


# 10. TRANSFORMER LANGUAGE MODEL

class TransformerLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        context_length,
        embedding_dim=128,
        num_heads=4,
        num_layers=2,
        dropout_rate=0.1
    ):

        super().__init__()

        self.context_length = context_length

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.position_embedding = nn.Embedding(
            context_length,
            embedding_dim
        )

        self.dropout = nn.Dropout(dropout_rate)

        self.blocks = nn.Sequential(

            *[
                TransformerBlock(
                    embedding_dim,
                    num_heads,
                    context_length,
                    dropout_rate
                )
                for _ in range(num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, x):

        batch_size, sequence_length = x.shape

        positions = torch.arange(
            sequence_length,
            device=x.device
        )

        token_embeddings = self.token_embedding(x)

        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        x = self.dropout(x)

        x = self.blocks(x)

        x = self.final_norm(x)

        last_token = x[:, -1, :]

        logits = self.output_layer(last_token)

        return logits